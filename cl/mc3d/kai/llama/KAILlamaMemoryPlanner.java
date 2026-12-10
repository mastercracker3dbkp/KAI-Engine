package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelPlacement;
import cl.mc3d.kai.KAIRamInfo;

import java.util.Locale;

/**
 * V6.37.0 preflight planner for LLAMA context memory.
 *
 * <p>The model placement decision happens before GGUF topology is available.
 * Once the model has been loaded, this planner augments that admission with
 * the exact F32 KV geometry from the model and chooses an effective context
 * before a KAILlamaContext allocates host or device memory.</p>
 */
public final class KAILlamaMemoryPlanner {
    public static final String VERSION = "V6.37.0";
    private static final long MIB = 1024L * 1024L;
    private static final long DEFAULT_CPU_WORKSPACE = 512L * MIB;
    private static final long DEFAULT_CPU_SAFETY = 512L * MIB;
    private static final int DEFAULT_MIN_CONTEXT = 512;
    private static final int DEFAULT_CONTEXT_QUANTUM = 256;

    public enum Policy {
        STRICT,
        ADAPTIVE;

        static Policy systemDefault() {
            String value = System.getProperty("kai.llama.memory.policy", "ADAPTIVE")
                    .trim().toUpperCase(Locale.ROOT);
            try { return Policy.valueOf(value); }
            catch (RuntimeException failure) {
                throw new IllegalArgumentException(
                        "Unsupported kai.llama.memory.policy='" + value
                        + "' (expected STRICT|ADAPTIVE)");
            }
        }
    }

    public enum MemoryKind {
        CUDA_VRAM,
        HOST_RAM
    }

    public record Plan(
            Policy policy,
            MemoryKind memoryKind,
            int requestedContext,
            int effectiveContext,
            int trainedContext,
            int promptTokens,
            int requestedMaxTokens,
            int effectiveMaxOutputTokens,
            long modelBytes,
            long bytesPerContextToken,
            long requestedKvBytes,
            long effectiveKvBytes,
            long workspaceBytes,
            long safetyMarginBytes,
            long availableBudgetBytes,
            long requestedTotalBytes,
            long effectiveTotalBytes,
            boolean adapted,
            boolean verified,
            String reason) {

        public boolean gpu() { return memoryKind == MemoryKind.CUDA_VRAM; }
        public boolean host() { return memoryKind == MemoryKind.HOST_RAM; }
    }

    private KAILlamaMemoryPlanner() { }

    /** Pure geometry entry used by certification tests without loading a GGUF. */
    public static Plan planGeometry(KAIModelPlacement placement,
            long placementFreeVramBytes, long placementRuntimeOverheadBytes,
            long placementSafetyMarginBytes, long modelBytes,
            int layers, int kvHeads, int headDim, int trainedContext,
            int requestedContext, int promptTokens, int requestedMaxTokens,
            Policy policy) {
        return planGeometryWithFixedState(placement, placementFreeVramBytes,
                placementRuntimeOverheadBytes, placementSafetyMarginBytes, modelBytes,
                layers, kvHeads, headDim, trainedContext, requestedContext,
                promptTokens, requestedMaxTokens, policy, 0L);
    }

    /** Shared planner for hybrid KV + recurrent architectures. Only full-
     * attention layers contribute per-token KV. The additional recurrent and
     * convolution states are fixed-size, not proportional to context length. */
    public static Plan planGeometryWithFixedState(KAIModelPlacement placement,
            long placementFreeVramBytes, long placementRuntimeOverheadBytes,
            long placementSafetyMarginBytes, long modelBytes,
            int layers, int kvHeads, int headDim, int trainedContext,
            int requestedContext, int promptTokens, int requestedMaxTokens,
            Policy policy, long fixedStateBytes) {
        if (fixedStateBytes < 0L) throw new IllegalArgumentException("NEGATIVE_RECURRENT_STATE_BYTES");
        if (placement == null) throw new IllegalArgumentException("placement is null");
        if (policy == null) throw new IllegalArgumentException("policy is null");
        if (layers <= 0 || kvHeads <= 0 || headDim <= 0 || trainedContext <= 0) {
            throw new IllegalArgumentException("invalid LLAMA topology");
        }
        if (requestedContext <= 0) requestedContext = 4096;
        if (promptTokens < 0) promptTokens = 0;
        if (requestedMaxTokens <= 0) requestedMaxTokens = 1;

        int requested = Math.min(requestedContext, trainedContext);
        long bytesPerToken = mul(mul(mul((long) layers, (long) kvHeads),
                (long) headDim), 2L * Float.BYTES);
        long requestedKv = mul(bytesPerToken, requested);

        final MemoryKind kind;
        final long workspace;
        final long safety;
        final long budget;
        final boolean verified;

        if (placement == KAIModelPlacement.GPU) {
            kind = MemoryKind.CUDA_VRAM;
            workspace = add(property("kai.llama.memory.gpuWorkspaceBytes",
                    Math.max(placementRuntimeOverheadBytes, 512L * MIB)), fixedStateBytes);
            safety = property("kai.llama.memory.gpuSafetyMarginBytes",
                    Math.max(placementSafetyMarginBytes, 256L * MIB));
            budget = Math.max(0L, placementFreeVramBytes);
            verified = budget > 0L;
        } else {
            kind = MemoryKind.HOST_RAM;
            workspace = add(property("kai.llama.memory.cpuWorkspaceBytes", DEFAULT_CPU_WORKSPACE), fixedStateBytes);
            safety = property("kai.llama.memory.cpuSafetyMarginBytes", DEFAULT_CPU_SAFETY);
            KAIRamInfo ram = KAIRamInfo.query();
            // The model is already loaded/mapped at this point. Add modelBytes to
            // current free RAM so the common total formula remains comparable to
            // GPU admission while the incremental KV/workspace requirement is
            // checked against currently free physical memory.
            budget = ram.available() ? add(ram.freeBytes(), Math.max(0L, modelBytes)) : 0L;
            verified = ram.available() && budget > 0L;
        }

        long fixed = add(add(Math.max(0L, modelBytes), workspace), safety);
        long requestedTotal = add(fixed, requestedKv);

        if (!verified) {
            int output = Math.max(0, Math.min(requestedMaxTokens, requested - promptTokens));
            return new Plan(policy, kind, requested, requested, trainedContext, promptTokens,
                    requestedMaxTokens, output, Math.max(0L, modelBytes), bytesPerToken,
                    requestedKv, requestedKv, workspace, safety, budget,
                    requestedTotal, requestedTotal, false, false,
                    "MEMORY_PROBE_UNAVAILABLE");
        }

        if (requestedTotal <= budget) {
            int output = Math.max(0, Math.min(requestedMaxTokens, requested - promptTokens));
            return new Plan(policy, kind, requested, requested, trainedContext, promptTokens,
                    requestedMaxTokens, output, Math.max(0L, modelBytes), bytesPerToken,
                    requestedKv, requestedKv, workspace, safety, budget,
                    requestedTotal, requestedTotal, false, true, "REQUESTED_CONTEXT_FITS");
        }

        if (policy == Policy.STRICT) {
            throw exhausted(kind, requested, promptTokens, requestedMaxTokens,
                    requestedTotal, budget, requestedKv, workspace, safety,
                    "STRICT_CONTEXT_EXCEEDS_MEMORY_BUDGET");
        }

        long availableForKv = budget > fixed ? budget - fixed : 0L;
        long rawSafe = bytesPerToken == 0L ? 0L : availableForKv / bytesPerToken;
        int safeContext = (int) Math.min((long) requested, Math.min((long) trainedContext, rawSafe));
        int quantum = Math.max(1, Integer.getInteger(
                "kai.llama.memory.contextQuantum", DEFAULT_CONTEXT_QUANTUM));
        if (safeContext >= quantum) safeContext = (safeContext / quantum) * quantum;

        int minimum = Math.max(1, Integer.getInteger(
                "kai.llama.memory.minContextSize", DEFAULT_MIN_CONTEXT));
        int promptMinimum = addInt(promptTokens, 1);
        int requiredMinimum = Math.max(minimum, promptMinimum);
        if (safeContext < requiredMinimum) {
            throw exhausted(kind, requested, promptTokens, requestedMaxTokens,
                    requestedTotal, budget, requestedKv, workspace, safety,
                    "NO_SAFE_CONTEXT_AVAILABLE:max=" + safeContext
                    + ",minimum=" + requiredMinimum);
        }

        long effectiveKv = mul(bytesPerToken, safeContext);
        long effectiveTotal = add(fixed, effectiveKv);
        int effectiveOutput = Math.max(0,
                Math.min(requestedMaxTokens, safeContext - promptTokens));
        return new Plan(policy, kind, requested, safeContext, trainedContext, promptTokens,
                requestedMaxTokens, effectiveOutput, Math.max(0L, modelBytes), bytesPerToken,
                requestedKv, effectiveKv, workspace, safety, budget,
                requestedTotal, effectiveTotal, true, true,
                "ADAPTED_TO_MEMORY_BUDGET");
    }

    private static KAIResourceExhaustedException exhausted(MemoryKind kind,
            int requestedContext, int promptTokens, int requestedMaxTokens,
            long requestedTotal, long budget, long kvBytes,
            long workspace, long safety, String reason) {
        return new KAIResourceExhaustedException(
                "LLAMA memory preflight rejected: kind=" + kind
                + " requestedContext=" + requestedContext
                + " promptTokens=" + promptTokens
                + " maxTokens=" + requestedMaxTokens
                + " requestedBytes=" + requestedTotal
                + " availableBytes=" + budget
                + " kvBytes=" + kvBytes
                + " workspaceBytes=" + workspace
                + " safetyBytes=" + safety
                + " reason=" + reason,
                kind.name(), requestedContext, requestedTotal, budget, reason);
    }

    private static long property(String key, long fallback) {
        String value = System.getProperty(key);
        if (value == null || value.isBlank()) return Math.max(0L, fallback);
        try { return Math.max(0L, Long.parseLong(value.trim())); }
        catch (RuntimeException failure) { return Math.max(0L, fallback); }
    }

    private static int addInt(int a, int b) {
        return a > Integer.MAX_VALUE - b ? Integer.MAX_VALUE : a + b;
    }

    private static long add(long a, long b) {
        if (a < 0L) a = 0L;
        if (b < 0L) b = 0L;
        return a > Long.MAX_VALUE - b ? Long.MAX_VALUE : a + b;
    }

    private static long mul(long a, long b) {
        if (a <= 0L || b <= 0L) return 0L;
        return a > Long.MAX_VALUE / b ? Long.MAX_VALUE : a * b;
    }
}
