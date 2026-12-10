package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelPlacement;

/** Deterministic V6.37.0 memory-admission tests; no CUDA driver or GGUF needed. */
public final class KAILlamaMemoryPlannerSelfTest {
    private static final long GIB = 1024L * 1024L * 1024L;
    private static final long MIB = 1024L * 1024L;

    private KAILlamaMemoryPlannerSelfTest() { }

    public static void main(String[] args) {
        String[] keys = {
                "kai.llama.memory.gpuWorkspaceBytes",
                "kai.llama.memory.gpuSafetyMarginBytes",
                "kai.llama.memory.contextQuantum",
                "kai.llama.memory.minContextSize"
        };
        String[] old = new String[keys.length];
        for (int i=0;i<keys.length;i++) old[i]=System.getProperty(keys[i]);
        try {
            System.setProperty("kai.llama.memory.gpuWorkspaceBytes", Long.toString(562L * MIB));
            System.setProperty("kai.llama.memory.gpuSafetyMarginBytes", Long.toString(256L * MIB));
            System.setProperty("kai.llama.memory.contextQuantum", "256");
            System.setProperty("kai.llama.memory.minContextSize", "512");

            long modelBytes = 4_683_073_248L;
            KAILlamaMemoryPlanner.Plan adaptive = KAILlamaMemoryPlanner.planGeometry(
                    KAIModelPlacement.GPU, 8L * GIB, 562L * MIB, 256L * MIB,
                    modelBytes, 28, 4, 128, 32768,
                    32768, 256, 512, KAILlamaMemoryPlanner.Policy.ADAPTIVE);
            require(adaptive.adapted(), "32K must adapt on an 8 GiB budget");
            require(adaptive.effectiveContext() < 32768, "effective context must shrink");
            require(adaptive.effectiveContext() >= 4096, "adaptive context unexpectedly tiny");
            require(adaptive.effectiveTotalBytes() <= adaptive.availableBudgetBytes(),
                    "effective plan exceeds budget");
            require(adaptive.requestedKvBytes() == 3_758_096_384L,
                    "DeepSeek 32K KV estimate changed: " + adaptive.requestedKvBytes());

            KAILlamaMemoryPlanner.Plan small = KAILlamaMemoryPlanner.planGeometry(
                    KAIModelPlacement.GPU, 8L * GIB, 562L * MIB, 256L * MIB,
                    modelBytes, 28, 4, 128, 32768,
                    4096, 256, 512, KAILlamaMemoryPlanner.Policy.ADAPTIVE);
            require(!small.adapted() && small.effectiveContext() == 4096,
                    "4K should fit without adaptation");

            boolean strictRejected = false;
            try {
                KAILlamaMemoryPlanner.planGeometry(
                        KAIModelPlacement.GPU, 8L * GIB, 562L * MIB, 256L * MIB,
                        modelBytes, 28, 4, 128, 32768,
                        32768, 256, 512, KAILlamaMemoryPlanner.Policy.STRICT);
            } catch (KAIResourceExhaustedException expected) {
                strictRejected = expected.requestedContext() == 32768
                        && "CUDA_VRAM".equals(expected.resourceKind());
            }
            require(strictRejected, "STRICT must reject oversized 32K context");

            boolean promptRejected = false;
            try {
                KAILlamaMemoryPlanner.planGeometry(
                        KAIModelPlacement.GPU, 5L * GIB, 562L * MIB, 256L * MIB,
                        modelBytes, 28, 4, 128, 32768,
                        32768, 4096, 512, KAILlamaMemoryPlanner.Policy.ADAPTIVE);
            } catch (KAIResourceExhaustedException expected) {
                promptRejected = expected.reasonCode().startsWith("NO_SAFE_CONTEXT_AVAILABLE");
            }
            require(promptRejected, "planner must fail before allocation when prompt cannot fit");

            System.out.println("KAILlamaMemoryPlannerSelfTest PASS V6.37.0"
                    + " deepSeek32kKv=" + adaptive.requestedKvBytes()
                    + " adaptiveContext=" + adaptive.effectiveContext()
                    + " requestedBytes=" + adaptive.requestedTotalBytes()
                    + " effectiveBytes=" + adaptive.effectiveTotalBytes()
                    + " strictRejected=true promptRejected=true");
        } finally {
            for (int i=0;i<keys.length;i++) restore(keys[i],old[i]);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key,value);
    }
}
