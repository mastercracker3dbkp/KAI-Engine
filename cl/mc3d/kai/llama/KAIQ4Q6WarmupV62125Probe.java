package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 production K-quant warmup immediately before a real prompt.
 *
 * <p>The warmup is deliberately not an autotuner. It executes the already
 * selected/known production kernels only: regular Q6 F32-row first, then Q4
 * V4 last. Both use real GGUF matrices and the same effective decode worker
 * count selected by the UI/autotuner. No kernel selection, profile warmup,
 * full-topology pass or Q6 failover is performed here.</p>
 */
public final class KAIQ4Q6WarmupV62125Probe {

    private static final int Q6_MIN_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Warmup.minPasses", 3));
    private static final int Q6_MAX_PASSES = Math.max(Q6_MIN_PASSES,
            Integer.getInteger("kai.cpu.q6Warmup.maxPasses", 10));
    private static final int Q6_REQUIRED_STABLE_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Warmup.requiredStablePasses", 2));
    private static final double Q6_GOOD_BYTES_PER_ROW = Math.max(0.0,
            Double.parseDouble(System.getProperty("kai.cpu.q6Warmup.goodBytesPerRow", "1.0")));
    private static final double Q6_STABLE_TIME_PERCENT = Math.max(0.1,
            Double.parseDouble(System.getProperty("kai.cpu.q6Warmup.stableTimePct", "3.0")));
    private static final int Q6_INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q6Warmup.interPassSleepMs", 50)));

    private static volatile CombinedResult LAST_RESULT;
    private static volatile long LAST_COMPLETED_NANOS = -1L;

    private KAIQ4Q6WarmupV62125Probe() { }

    public static int q6MinPasses() { return Q6_MIN_PASSES; }
    public static int q6MaxPasses() { return Q6_MAX_PASSES; }
    public static int q6RequiredStablePasses() { return Q6_REQUIRED_STABLE_PASSES; }
    public static double q6GoodBytesPerRow() { return Q6_GOOD_BYTES_PER_ROW; }
    public static double q6StableTimePercent() { return Q6_STABLE_TIME_PERCENT; }
    public static int q6InterPassSleepMs() { return Q6_INTER_PASS_SETTLE_MS; }
    public static CombinedResult lastResult() { return LAST_RESULT; }

    public static double millisSinceLastWarmup() {
        long completed = LAST_COMPLETED_NANOS;
        return completed > 0L ? (System.nanoTime() - completed) / 1_000_000.0 : Double.NaN;
    }

    /** Q6 first, Q4 last so Q4 remains the final intensely exercised hot body. */
    public static CombinedResult run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException(
                    "V6.32.0 Q4+Q6 warmup targets CPU fallback; GPU compute is active");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            throw new IllegalStateException(
                    "V6.32.0 Q4+Q6 warmup requires allocation diagnostics: "
                            + KAICpuAllocationDiagnostics.status());
        }

        long totalStart = System.nanoTime();
        System.out.println("============================================================");
        System.out.println(" KAI Q4 + Q6 PRODUCTION WARMUP V6.32.0");
        System.out.println("============================================================");
        System.out.println("[KAI-KQUANT-WARMUP] order=Q6_REGULAR_THEN_Q4_V4 context.profileWarmup=false fullTopology=false autotune=false q6Failover=false");

        Q6Result q6 = runQ6(model);
        // Existing Q4 probe already executes the exact production V4 body and
        // leaves its JIT state intact. Running it second is intentional.
        KAIQ4WarmupV62122Probe.Result q4 = KAIQ4WarmupV62122Probe.run(model, compute);

        boolean stable = q6.stable() && q4.stable();
        String status;
        if (stable) status = "READY_Q4_Q6_C2_STABLE";
        else if (!q6.stable() && !q4.stable()) status = "PARTIAL_Q6_BAD_Q4_BAD";
        else if (!q6.stable()) status = "PARTIAL_Q6_BAD_Q4_GOOD";
        else status = "PARTIAL_Q6_GOOD_Q4_BAD";

        long totalNanos = System.nanoTime() - totalStart;
        CombinedResult result = new CombinedResult(stable, status, q6, q4, totalNanos);
        LAST_RESULT = result;
        LAST_COMPLETED_NANOS = System.nanoTime();

        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-WARMUP] RESULT status=%s total.ms=%.3f threads=%d q6.status=%s q6.passes=%d q6.final.B/row=%.6f q6.final.B/block=%.6f q4.status=%s q4.passes=%d q4.final.B/row=%.6f q4.final.B/block=%.6f%n",
                status, totalNanos / 1_000_000.0, q4.warmupThreads(),
                q6.stopReason(), q6.passes(), q6.finalBytesPerRow(), q6.finalBytesPerBlock(),
                q4.stopReason(), q4.passes(), q4.finalBytesPerRow(), q4.finalBytesPerBlock());
        System.out.println("============================================================");
        return result;
    }

    private static Q6Result runQ6(KAILlamaModel model) {
        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ6(weights);
        if (matrix == null) {
            throw new IllegalStateException("No real Q6_K matrix found in loaded model");
        }
        if (!KAIQ6KMemorySegmentF32RowKernel.available()) {
            throw new IllegalStateException("Production Q6 regular F32-row unavailable: "
                    + KAIQ6KMemorySegmentF32RowKernel.status());
        }

        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];
        int blocksPerRow = matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS;
        int originalThreads = KAICpuParallelExecutor.threads();
        int requestedThreads = effectiveDecodeThreads(originalThreads);
        int selectedThreads = Math.max(1, Math.min(requestedThreads,
                KAICpuParallelExecutor.availableProcessors()));
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        int passes = 0;
        int stablePasses = 0;
        double previousMs = Double.NaN;
        double bestMs = Double.POSITIVE_INFINITY;
        double bestBytesPerRow = Double.POSITIVE_INFINITY;
        double bestBytesPerBlock = Double.POSITIVE_INFINITY;
        Measure last = Measure.unmeasured();
        long totalCompilerDeltaMs = 0L;
        long totalGcDelta = 0L;
        long totalStart = System.nanoTime();
        String stopReason = "MAX_PASSES_REACHED";

        System.out.println("------------------------------------------------------------");
        System.out.println(" KAI Q6 REGULAR PRODUCTION WARMUP V6.32.0");
        System.out.println("------------------------------------------------------------");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] matrix=%s type=%s rows=%d cols=%d blocksPerRow=%d kernel=Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), blocksPerRow);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] threads.requested=%d threads.effective=%d threads.original=%d uiOverride=%s minPasses=%d maxPasses=%d requiredStable=%d good.B/row<=%.3f stableTime<=%.2f%% interPassSleep.ms=%d%n",
                requestedThreads, selectedThreads, originalThreads,
                KAICpuThreadAutotuner.uiThreadOverrideEnabled(),
                Q6_MIN_PASSES, Q6_MAX_PASSES, Q6_REQUIRED_STABLE_PASSES,
                Q6_GOOD_BYTES_PER_ROW, Q6_STABLE_TIME_PERCENT, Q6_INTER_PASS_SETTLE_MS);

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            for (int pass = 1; pass <= Q6_MAX_PASSES; pass++) {
                passes = pass;
                long compilerBefore = compilerMillis(compiler);
                long gcBefore = gcCount();
                last = measureQ6(matrix, input, output, blocksPerRow);
                long compilerAfter = compilerMillis(compiler);
                long gcAfter = gcCount();

                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
                long gcDelta = gcBefore >= 0L && gcAfter >= 0L
                        ? Math.max(0L, gcAfter - gcBefore) : -1L;
                if (compilerDelta >= 0L) totalCompilerDeltaMs += compilerDelta;
                if (gcDelta >= 0L) totalGcDelta += gcDelta;

                bestMs = Math.min(bestMs, last.ms());
                bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());

                double deltaPct = Double.isFinite(previousMs) && previousMs > 0.0
                        ? Math.abs(last.ms() - previousMs) * 100.0 / previousMs
                        : Double.NaN;
                boolean allocationGood = Double.isFinite(last.bytesPerRow())
                        && last.bytesPerRow() <= Q6_GOOD_BYTES_PER_ROW;
                boolean timeStable = Double.isFinite(deltaPct)
                        && deltaPct <= Q6_STABLE_TIME_PERCENT;
                boolean passStable = allocationGood && timeStable;
                stablePasses = passStable ? stablePasses + 1 : 0;

                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-WARMUP] pass=%02d threads=%d ms=%.3f deltaPct=%s B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f alloc.good=%s time.stable=%s stable.count=%d%n",
                        pass, selectedThreads, last.ms(),
                        Double.isFinite(deltaPct) ? String.format(Locale.ROOT, "%.3f", deltaPct) : "N/A",
                        last.bytesPerRow(), last.bytesPerBlock(), compilerDelta, gcDelta,
                        last.checksum(), allocationGood, timeStable, stablePasses);

                if (pass >= Q6_MIN_PASSES && stablePasses >= Q6_REQUIRED_STABLE_PASSES) {
                    stopReason = "C2_STABLE";
                    break;
                }
                previousMs = last.ms();
                settleQ6();
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        long totalNanos = System.nanoTime() - totalStart;
        Q6Result result = new Q6Result(
                "C2_STABLE".equals(stopReason), stopReason,
                matrix.name(), matrix.rows(), matrix.cols(), blocksPerRow,
                passes, selectedThreads, originalThreads, totalNanos,
                bestMs, last.ms(), bestBytesPerRow, last.bytesPerRow(),
                bestBytesPerBlock, last.bytesPerBlock(), last.checksum(),
                totalCompilerDeltaMs, totalGcDelta);

        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] RESULT status=%s passes=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f best.B/block=%.6f final.B/block=%.6f compilerDelta.total.ms=%d gcDelta.total=%d restored.threads=%d%n",
                stopReason, passes, totalNanos / 1_000_000.0, bestMs, last.ms(),
                bestBytesPerRow, last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                totalCompilerDeltaMs, totalGcDelta, KAICpuParallelExecutor.threads());
        return result;
    }

    private static Measure measureQ6(KAILlamaWeightMatrix matrix, float[] input,
                                     float[] output, int blocksPerRow) {
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        // Exact regular production Q6 class/body, bypassing AUTO and recovery.
        matrix.q6C2WarmupRegularV62120Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore) : -1L;
        double bytesPerRow = allocated >= 0L
                ? (double) allocated / matrix.rows() : Double.NaN;
        double bytesPerBlock = Double.isFinite(bytesPerRow) && blocksPerRow > 0
                ? bytesPerRow / blocksPerRow : Double.NaN;
        return new Measure(elapsed / 1_000_000.0, allocated, bytesPerRow,
                bytesPerBlock, checksum(output));
    }

    private static int effectiveDecodeThreads(int fallback) {
        if (KAICpuThreadAutotuner.uiThreadOverrideEnabled()) {
            return KAICpuThreadAutotuner.uiThreadOverrideThreads();
        }
        KAICpuThreadAutotuner.Result result = KAICpuThreadAutotuner.lastResult();
        if (result != null && result.decodeThreads() > 0) return result.decodeThreads();
        return fallback;
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try { return compiler.getTotalCompilationTime(); }
        catch (Throwable ignored) { return -1L; }
    }

    private static long gcCount() {
        long total = 0L;
        boolean available = false;
        for (GarbageCollectorMXBean gc : ManagementFactory.getGarbageCollectorMXBeans()) {
            long count = gc.getCollectionCount();
            if (count >= 0L) {
                total += count;
                available = true;
            }
        }
        return available ? total : -1L;
    }

    private static void settleQ6() {
        if (Q6_INTER_PASS_SETTLE_MS <= 0) return;
        try { Thread.sleep(Q6_INTER_PASS_SETTLE_MS); }
        catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); }
    }

    private static double checksum(float[] output) {
        double sum = 0.0;
        for (int i = 0; i < output.length; i++) {
            sum += output[i] * (1.0 + (i & 15) * 0.0001);
        }
        return sum;
    }

    private static float[] deterministicVector(int size) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            int signed = ((i * 17 + 13) & 255) - 128;
            out[i] = signed / 128.0f;
        }
        return out;
    }

    /** Middle-layer FFN down is representative of the dominant Q6 decode role. */
    private static KAILlamaWeightMatrix representativeQ6(KAILlamaForwardWeights weights) {
        KAILlamaDecoderWeights decoder = weights.decoder();
        int count = decoder.layerCount();
        int middle = count / 2;
        for (int offset = 0; offset < count; offset++) {
            int layerIndex = (middle + offset) % count;
            KAILlamaWeightMatrix down = decoder.layer(layerIndex).ffnDown();
            if (down.type() == KAITensorType.Q6_K) return down;
        }
        if (weights.output().type() == KAITensorType.Q6_K) return weights.output();
        for (int layerIndex = 0; layerIndex < count; layerIndex++) {
            KAILlamaTransformerBlockWeights layer = decoder.layer(layerIndex);
            KAILlamaWeightMatrix[] candidates = {
                    layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                    layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix candidate : candidates) {
                if (candidate.type() == KAITensorType.Q6_K) return candidate;
            }
        }
        return null;
    }

    private record Measure(double ms, long allocatedBytes, double bytesPerRow,
                           double bytesPerBlock, double checksum) {
        static Measure unmeasured() {
            return new Measure(Double.NaN, -1L, Double.NaN, Double.NaN, Double.NaN);
        }
    }

    public record Q6Result(boolean stable, String stopReason, String matrix,
                           int rows, int cols, int blocksPerRow, int passes,
                           int warmupThreads, int restoredThreads, long totalNanos,
                           double bestMs, double finalMs,
                           double bestBytesPerRow, double finalBytesPerRow,
                           double bestBytesPerBlock, double finalBytesPerBlock,
                           double checksum, long compilerDeltaMillis, long gcDelta) { }

    public record CombinedResult(boolean stable, String status, Q6Result q6,
                                 KAIQ4WarmupV62122Probe.Result q4,
                                 long totalNanos) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q4+Q6 warmup complete: status=%s threads=%d total=%.3f ms | Q6 %s passes=%d final=%.3f ms %.6f B/row %.6f B/block | Q4 %s passes=%d final=%.3f ms %.6f B/row %.6f B/block; JIT states retained for prompt",
                    status, q4.warmupThreads(), totalNanos / 1_000_000.0,
                    q6.stopReason(), q6.passes(), q6.finalMs(), q6.finalBytesPerRow(), q6.finalBytesPerBlock(),
                    q4.stopReason(), q4.passes(), q4.finalMs(), q4.finalBytesPerRow(), q4.finalBytesPerBlock());
        }
    }
}
