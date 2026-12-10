package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 warmup-only production-Q4 warmup immediately before a real prompt.
 *
 * <p>This is intentionally not an autotuner and never changes Q4 selection.
 * It executes only the already-proven production Q4 V4 body against one real
 * GGUF Q4_K matrix, using the explicit UI worker override when present, otherwise the current
 * executor worker count. V6.32.0 warmup never reads an autotune/profile result.  Repeated full-matrix passes let HotSpot/C2 and Vector API
 * settle while allocation, time, compiler activity and GC activity are
 * observed.  The JIT state is intentionally left intact for the following
 * prompt; only the executor's previous active worker count is restored.</p>
 */
public final class KAIQ4WarmupV62122Probe {

    private static final int MIN_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q4Warmup.minPasses", 3));
    private static final int MAX_PASSES = Math.max(MIN_PASSES,
            Integer.getInteger("kai.cpu.q4Warmup.maxPasses", 10));
    private static final int REQUIRED_STABLE_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q4Warmup.requiredStablePasses", 2));
    private static final double GOOD_BYTES_PER_ROW = Math.max(0.0,
            Double.parseDouble(System.getProperty("kai.cpu.q4Warmup.goodBytesPerRow", "1.0")));
    private static final double STABLE_TIME_PERCENT = Math.max(0.1,
            Double.parseDouble(System.getProperty("kai.cpu.q4Warmup.stableTimePct", "3.0")));
    private static final int INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q4Warmup.interPassSleepMs", 50)));

    private static volatile Result LAST_RESULT;
    private static volatile long LAST_COMPLETED_NANOS = -1L;

    private KAIQ4WarmupV62122Probe() { }

    public static int minPasses() { return MIN_PASSES; }
    public static int maxPasses() { return MAX_PASSES; }
    public static int requiredStablePasses() { return REQUIRED_STABLE_PASSES; }
    public static double goodBytesPerRow() { return GOOD_BYTES_PER_ROW; }
    public static double stableTimePercent() { return STABLE_TIME_PERCENT; }
    public static int interPassSleepMs() { return INTER_PASS_SETTLE_MS; }
    public static Result lastResult() { return LAST_RESULT; }

    public static double millisSinceLastWarmup() {
        long completed = LAST_COMPLETED_NANOS;
        return completed > 0L ? (System.nanoTime() - completed) / 1_000_000.0 : Double.NaN;
    }

    public static Result run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException("V6.32.0 Q4 warmup targets CPU fallback; GPU compute is active");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            throw new IllegalStateException("V6.32.0 Q4 warmup requires allocation diagnostics: "
                    + KAICpuAllocationDiagnostics.status());
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ4(weights);
        if (matrix == null) {
            throw new IllegalStateException("No real Q4_K matrix found in loaded model");
        }
        if (!KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available()) {
            throw new IllegalStateException("Production Q4 V4 unavailable: "
                    + KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.status());
        }

        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];
        int blocksPerRow = matrix.cols() / KAIQ4_KCodec.BLOCK_ELEMENTS;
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

        System.out.println("============================================================");
        System.out.println(" KAI Q4 PRODUCTION WARMUP V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-Q4-WARMUP] matrix=%s type=%s rows=%d cols=%d blocksPerRow=%d kernel=Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), blocksPerRow);
        System.out.printf(Locale.ROOT,
                "[KAI-Q4-WARMUP] threads.requested=%d threads.effective=%d threads.original=%d uiOverride=%s minPasses=%d maxPasses=%d requiredStable=%d good.B/row<=%.3f stableTime<=%.2f%% interPassSleep.ms=%d%n",
                requestedThreads, selectedThreads, originalThreads,
                KAICpuThreadAutotuner.uiThreadOverrideEnabled(),
                MIN_PASSES, MAX_PASSES, REQUIRED_STABLE_PASSES,
                GOOD_BYTES_PER_ROW, STABLE_TIME_PERCENT, INTER_PASS_SETTLE_MS);

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            for (int pass = 1; pass <= MAX_PASSES; pass++) {
                passes = pass;
                long compilerBefore = compilerMillis(compiler);
                long gcBefore = gcCount();
                last = measure(matrix, input, output, blocksPerRow);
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
                        && last.bytesPerRow() <= GOOD_BYTES_PER_ROW;
                boolean timeStable = Double.isFinite(deltaPct)
                        && deltaPct <= STABLE_TIME_PERCENT;
                boolean stable = allocationGood && timeStable;
                stablePasses = stable ? stablePasses + 1 : 0;

                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] pass=%02d threads=%d ms=%.3f deltaPct=%s B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f alloc.good=%s time.stable=%s stable.count=%d%n",
                        pass, selectedThreads, last.ms(),
                        Double.isFinite(deltaPct) ? String.format(Locale.ROOT, "%.3f", deltaPct) : "N/A",
                        last.bytesPerRow(), last.bytesPerBlock(), compilerDelta, gcDelta,
                        last.checksum(), allocationGood, timeStable, stablePasses);

                if (pass >= MIN_PASSES && stablePasses >= REQUIRED_STABLE_PASSES) {
                    stopReason = "C2_STABLE";
                    break;
                }
                previousMs = last.ms();
                settle();
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        long totalNanos = System.nanoTime() - totalStart;
        boolean stable = "C2_STABLE".equals(stopReason);
        Result result = new Result(
                stable, stopReason, matrix.name(), matrix.rows(), matrix.cols(), blocksPerRow,
                passes, selectedThreads, originalThreads, totalNanos,
                bestMs, last.ms(), bestBytesPerRow, last.bytesPerRow(),
                bestBytesPerBlock, last.bytesPerBlock(), last.checksum(),
                totalCompilerDeltaMs, totalGcDelta);
        LAST_RESULT = result;
        LAST_COMPLETED_NANOS = System.nanoTime();

        System.out.printf(Locale.ROOT,
                "[KAI-Q4-WARMUP] RESULT status=%s passes=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f best.B/block=%.6f final.B/block=%.6f compilerDelta.total.ms=%d gcDelta.total=%d restored.threads=%d%n",
                stopReason, passes, totalNanos / 1_000_000.0, bestMs, last.ms(),
                bestBytesPerRow, last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                totalCompilerDeltaMs, totalGcDelta, KAICpuParallelExecutor.threads());
        System.out.println("============================================================");
        return result;
    }

    private static Measure measure(KAILlamaWeightMatrix matrix, float[] input,
                                   float[] output, int blocksPerRow) {
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        // Exact production Q4 V4 body; package-private path already used by the
        // V6.32.0 C2 probe, here executed over the complete real matrix.
        matrix.q4C2WarmupV62120Into(input, output, matrix.rows());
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
        // V6.32.0 warmup-only policy: never consult a cached/persistent
        // autotune result. A fixed UI thread count is authoritative; AUTO
        // simply warms with the executor count that is active right now.
        if (KAICpuThreadAutotuner.uiThreadOverrideEnabled()) {
            return KAICpuThreadAutotuner.uiThreadOverrideThreads();
        }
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

    private static void settle() {
        if (INTER_PASS_SETTLE_MS <= 0) return;
        try {
            Thread.sleep(INTER_PASS_SETTLE_MS);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
        }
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

    private static KAILlamaWeightMatrix representativeQ4(KAILlamaForwardWeights weights) {
        KAILlamaDecoderWeights decoder = weights.decoder();
        int count = decoder.layerCount();
        int middle = count / 2;
        for (int offset = 0; offset < count; offset++) {
            int layerIndex = (middle + offset) % count;
            KAILlamaTransformerBlockWeights layer = decoder.layer(layerIndex);
            KAILlamaWeightMatrix[] preferred = {
                    layer.ffnGate(), layer.ffnUp(), layer.query(), layer.attentionOutput(),
                    layer.key(), layer.value(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix candidate : preferred) {
                if (candidate.type() == KAITensorType.Q4_K) return candidate;
            }
        }
        if (weights.output().type() == KAITensorType.Q4_K) return weights.output();
        return null;
    }

    private record Measure(double ms, long allocatedBytes, double bytesPerRow,
                           double bytesPerBlock, double checksum) {
        static Measure unmeasured() {
            return new Measure(Double.NaN, -1L, Double.NaN, Double.NaN, Double.NaN);
        }
    }

    public record Result(boolean stable, String stopReason, String matrix,
                         int rows, int cols, int blocksPerRow, int passes,
                         int warmupThreads, int restoredThreads, long totalNanos,
                         double bestMs, double finalMs,
                         double bestBytesPerRow, double finalBytesPerRow,
                         double bestBytesPerBlock, double finalBytesPerBlock,
                         double checksum, long compilerDeltaMillis, long gcDelta) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q4 warmup complete: status=%s matrix=%s %dx%d passes=%d threads=%d best/final=%.3f/%.3f ms final=%.6f B/row %.6f B/block compiler=%d ms GC=%d; JIT state retained for prompt",
                    stopReason, matrix, rows, cols, passes, warmupThreads,
                    bestMs, finalMs, finalBytesPerRow, finalBytesPerBlock,
                    compilerDeltaMillis, gcDelta);
        }
    }
}
