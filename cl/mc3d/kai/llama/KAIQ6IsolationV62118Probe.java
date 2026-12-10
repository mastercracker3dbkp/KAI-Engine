package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 diagnostic-only real-model Q6_K isolation probe.
 *
 * Runs one real Q6_K projection without Q4 or a Transformer forward. The
 * regular V6.32.0 MemorySegment/F32-row kernel is forced only for the duration
 * of the probe, then the previous Q6 mode and active worker count are restored.
 *
 * For each worker count (4/6/8 by default) the probe executes one warm-up and
 * ten measured passes. Each pass reports wall time, tracked allocations per
 * output row and HotSpot compiler-time delta. A short controller-thread sleep
 * happens only after the measured projection, never inside a Q6 worker/kernel.
 */
public final class KAIQ6IsolationV62118Probe {

    private static final int PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Isolation.passes", 10));
    private static final int INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q6Isolation.interPassSleepMs", 50)));
    private static final int[] THREADS = configuredThreads();

    private KAIQ6IsolationV62118Probe() { }

    public static int passes() { return PASSES; }
    public static int interPassSleepMs() { return INTER_PASS_SETTLE_MS; }
    public static int[] threadCandidates() { return THREADS.clone(); }

    /** Executes the probe and writes detailed pass lines to stdout. */
    public static Result run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");

        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException(
                    "Q6 isolation V6.32.0 targets the CPU fallback kernel; Phoenix general GPU compute is active");
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ6(weights);
        if (matrix == null) {
            throw new IllegalStateException("No real Q6_K matrix found in loaded model");
        }

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];

        int originalThreads = KAICpuParallelExecutor.threads();
        KAIQ6_KCodec.DecodeMode originalMode = KAIQ6_KCodec.activeDecodeMode();
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        double globalBestMs = Double.POSITIVE_INFINITY;
        double globalBestBytesPerRow = Double.POSITIVE_INFINITY;
        int bestThreadsByTime = -1;
        int bestThreadsByAllocation = -1;
        int measuredPasses = 0;

        System.out.println("============================================================");
        System.out.println(" KAI Q6 ISOLATION TEST V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-ISO] matrix=%s type=%s rows=%d cols=%d passes=%d interPassSleep.ms=%d%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), PASSES,
                INTER_PASS_SETTLE_MS);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-ISO] forced.mode=%s original.mode=%s original.threads=%d candidates=%s allocDiagnostics=%s%n",
                KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW),
                KAIQ6_KCodec.modeName(originalMode), originalThreads,
                java.util.Arrays.toString(THREADS), KAICpuAllocationDiagnostics.status());
        System.out.println("[KAI-Q6-ISO] historical.best.fullDecode.q6.bytesPerRow=0.076 historical.best.fullDecode.q6.ms=527.881 (232 calls; reference only)");

        try {
            // Diagnostic-only: use exactly the production kernel body that was
            // present in the best V6.32.0 run. Do not alter persisted profile.
            KAIQ6_KCodec.setBenchmarkDecodeMode(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();

            for (int requestedThreads : THREADS) {
                int threads = KAICpuParallelExecutor.setThreads(requestedThreads);
                Pass warmup = measure(matrix, router, input, output, compiler, true, 0, threads);
                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-ISO] threads=%d warmup ms=%.3f alloc.bytes=%d bytesPerRow=%.6f compilerDelta.ms=%d checksum=%.9f%n",
                        threads, warmup.ms(), warmup.allocatedBytes(), warmup.bytesPerRow(),
                        warmup.compilerDeltaMs(), warmup.checksum());

                for (int passIndex = 1; passIndex <= PASSES; passIndex++) {
                    Pass pass = measure(matrix, router, input, output, compiler, false, passIndex, threads);
                    measuredPasses++;
                    if (pass.ms() < globalBestMs) {
                        globalBestMs = pass.ms();
                        bestThreadsByTime = threads;
                    }
                    if (pass.bytesPerRow() < globalBestBytesPerRow) {
                        globalBestBytesPerRow = pass.bytesPerRow();
                        bestThreadsByAllocation = threads;
                    }
                    System.out.printf(Locale.ROOT,
                            "[KAI-Q6-ISO] threads=%d pass=%02d ms=%.3f alloc.bytes=%d bytesPerRow=%.6f compilerDelta.ms=%d checksum=%.9f%n",
                            threads, passIndex, pass.ms(), pass.allocatedBytes(),
                            pass.bytesPerRow(), pass.compilerDeltaMs(), pass.checksum());
                }
            }
        } finally {
            KAIQ6_KCodec.setBenchmarkDecodeMode(originalMode);
            KAICpuParallelExecutor.setThreads(originalThreads);
            // Leave ordinary model diagnostics clean for a later preload or generation.
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        System.out.printf(Locale.ROOT,
                "[KAI-Q6-ISO] RESULT measuredPasses=%d best.ms=%.3f best.ms.threads=%d best.bytesPerRow=%.6f best.bytesPerRow.threads=%d restored.mode=%s restored.threads=%d%n",
                measuredPasses, globalBestMs, bestThreadsByTime,
                globalBestBytesPerRow, bestThreadsByAllocation,
                KAIQ6_KCodec.modeName(KAIQ6_KCodec.activeDecodeMode()),
                KAICpuParallelExecutor.threads());
        System.out.println("============================================================");

        return new Result(
                matrix.name(), matrix.rows(), matrix.cols(), measuredPasses,
                globalBestMs, bestThreadsByTime,
                globalBestBytesPerRow, bestThreadsByAllocation,
                originalThreads, KAIQ6_KCodec.modeName(originalMode));
    }

    private static Pass measure(
            KAILlamaWeightMatrix matrix,
            KAITensorExecutionRouter router,
            float[] input,
            float[] output,
            CompilationMXBean compiler,
            boolean warmup,
            int passIndex,
            int threads) {

        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long compilerBefore = compilerMillis(compiler);
        long start = System.nanoTime();
        matrix.matVecInto(router, input, output, null);
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();

        // Consume output outside the timed projection. This also makes the
        // real result observable without contaminating the kernel timing.
        double checksum = checksum(output);

        // Give HotSpot compiler threads a deterministic opportunity to finish
        // work triggered by this pass. This sleep is controller-only.
        if (INTER_PASS_SETTLE_MS > 0) {
            try {
                Thread.sleep(INTER_PASS_SETTLE_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
        }
        long compilerAfter = compilerMillis(compiler);

        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore)
                : -1L;
        double bytesPerRow = allocated >= 0L
                ? (double) allocated / (double) matrix.rows()
                : Double.NaN;
        long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                ? Math.max(0L, compilerAfter - compilerBefore)
                : -1L;
        return new Pass(
                warmup, passIndex, threads, elapsed / 1_000_000.0,
                allocated, bytesPerRow, compilerDelta, checksum);
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try {
            return compiler.getTotalCompilationTime();
        } catch (Throwable ignored) {
            return -1L;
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

    /** Prefer a middle-layer FFN down projection because it dominates Q6 use. */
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
            for (KAILlamaWeightMatrix matrix : candidates) {
                if (matrix.type() == KAITensorType.Q6_K) return matrix;
            }
        }
        return null;
    }

    private static int[] configuredThreads() {
        String raw = System.getProperty("kai.cpu.q6Isolation.threads", "4,6,8");
        java.util.LinkedHashSet<Integer> values = new java.util.LinkedHashSet<>();
        for (String token : raw.split(",")) {
            try {
                int value = Integer.parseInt(token.trim());
                if (value > 0) {
                    values.add(Math.min(value, Math.max(1, Runtime.getRuntime().availableProcessors())));
                }
            } catch (NumberFormatException ignored) { }
        }
        if (values.isEmpty()) values.add(Math.min(4, Math.max(1, Runtime.getRuntime().availableProcessors())));
        int[] out = new int[values.size()];
        int i = 0;
        for (Integer value : values) out[i++] = value;
        return out;
    }

    public record Result(
            String matrix,
            int rows,
            int cols,
            int measuredPasses,
            double bestMs,
            int bestThreadsByTime,
            double bestBytesPerRow,
            int bestThreadsByAllocation,
            int restoredThreads,
            String restoredMode) {

        public String summary() {
            return String.format(Locale.ROOT,
                    "Q6 isolation complete: matrix=%s %dx%d, passes=%d, best=%.3f ms @ %d threads, best allocation=%.6f B/row @ %d threads; restored=%d threads/%s",
                    matrix, rows, cols, measuredPasses, bestMs, bestThreadsByTime,
                    bestBytesPerRow, bestThreadsByAllocation, restoredThreads, restoredMode);
        }
    }

    private record Pass(
            boolean warmup,
            int passIndex,
            int threads,
            double ms,
            long allocatedBytes,
            double bytesPerRow,
            long compilerDeltaMs,
            double checksum) { }
}
