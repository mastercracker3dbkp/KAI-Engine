package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 diagnostic-only real-model Q6_K allocation A/B.
 *
 * A is the byte-for-byte production Q6 F32-row kernel used by the historical
 * V6.32.0 best run. B preserves the same Q6 math and GGUF MemorySegment but
 * changes the Vector API IR shape from castShape+reinterpret + explicit scale
 * broadcasts to B2F convertShape + scalar scale. Production selection is never
 * changed. Each pass reports B/row and B/Q6-block so the observed 0/384/768
 * materialization families can be compared directly.
 */
public final class KAIQ6IsolationV62119Probe {

    private static final int PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Isolation.passes", 10));
    private static final int INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q6Isolation.interPassSleepMs", 50)));
    private static final int[] THREADS = configuredThreads();

    private KAIQ6IsolationV62119Probe() { }

    public static int passes() { return PASSES; }
    public static int interPassSleepMs() { return INTER_PASS_SETTLE_MS; }
    public static int[] threadCandidates() { return THREADS.clone(); }

    public static Result run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException("Q6 isolation V6.32.0 targets CPU fallback; GPU compute is active");
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ6(weights);
        if (matrix == null) throw new IllegalStateException("No real Q6_K matrix found in loaded model");
        if (!KAIQ6KMemorySegmentF32RowB2FV62119Kernel.available()) {
            throw new IllegalStateException("Q6 B2F diagnostic unavailable: "
                    + KAIQ6KMemorySegmentF32RowB2FV62119Kernel.status());
        }

        float[] input = deterministicVector(matrix.cols());
        float[] outputA = new float[matrix.rows()];
        float[] outputB = new float[matrix.rows()];
        int originalThreads = KAICpuParallelExecutor.threads();
        KAIQ6_KCodec.DecodeMode originalMode = KAIQ6_KCodec.activeDecodeMode();
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();
        int blocksPerRow = matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS;

        double bestAMs = Double.POSITIVE_INFINITY;
        double bestBMs = Double.POSITIVE_INFINITY;
        double bestABytesPerBlock = Double.POSITIVE_INFINITY;
        double bestBBytesPerBlock = Double.POSITIVE_INFINITY;
        double maxAbsBvsA = 0.0;
        int measuredPairs = 0;

        System.out.println("============================================================");
        System.out.println(" KAI Q6 ALLOCATION A/B TEST V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-AB] matrix=%s type=%s rows=%d cols=%d blocksPerRow=%d passes=%d interPassSleep.ms=%d%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), blocksPerRow,
                PASSES, INTER_PASS_SETTLE_MS);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-AB] A=CURRENT_CAST_REINTERPRET_EXPLICIT_BROADCAST B=B2F_CONVERT_SCALAR_SCALE original.mode=%s original.threads=%d candidates=%s allocDiagnostics=%s%n",
                KAIQ6_KCodec.modeName(originalMode), originalThreads, Arrays.toString(THREADS),
                KAICpuAllocationDiagnostics.status());
        System.out.println("[KAI-Q6-AB] historical.best=0.076 B/row @ 527.881 ms/232 Q6 calls; target.bytesPerQ6Block~0");
        System.out.println("[KAI-Q6-AB] materialization.reference bytesPerQ6Block: GOOD~0 INTERMEDIATE~384 BAD~768");

        try {
            for (int requestedThreads : THREADS) {
                int threads = KAICpuParallelExecutor.setThreads(requestedThreads);

                Pass warmA = measure(matrix, input, outputA, compiler, Variant.A_CURRENT, threads);
                Pass warmB = measure(matrix, input, outputB, compiler, Variant.B_B2F_SCALAR, threads);
                double warmMaxAbs = maxAbs(outputA, outputB);
                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-AB] threads=%d warmup A ms=%.3f B/row=%.6f B/block=%.6f c2.ms=%d checksum=%.9f%n",
                        threads, warmA.ms(), warmA.bytesPerRow(), warmA.bytesPerBlock(blocksPerRow),
                        warmA.compilerDeltaMs(), warmA.checksum());
                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-AB] threads=%d warmup B ms=%.3f B/row=%.6f B/block=%.6f c2.ms=%d checksum=%.9f maxAbsVsA=%.9g%n",
                        threads, warmB.ms(), warmB.bytesPerRow(), warmB.bytesPerBlock(blocksPerRow),
                        warmB.compilerDeltaMs(), warmB.checksum(), warmMaxAbs);

                for (int passIndex = 1; passIndex <= PASSES; passIndex++) {
                    Pass a = measure(matrix, input, outputA, compiler, Variant.A_CURRENT, threads);
                    Pass b = measure(matrix, input, outputB, compiler, Variant.B_B2F_SCALAR, threads);
                    measuredPairs++;
                    double maxAbs = maxAbs(outputA, outputB);
                    maxAbsBvsA = Math.max(maxAbsBvsA, maxAbs);
                    bestAMs = Math.min(bestAMs, a.ms());
                    bestBMs = Math.min(bestBMs, b.ms());
                    bestABytesPerBlock = Math.min(bestABytesPerBlock, a.bytesPerBlock(blocksPerRow));
                    bestBBytesPerBlock = Math.min(bestBBytesPerBlock, b.bytesPerBlock(blocksPerRow));
                    System.out.printf(Locale.ROOT,
                            "[KAI-Q6-AB] threads=%d pass=%02d A ms=%.3f B/row=%.6f B/block=%.6f c2.ms=%d checksum=%.9f | B ms=%.3f B/row=%.6f B/block=%.6f c2.ms=%d checksum=%.9f maxAbsVsA=%.9g%n",
                            threads, passIndex,
                            a.ms(), a.bytesPerRow(), a.bytesPerBlock(blocksPerRow), a.compilerDeltaMs(), a.checksum(),
                            b.ms(), b.bytesPerRow(), b.bytesPerBlock(blocksPerRow), b.compilerDeltaMs(), b.checksum(),
                            maxAbs);
                }
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        double allocationRatio = bestABytesPerBlock > 0.0
                ? bestBBytesPerBlock / bestABytesPerBlock : Double.NaN;
        double timeRatio = bestAMs > 0.0 ? bestBMs / bestAMs : Double.NaN;
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-AB] RESULT pairs=%d bestA.ms=%.3f bestB.ms=%.3f B/A.time=%.3fx bestA.B/block=%.6f bestB.B/block=%.6f B/A.alloc=%.6fx maxAbsVsA=%.9g restored.mode=%s restored.threads=%d%n",
                measuredPairs, bestAMs, bestBMs, timeRatio,
                bestABytesPerBlock, bestBBytesPerBlock, allocationRatio, maxAbsBvsA,
                KAIQ6_KCodec.modeName(KAIQ6_KCodec.activeDecodeMode()),
                KAICpuParallelExecutor.threads());
        System.out.println("============================================================");

        return new Result(matrix.name(), matrix.rows(), matrix.cols(), blocksPerRow,
                measuredPairs, bestAMs, bestBMs, bestABytesPerBlock, bestBBytesPerBlock,
                allocationRatio, timeRatio, maxAbsBvsA, originalThreads,
                KAIQ6_KCodec.modeName(originalMode));
    }

    private static Pass measure(KAILlamaWeightMatrix matrix, float[] input, float[] output,
                                CompilationMXBean compiler, Variant variant, int threads) {
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long compilerBefore = compilerMillis(compiler);
        long start = System.nanoTime();
        if (variant == Variant.A_CURRENT) {
            matrix.q6IsolationCurrentV62119Into(input, output);
        } else {
            matrix.q6IsolationB2FScalarV62119Into(input, output);
        }
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
        double checksum = checksum(output);

        if (INTER_PASS_SETTLE_MS > 0) {
            try {
                Thread.sleep(INTER_PASS_SETTLE_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
        }
        long compilerAfter = compilerMillis(compiler);
        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore) : -1L;
        double bytesPerRow = allocated >= 0L ? (double) allocated / matrix.rows() : Double.NaN;
        long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
        return new Pass(variant, threads, elapsed / 1_000_000.0,
                allocated, bytesPerRow, compilerDelta, checksum);
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try { return compiler.getTotalCompilationTime(); }
        catch (Throwable ignored) { return -1L; }
    }

    private static double checksum(float[] output) {
        double sum = 0.0;
        for (int i = 0; i < output.length; i++) {
            sum += output[i] * (1.0 + (i & 15) * 0.0001);
        }
        return sum;
    }

    private static double maxAbs(float[] a, float[] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            max = Math.max(max, Math.abs((double) a[i] - b[i]));
        }
        return max;
    }

    private static float[] deterministicVector(int size) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            int signed = ((i * 17 + 13) & 255) - 128;
            out[i] = signed / 128.0f;
        }
        return out;
    }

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
                if (value > 0) values.add(Math.min(value,
                        Math.max(1, Runtime.getRuntime().availableProcessors())));
            } catch (NumberFormatException ignored) { }
        }
        if (values.isEmpty()) values.add(Math.min(4,
                Math.max(1, Runtime.getRuntime().availableProcessors())));
        int[] out = new int[values.size()];
        int i = 0;
        for (Integer value : values) out[i++] = value;
        return out;
    }

    private enum Variant { A_CURRENT, B_B2F_SCALAR }

    private record Pass(Variant variant, int threads, double ms, long allocatedBytes,
                        double bytesPerRow, long compilerDeltaMs, double checksum) {
        double bytesPerBlock(int blocksPerRow) {
            return bytesPerRow / blocksPerRow;
        }
    }

    public record Result(String matrix, int rows, int cols, int blocksPerRow,
                         int measuredPairs, double bestAMs, double bestBMs,
                         double bestABytesPerBlock, double bestBBytesPerBlock,
                         double allocationRatio, double timeRatio, double maxAbsVsA,
                         int restoredThreads, String restoredMode) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q6 A/B complete: %s %dx%d, pairs=%d, A/B best %.3f/%.3f ms, A/B %.3f/%.3f B/block, alloc ratio %.3fx, maxAbs %.9g; restored=%d/%s",
                    matrix, rows, cols, measuredPairs, bestAMs, bestBMs,
                    bestABytesPerBlock, bestBBytesPerBlock, allocationRatio,
                    maxAbsVsA, restoredThreads, restoredMode);
        }
    }
}
