package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 bounded real-model C2 readiness warmup.
 *
 * <p>The V6.32.0 run demonstrated that the byte-for-byte historical Q4 V4
 * and Q6 F32-row kernels can return to essentially zero allocation once C2 has
 * installed the optimized form.  This probe reproduces that state without a
 * 130+ second full autotune: one representative real Q4_K matrix and one real
 * Q6_K FFN-down matrix are executed over a bounded row prefix, compiler
 * quiescence is awaited between passes, and allocation elimination is
 * explicitly verified.</p>
 *
 * <p>Production codec selection is never changed.  Both Q6 identities that
 * AUTO may choose (regular and isolated V6.32.0 recovery) are warmed and
 * verified.  The original active worker count is restored on exit.</p>
 */
public final class KAIC2ShortWarmupV62120Probe {

    private static final int ROWS = Math.max(128,
            Integer.getInteger("kai.cpu.c2ShortWarmup.rows", 512));
    private static final int THREADS = Math.max(1,
            Integer.getInteger("kai.cpu.c2ShortWarmup.threads", 4));
    private static final int MIN_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.c2ShortWarmup.minPasses", 2));
    private static final int MAX_PASSES = Math.max(MIN_PASSES,
            Integer.getInteger("kai.cpu.c2ShortWarmup.maxPasses", 6));
    private static final int REQUIRED_GOOD_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.c2ShortWarmup.requiredGoodPasses", 2));
    private static final double GOOD_BYTES_PER_ROW = Math.max(0.0,
            Double.parseDouble(System.getProperty("kai.cpu.c2ShortWarmup.goodBytesPerRow", "1.0")));
    private static final int SETTLE_POLL_MS = Math.max(1, Math.min(100,
            Integer.getInteger("kai.cpu.c2ShortWarmup.compilerSettlePollMs", 50)));
    private static final int SETTLE_MAX_MS = Math.max(SETTLE_POLL_MS, Math.min(5000,
            Integer.getInteger("kai.cpu.c2ShortWarmup.compilerSettleMaxMs", 1000)));
    private static final int SETTLE_STABLE_POLLS = Math.max(1, Math.min(10,
            Integer.getInteger("kai.cpu.c2ShortWarmup.compilerStablePolls", 3)));

    private KAIC2ShortWarmupV62120Probe() { }

    public static int rows() { return ROWS; }
    public static int threads() { return THREADS; }
    public static int minPasses() { return MIN_PASSES; }
    public static int maxPasses() { return MAX_PASSES; }
    public static int requiredGoodPasses() { return REQUIRED_GOOD_PASSES; }
    public static double goodBytesPerRow() { return GOOD_BYTES_PER_ROW; }
    public static int compilerSettlePollMs() { return SETTLE_POLL_MS; }
    public static int compilerSettleMaxMs() { return SETTLE_MAX_MS; }

    /**
     * V6.32.0 binary-compatibility bridge for incremental/stale callers that
     * were compiled against the historical Object-typed entry point.  Keep
     * this overload so a NetBeans incremental build cannot fail with
     * NoSuchMethodError before the explicit Q4/Q6 warmup starts.
     */
    public static Result run(KAILlamaModel model, Object compute) {
        Objects.requireNonNull(compute, "compute");
        if (!(compute instanceof PhoenixGpuCompute gpuCompute)) {
            throw new IllegalArgumentException(
                    "V6.32.0 C2 warmup bridge requires PhoenixGpuCompute, got "
                    + compute.getClass().getName());
        }
        return run(model, gpuCompute);
    }

    public static Result run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException("V6.32.0 C2 short warmup targets CPU fallback; GPU compute is active");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            throw new IllegalStateException("V6.32.0 requires allocation diagnostics: "
                    + KAICpuAllocationDiagnostics.status());
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix q4 = representativeQ4(weights);
        KAILlamaWeightMatrix q6 = representativeQ6(weights);
        if (q4 == null) throw new IllegalStateException("No real Q4_K matrix found in loaded model");
        if (q6 == null) throw new IllegalStateException("No real Q6_K matrix found in loaded model");

        int q4Rows = Math.min(ROWS, q4.rows());
        int q6Rows = Math.min(ROWS, q6.rows());
        float[] q4Input = deterministicVector(q4.cols(), 17, 13);
        float[] q6Input = deterministicVector(q6.cols(), 29, 7);
        float[] q4Out = new float[q4Rows];
        float[] q6RegularOut = new float[q6Rows];
        float[] q6RecoveryOut = new float[q6Rows];

        int originalThreads = KAICpuParallelExecutor.threads();
        int selectedThreads = Math.min(THREADS, KAICpuParallelExecutor.availableProcessors());
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        int passes = 0;
        int consecutiveGood = 0;
        boolean ready = false;
        Measure lastQ4 = Measure.unmeasured();
        Measure lastQ6Regular = Measure.unmeasured();
        Measure lastQ6Recovery = Measure.unmeasured();
        double maxAbsQ6 = 0.0;
        long totalStart = System.nanoTime();
        long totalCompilerDelta = 0L;
        long totalSettleMillis = 0L;

        System.out.println("============================================================");
        System.out.println(" KAI SHORT C2 READINESS WARMUP V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-C2-SHORT] q4=%s %dx%d measuredRows=%d kernel=Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED%n",
                q4.name(), q4.rows(), q4.cols(), q4Rows);
        System.out.printf(Locale.ROOT,
                "[KAI-C2-SHORT] q6=%s %dx%d measuredRows=%d kernels=REGULAR+V6213_RECOVERY%n",
                q6.name(), q6.rows(), q6.cols(), q6Rows);
        System.out.printf(Locale.ROOT,
                "[KAI-C2-SHORT] threads=%d original.threads=%d minPasses=%d maxPasses=%d requiredGoodPasses=%d goodThreshold.B/row=%.3f compilerPoll.ms=%d compilerMax.ms=%d%n",
                selectedThreads, originalThreads, MIN_PASSES, MAX_PASSES,
                REQUIRED_GOOD_PASSES, GOOD_BYTES_PER_ROW, SETTLE_POLL_MS, SETTLE_MAX_MS);

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            for (int pass = 1; pass <= MAX_PASSES; pass++) {
                passes = pass;
                long compilerBefore = compilerMillis(compiler);

                lastQ4 = measureQ4(q4, q4Rows, q4Input, q4Out);
                lastQ6Regular = measureQ6Regular(q6, q6Rows, q6Input, q6RegularOut);
                lastQ6Recovery = measureQ6Recovery(q6, q6Rows, q6Input, q6RecoveryOut);
                double q6MaxAbs = maxAbs(q6RegularOut, q6RecoveryOut);
                maxAbsQ6 = Math.max(maxAbsQ6, q6MaxAbs);

                Settle settle = awaitCompilerQuiescence(compiler);
                long compilerAfter = compilerMillis(compiler);
                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
                if (compilerDelta >= 0L) totalCompilerDelta += compilerDelta;
                totalSettleMillis += settle.waitedMillis();

                boolean passGood = isGood(lastQ4)
                        && isGood(lastQ6Regular)
                        && isGood(lastQ6Recovery)
                        && q6MaxAbs <= 1.0e-6;
                consecutiveGood = passGood ? consecutiveGood + 1 : 0;

                System.out.printf(Locale.ROOT,
                        "[KAI-C2-SHORT] pass=%02d q4.ms=%.3f q4.B/row=%.6f q6.reg.ms=%.3f q6.reg.B/row=%.6f q6.rec.ms=%.3f q6.rec.B/row=%.6f q6.maxAbs=%.9g compilerDelta.ms=%d settle.ms=%d settle.stable=%s pass.good=%s consecutive.good=%d%n",
                        pass,
                        lastQ4.ms(), lastQ4.bytesPerRow(),
                        lastQ6Regular.ms(), lastQ6Regular.bytesPerRow(),
                        lastQ6Recovery.ms(), lastQ6Recovery.bytesPerRow(),
                        q6MaxAbs, compilerDelta, settle.waitedMillis(), settle.stable(),
                        passGood, consecutiveGood);

                if (pass >= MIN_PASSES && consecutiveGood >= REQUIRED_GOOD_PASSES) {
                    ready = true;
                    break;
                }
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        long totalNanos = System.nanoTime() - totalStart;
        String status = ready ? "READY_ZERO_ALLOCATION_C2" : "NOT_READY_ALLOCATION_ABOVE_THRESHOLD";
        System.out.printf(Locale.ROOT,
                "[KAI-C2-SHORT] RESULT status=%s passes=%d total.ms=%.3f q4.B/row=%.6f q6.reg.B/row=%.6f q6.rec.B/row=%.6f maxAbsQ6=%.9g compilerDelta.total.ms=%d settle.total.ms=%d restored.threads=%d%n",
                status, passes, totalNanos / 1_000_000.0,
                lastQ4.bytesPerRow(), lastQ6Regular.bytesPerRow(), lastQ6Recovery.bytesPerRow(),
                maxAbsQ6, totalCompilerDelta, totalSettleMillis,
                KAICpuParallelExecutor.threads());
        System.out.println("============================================================");

        return new Result(ready, status, passes, totalNanos,
                q4.name(), q4Rows, lastQ4,
                q6.name(), q6Rows, lastQ6Regular, lastQ6Recovery,
                maxAbsQ6, totalCompilerDelta, totalSettleMillis,
                originalThreads, selectedThreads);
    }

    private static boolean isGood(Measure measure) {
        return Double.isFinite(measure.bytesPerRow())
                && measure.bytesPerRow() <= GOOD_BYTES_PER_ROW;
    }

    private static Measure measureQ4(KAILlamaWeightMatrix matrix, int rows,
                                     float[] input, float[] output) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q4C2WarmupV62120Into(input, output, rows);
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measure(rows, output, elapsed, before, after);
    }

    private static Measure measureQ6Regular(KAILlamaWeightMatrix matrix, int rows,
                                            float[] input, float[] output) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRegularV62120Into(input, output, rows);
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measure(rows, output, elapsed, before, after);
    }

    private static Measure measureQ6Recovery(KAILlamaWeightMatrix matrix, int rows,
                                             float[] input, float[] output) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRecoveryV62120Into(input, output, rows);
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measure(rows, output, elapsed, before, after);
    }

    private static Measure measure(int rows, float[] output, long elapsed,
                                   long allocationBefore, long allocationAfter) {
        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore) : -1L;
        double bytesPerRow = allocated >= 0L ? (double) allocated / rows : Double.NaN;
        return new Measure(elapsed / 1_000_000.0, allocated, bytesPerRow, checksum(output));
    }

    private static Settle awaitCompilerQuiescence(CompilationMXBean compiler) {
        long previous = compilerMillis(compiler);
        if (previous < 0L) return new Settle(0L, false);
        int stablePolls = 0;
        int waited = 0;
        while (waited < SETTLE_MAX_MS) {
            try {
                Thread.sleep(SETTLE_POLL_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return new Settle(waited, false);
            }
            waited += SETTLE_POLL_MS;
            long now = compilerMillis(compiler);
            if (now < 0L) return new Settle(waited, false);
            if (now == previous) {
                if (++stablePolls >= SETTLE_STABLE_POLLS) {
                    return new Settle(waited, true);
                }
            } else {
                stablePolls = 0;
            }
            previous = now;
        }
        return new Settle(waited, false);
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
        int n = Math.min(a.length, b.length);
        double max = 0.0;
        for (int i = 0; i < n; i++) {
            max = Math.max(max, Math.abs((double) a[i] - b[i]));
        }
        return max;
    }

    private static float[] deterministicVector(int size, int mul, int add) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            int signed = ((i * mul + add) & 255) - 128;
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
            for (KAILlamaWeightMatrix matrix : preferred) {
                if (matrix.type() == KAITensorType.Q4_K) return matrix;
            }
        }
        if (weights.output().type() == KAITensorType.Q4_K) return weights.output();
        return null;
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

    private record Settle(long waitedMillis, boolean stable) { }

    public record Measure(double ms, long allocatedBytes, double bytesPerRow, double checksum) {
        static Measure unmeasured() { return new Measure(Double.NaN, -1L, Double.NaN, Double.NaN); }
    }

    public record Result(boolean ready, String status, int passes, long totalNanos,
                         String q4Matrix, int q4Rows, Measure q4,
                         String q6Matrix, int q6Rows, Measure q6Regular, Measure q6Recovery,
                         double maxAbsQ6, long compilerDeltaMillis, long settleMillis,
                         int restoredThreads, int warmupThreads) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "C2 short warmup %s: passes=%d total=%.3f ms; Q4 %.6f B/row; Q6 regular/recovery %.6f/%.6f B/row; maxAbs=%.9g; warmupThreads=%d restoredThreads=%d",
                    status, passes, totalNanos / 1_000_000.0,
                    q4.bytesPerRow(), q6Regular.bytesPerRow(), q6Recovery.bytesPerRow(),
                    maxAbsQ6, warmupThreads, restoredThreads);
        }
    }
}
