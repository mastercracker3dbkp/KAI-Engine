package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 warmup-only invocation-density booster for the exact production
 * Q6 regular and Q4 V4 kernels.
 *
 * <p>This is deliberately not an autotuner and does not select or promote any
 * kernel.  V6.32.0 showed that ten full-matrix passes can leave the regular
 * Q6 body at 768 B/block and Q4 V4 at 624 B/block while compiler activity has
 * already gone quiet.  A full-matrix pass invokes dotRows only once per active
 * worker, so a large amount of loop work does not necessarily provide many
 * ordinary method invocations.  This probe therefore adds bounded, repeated
 * prefix calls to the <em>same</em> production classes, increasing invocation
 * density without bringing back the old thread ladder, B2F stimulus, recovery
 * kernel, profile warmup, full topology or autotune.</p>
 *
 * <p>The normal full-matrix warmup is executed first to establish a measured
 * baseline.  If allocation is still bad, invocation-density rounds are applied
 * only to the bad kernel(s).  Each round is followed by a full representative
 * allocation measurement.  Finally the normal Q6-then-Q4 full warmup is run
 * again so the last state reported to the prompt is measured in exactly the
 * same way as previous versions.</p>
 */
public final class KAIQ4Q6InvocationWarmupV62132Probe {

    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.kquantWarmup.invocationBoost.enabled", "true"));
    private static final int MICRO_ROWS = Math.max(32,
            Integer.getInteger("kai.cpu.kquantWarmup.invocationBoost.microRows", 256));
    private static final int MAX_ROUNDS = Math.max(1,
            Integer.getInteger("kai.cpu.kquantWarmup.invocationBoost.rounds", 3));
    private static final int BASE_BURSTS = Math.max(1,
            Integer.getInteger("kai.cpu.kquantWarmup.invocationBoost.baseBursts", 128));
    private static final int BURST_GROWTH = Math.max(1,
            Integer.getInteger("kai.cpu.kquantWarmup.invocationBoost.growth", 4));
    private static final int SETTLE_MS = Math.max(0, Math.min(2000,
            Integer.getInteger("kai.cpu.kquantWarmup.invocationBoost.settleMs", 100)));

    private KAIQ4Q6InvocationWarmupV62132Probe() { }

    public static boolean enabled() { return ENABLED; }
    public static int microRows() { return MICRO_ROWS; }
    public static int rounds() { return MAX_ROUNDS; }
    public static int baseBursts() { return BASE_BURSTS; }
    public static int growth() { return BURST_GROWTH; }
    public static int settleMs() { return SETTLE_MS; }

    public static KAIQ4Q6WarmupV62129Probe.CombinedResult run(
            KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");

        System.out.println("============================================================");
        System.out.println(" KAI Q4 + Q6 WARMUP-ONLY INVOCATION BOOST V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-BOOST] enabled=%s microRows=%d rounds=%d baseBursts=%d growth=%d settle.ms=%d autotune=false profileLookup=false alternateKernel=false gpuPathChange=false%n",
                ENABLED, MICRO_ROWS, MAX_ROUNDS, BASE_BURSTS, BURST_GROWTH, SETTLE_MS);

        KAIQ4Q6WarmupV62129Probe.CombinedResult baseline =
                KAIQ4Q6WarmupV62129Probe.run(model, compute);
        logCombined("BASELINE", baseline);
        if (!ENABLED || baseline.stable()) {
            System.out.printf(Locale.ROOT,
                    "[KAI-KQUANT-BOOST] stop=%s%n",
                    baseline.stable() ? "BASELINE_ALREADY_GOOD" : "DISABLED");
            return baseline;
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix q6 = representativeQ6(weights);
        KAILlamaWeightMatrix q4 = representativeQ4(weights);
        if (q6 == null || q4 == null) {
            throw new IllegalStateException("V6.32.0 invocation boost requires real Q6_K and Q4_K matrices");
        }
        if (!KAIQ6KMemorySegmentF32RowKernel.available()) {
            throw new IllegalStateException("V6.32.0 production Q6 regular unavailable: "
                    + KAIQ6KMemorySegmentF32RowKernel.status());
        }
        if (!KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available()) {
            throw new IllegalStateException("V6.32.0 production Q4 V4 unavailable: "
                    + KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.status());
        }

        boolean q6Good = baseline.q6().stable();
        boolean q4Good = allocationGood(baseline.q4().finalBytesPerRow(),
                KAIQ4WarmupV62122Probe.goodBytesPerRow());
        int originalThreads = KAICpuParallelExecutor.threads();
        int selectedThreads = effectiveThreads(originalThreads);
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        float[] q6Input = deterministicVector(q6.cols());
        float[] q6Output = new float[q6.rows()];
        float[] q4Input = deterministicVector(q4.cols());
        float[] q4Output = new float[q4.rows()];
        int q6MicroRows = Math.min(MICRO_ROWS, q6.rows());
        int q4MicroRows = Math.min(MICRO_ROWS, q4.rows());

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            int bursts = BASE_BURSTS;
            for (int round = 1; round <= MAX_ROUNDS && (!q6Good || !q4Good); round++) {
                long compilerBefore = compilerMillis(compiler);
                long start = System.nanoTime();
                if (!q6Good) {
                    boostQ6(q6, q6Input, q6Output, q6MicroRows, bursts);
                }
                if (!q4Good) {
                    boostQ4(q4, q4Input, q4Output, q4MicroRows, bursts);
                }
                long elapsed = System.nanoTime() - start;
                settle();
                long compilerAfter = compilerMillis(compiler);
                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;

                Measure q6Measure = q6Good
                        ? Measure.skipped()
                        : measureQ6(q6, q6Input, q6Output);
                Measure q4Measure = q4Good
                        ? Measure.skipped()
                        : measureQ4(q4, q4Input, q4Output);

                if (!q6Good) q6Good = allocationGood(q6Measure.bytesPerRow(),
                        KAIQ4Q6WarmupV62129Probe.q6GoodBytesPerRow());
                if (!q4Good) q4Good = allocationGood(q4Measure.bytesPerRow(),
                        KAIQ4WarmupV62122Probe.goodBytesPerRow());

                long approximateDotRowsInvocations = (long) bursts * selectedThreads;
                System.out.printf(Locale.ROOT,
                        "[KAI-KQUANT-BOOST] round=%d bursts=%d approx.dotRows.invocations.perKernel=%d threads=%d boost.ms=%.3f compilerDelta.ms=%d q6.microRows=%d q6.verify.B/row=%s q6.verify.B/block=%s q6.good=%s q4.microRows=%d q4.verify.B/row=%s q4.verify.B/block=%s q4.good=%s%n",
                        round, bursts, approximateDotRowsInvocations, selectedThreads,
                        elapsed / 1_000_000.0, compilerDelta,
                        q6MicroRows, fmt(q6Measure.bytesPerRow()), fmt(q6Measure.bytesPerBlock()), q6Good,
                        q4MicroRows, fmt(q4Measure.bytesPerRow()), fmt(q4Measure.bytesPerBlock()), q4Good);

                if (bursts <= Integer.MAX_VALUE / BURST_GROWTH) {
                    bursts *= BURST_GROWTH;
                }
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        // Re-run the standard full representative warmup last.  This leaves
        // Q4 as the final hot production body and gives the prompt the same
        // result structure/diagnostics used since V6.32.0.
        KAIQ4Q6WarmupV62129Probe.CombinedResult verified =
                KAIQ4Q6WarmupV62129Probe.run(model, compute);
        logCombined("FINAL_VERIFY", verified);
        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-BOOST] RESULT baseline.status=%s final.status=%s baseline.q6.B/block=%.6f final.q6.B/block=%.6f baseline.q4.B/block=%.6f final.q4.B/block=%.6f%n",
                baseline.status(), verified.status(),
                baseline.q6().finalBytesPerBlock(), verified.q6().finalBytesPerBlock(),
                baseline.q4().finalBytesPerBlock(), verified.q4().finalBytesPerBlock());
        System.out.println("============================================================");
        return verified;
    }

    private static void boostQ6(KAILlamaWeightMatrix matrix, float[] input,
                                float[] output, int rows, int bursts) {
        for (int i = 0; i < bursts; i++) {
            matrix.q6C2WarmupRegularV62120Into(input, output, rows);
        }
    }

    private static void boostQ4(KAILlamaWeightMatrix matrix, float[] input,
                                float[] output, int rows, int bursts) {
        for (int i = 0; i < bursts; i++) {
            matrix.q4C2WarmupV62120Into(input, output, rows);
        }
    }

    private static Measure measureQ6(KAILlamaWeightMatrix matrix,
                                     float[] input, float[] output) {
        int blocks = matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS;
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRegularV62120Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measure(elapsed, before, after, matrix.rows(), blocks);
    }

    private static Measure measureQ4(KAILlamaWeightMatrix matrix,
                                     float[] input, float[] output) {
        int blocks = matrix.cols() / KAIQ4_KCodec.BLOCK_ELEMENTS;
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q4C2WarmupV62120Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measure(elapsed, before, after, matrix.rows(), blocks);
    }

    private static Measure measure(long elapsed, long before, long after,
                                   int rows, int blocksPerRow) {
        long allocated = before >= 0L && after >= 0L ? Math.max(0L, after - before) : -1L;
        double bytesPerRow = allocated >= 0L ? (double) allocated / rows : Double.NaN;
        double bytesPerBlock = Double.isFinite(bytesPerRow) && blocksPerRow > 0
                ? bytesPerRow / blocksPerRow : Double.NaN;
        return new Measure(elapsed / 1_000_000.0, bytesPerRow, bytesPerBlock);
    }

    private static int effectiveThreads(int fallback) {
        if (KAICpuThreadAutotuner.uiThreadOverrideEnabled()) {
            return Math.max(1, Math.min(KAICpuThreadAutotuner.uiThreadOverrideThreads(),
                    KAICpuParallelExecutor.availableProcessors()));
        }
        return Math.max(1, Math.min(fallback, KAICpuParallelExecutor.availableProcessors()));
    }

    private static boolean allocationGood(double value, double threshold) {
        return Double.isFinite(value) && value <= threshold;
    }

    private static void settle() {
        if (SETTLE_MS <= 0) return;
        try {
            Thread.sleep(SETTLE_MS);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
        }
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try { return compiler.getTotalCompilationTime(); }
        catch (Throwable ignored) { return -1L; }
    }

    private static String fmt(double value) {
        return Double.isFinite(value) ? String.format(Locale.ROOT, "%.6f", value) : "N/A";
    }

    private static void logCombined(String phase,
            KAIQ4Q6WarmupV62129Probe.CombinedResult result) {
        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-BOOST] phase=%s status=%s q6.B/row=%.6f q6.B/block=%.6f q4.B/row=%.6f q4.B/block=%.6f%n",
                phase, result.status(),
                result.q6().finalBytesPerRow(), result.q6().finalBytesPerBlock(),
                result.q4().finalBytesPerRow(), result.q4().finalBytesPerBlock());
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
            KAILlamaTransformerBlockWeights layer = decoder.layer(layerIndex);
            KAILlamaWeightMatrix[] preferred = {
                    layer.ffnDown(), layer.query(), layer.attentionOutput(),
                    layer.key(), layer.value(), layer.ffnGate(), layer.ffnUp()
            };
            for (KAILlamaWeightMatrix candidate : preferred) {
                if (candidate.type() == KAITensorType.Q6_K) return candidate;
            }
        }
        if (weights.output().type() == KAITensorType.Q6_K) return weights.output();
        return null;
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

    private record Measure(double ms, double bytesPerRow, double bytesPerBlock) {
        static Measure skipped() {
            return new Measure(Double.NaN, Double.NaN, Double.NaN);
        }
    }
}
