package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 diagnostic-only Q6 A/B.
 *
 * <p>A is the untouched production regular Q6 F32-row kernel.  B is an
 * isolated class that keeps the same B128 MemorySegment loads and F32/FMA
 * accumulation, but reconstructs six-bit values without ByteVector shift/sub
 * intermediates.  No codec mode or production selector is changed.</p>
 */
public final class KAIQ6ShiftSubABV62136Probe {
    private static final int ROWS = Math.max(128,
            Integer.getInteger("kai.cpu.q6ShiftSubAB.rows", 512));
    private static final int PASSES = Math.max(2, Math.min(10,
            Integer.getInteger("kai.cpu.q6ShiftSubAB.passes", 6)));
    private static final int SETTLE_MS = Math.max(0, Math.min(500,
            Integer.getInteger("kai.cpu.q6ShiftSubAB.settleMs", 100)));

    private KAIQ6ShiftSubABV62136Probe() { }

    public static int rows() { return ROWS; }
    public static int passes() { return PASSES; }
    public static int settleMs() { return SETTLE_MS; }

    public static Result run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException("V6.32.0 Q6 A/B targets CPU fallback; GPU compute is active");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            throw new IllegalStateException("V6.32.0 Q6 A/B requires allocation diagnostics: "
                    + KAICpuAllocationDiagnostics.status());
        }

        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ6(weights);
        if (matrix == null) throw new IllegalStateException("No real Q6_K matrix found in loaded model");

        int rows = Math.min(ROWS, matrix.rows());
        int threads = KAICpuParallelExecutor.threads();
        float[] input = deterministicVector(matrix.cols());
        float[] controlOut = new float[rows];
        float[] variantOut = new float[rows];
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        Measure finalControl = Measure.unmeasured();
        Measure finalVariant = Measure.unmeasured();
        double maxAbs = 0.0;
        long bitMismatches = 0L;
        long totalCompilerDelta = 0L;

        System.out.println("============================================================");
        System.out.println(" KAI Q6 SHIFT/SUB A/B V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-SHIFTSUB-AB] matrix=%s rows=%d/%d cols=%d blocksPerRow=%d threads=%d passes=%d settle.ms=%d%n",
                matrix.name(), rows, matrix.rows(), matrix.cols(),
                matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS, threads, PASSES, SETTLE_MS);
        System.out.println("[KAI-Q6-SHIFTSUB-AB] A=PRODUCTION_REGULAR_UNCHANGED B=DIAGNOSTIC_LONG_LANE_RECONSTRUCTION_NO_BYTEVECTOR_SHIFT_SUB selectionChange=false");

        try {
            for (int pass = 1; pass <= PASSES; pass++) {
                long compilerBefore = compilerMillis(compiler);
                // Rotate order to reduce simple first/second measurement bias.
                if ((pass & 1) != 0) {
                    finalControl = measureControl(matrix, rows, input, controlOut);
                    finalVariant = measureVariant(matrix, rows, input, variantOut);
                } else {
                    finalVariant = measureVariant(matrix, rows, input, variantOut);
                    finalControl = measureControl(matrix, rows, input, controlOut);
                }

                double passMaxAbs = maxAbs(controlOut, variantOut);
                long passBitMismatches = bitMismatches(controlOut, variantOut);
                maxAbs = Math.max(maxAbs, passMaxAbs);
                bitMismatches = Math.max(bitMismatches, passBitMismatches);

                if (SETTLE_MS > 0) {
                    try {
                        Thread.sleep(SETTLE_MS);
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                    }
                }
                long compilerAfter = compilerMillis(compiler);
                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
                if (compilerDelta >= 0L) totalCompilerDelta += compilerDelta;

                double allocRatio = ratio(finalVariant.bytesPerRow(), finalControl.bytesPerRow());
                double timeRatio = ratio(finalVariant.ms(), finalControl.ms());
                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-SHIFTSUB-AB] pass=%02d order=%s A.ms=%.3f A.B/row=%.6f B.ms=%.3f B.B/row=%.6f B/A.alloc=%.4f B/A.time=%.4f maxAbs=%.9g bitMismatch=%d compilerDelta.ms=%d%n",
                        pass, (pass & 1) != 0 ? "A_THEN_B" : "B_THEN_A",
                        finalControl.ms(), finalControl.bytesPerRow(),
                        finalVariant.ms(), finalVariant.bytesPerRow(),
                        allocRatio, timeRatio, passMaxAbs, passBitMismatches,
                        compilerDelta);
            }
        } finally {
            KAICpuAllocationDiagnostics.resetDecode();
        }

        boolean exact = bitMismatches == 0L;
        double finalAllocRatio = ratio(finalVariant.bytesPerRow(), finalControl.bytesPerRow());
        double finalTimeRatio = ratio(finalVariant.ms(), finalControl.ms());
        String status = exact ? "EXACT_OUTPUT" : (maxAbs <= 1.0e-6 ? "NUMERIC_EQUIVALENT" : "OUTPUT_MISMATCH");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-SHIFTSUB-AB] RESULT status=%s A.B/row=%.6f B.B/row=%.6f B/A.alloc=%.4f A.ms=%.3f B.ms=%.3f B/A.time=%.4f maxAbs=%.9g bitMismatch.max=%d compilerDelta.total.ms=%d production.kernel.changed=false production.selection.changed=false%n",
                status, finalControl.bytesPerRow(), finalVariant.bytesPerRow(),
                finalAllocRatio, finalControl.ms(), finalVariant.ms(), finalTimeRatio,
                maxAbs, bitMismatches, totalCompilerDelta);
        System.out.println("============================================================");

        return new Result(status, matrix.name(), rows, matrix.cols(), threads, PASSES,
                finalControl, finalVariant, finalAllocRatio, finalTimeRatio,
                maxAbs, bitMismatches, totalCompilerDelta);
    }

    private static Measure measureControl(KAILlamaWeightMatrix matrix, int rows,
                                          float[] input, float[] output) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRegularV62120Into(input, output, rows);
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measured(rows, elapsed, before, after, output);
    }

    private static Measure measureVariant(KAILlamaWeightMatrix matrix, int rows,
                                          float[] input, float[] output) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6NoByteShiftSubV62136Into(input, output, rows);
        long elapsed = System.nanoTime() - start;
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measured(rows, elapsed, before, after, output);
    }

    private static Measure measured(int rows, long elapsed, long before, long after,
                                    float[] output) {
        long allocated = before >= 0L && after >= 0L ? Math.max(0L, after - before) : -1L;
        double bpr = allocated >= 0L ? allocated / (double) rows : Double.NaN;
        return new Measure(elapsed / 1_000_000.0, allocated, bpr, checksum(output));
    }

    private static double ratio(double numerator, double denominator) {
        return Double.isFinite(numerator) && Double.isFinite(denominator) && denominator != 0.0
                ? numerator / denominator : Double.NaN;
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try { return compiler.getTotalCompilationTime(); }
        catch (Throwable ignored) { return -1L; }
    }

    private static double maxAbs(float[] a, float[] b) {
        double max = 0.0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            max = Math.max(max, Math.abs((double) a[i] - b[i]));
        }
        return max;
    }

    private static long bitMismatches(float[] a, float[] b) {
        long mismatches = 0L;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            if (Float.floatToRawIntBits(a[i]) != Float.floatToRawIntBits(b[i])) mismatches++;
        }
        return mismatches;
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
            int signed = ((i * 29 + 7) & 255) - 128;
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

    public record Measure(double ms, long allocatedBytes, double bytesPerRow, double checksum) {
        static Measure unmeasured() { return new Measure(Double.NaN, -1L, Double.NaN, Double.NaN); }
    }

    public record Result(String status, String matrix, int rows, int cols,
                         int threads, int passes, Measure control, Measure variant,
                         double allocationRatio, double timeRatio,
                         double maxAbs, long bitMismatchMax,
                         long compilerDeltaMillis) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q6 shift/sub A/B %s: A %.6f B/row, B %.6f B/row, B/A alloc %.4f, A %.3f ms, B %.3f ms, maxAbs %.9g, bitMismatch=%d",
                    status, control.bytesPerRow(), variant.bytesPerRow(), allocationRatio,
                    control.ms(), variant.ms(), maxAbs, bitMismatchMax);
        }
    }
}
