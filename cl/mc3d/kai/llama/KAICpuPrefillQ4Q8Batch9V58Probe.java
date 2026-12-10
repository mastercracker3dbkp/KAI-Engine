package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural certification for Q4_K x Q8_K batch-9 prefill. */
public final class KAICpuPrefillQ4Q8Batch9V58Probe {

    public Result certify() {
        boolean executable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!executable) {
            return new Result(true, false, 0.0, 0.0, 0.0, 0L, 0L, 0L, 0L,
                    0L, 0L, 0L, 0L, true,
                    "Q4/Q8 batch9 probe skipped; Vector API module unresolved");
        }

        final int rows = 13;
        final int cols = 512;
        final int batch = 9;
        ByteBuffer packed = makeQ4(rows, cols, 0x62058L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[][] vectors = vectors(batch, cols, 0x580058L);

        KAIQ4KBatchQ8K9OneReduceKernel.resetStats();
        KAIQ4KBatchQ8K9OneReduceKernel.PreparedBatch prepared =
                KAIQ4KBatchQ8K9OneReduceKernel.prepareForProbe(vectors, batch, cols);
        float[][] candidate = new float[batch][rows];
        KAIQ4KBatchQ8K9OneReduceKernel.dotRowsForProbe(
                segment, 0, rows, cols, prepared, candidate);

        // Exact Q8_K reference: same quantized activations through the already
        // certified V47 one-reduction row kernel.
        float[][] q8Reference = new float[batch][rows];
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < rows; row++) {
                q8Reference[b][row] = KAIQ4KMemorySegmentQ8OneReduceKernel.dotRow(
                        segment, row, cols, prepared.activation(b));
            }
        }
        double q8MaxAbs = maxAbs(q8Reference, candidate);

        // F32/scalar Q4 reference quantifies the intentional Q8_K activation error.
        float[] byColumn = transpose(vectors, cols);
        float[][] f32Reference = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    segment, row, cols, byColumn, batch, f32Reference, sums, block);
        }
        ErrorStats err = errorStats(f32Reference, candidate);

        long blocks = (long) rows * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        long expectedPanels = rows;
        long expectedQ4Loads = blocks * 4L;
        // Current low-register topology reloads each 32-byte Q8 subvector for
        // both short conversion parts: 16 Q8 vector loads/token/block.
        long expectedQ8Loads = blocks * batch * 16L;
        long expectedProducts = blocks * batch * 16L;
        long expectedScaled = blocks * batch * 16L;
        long expectedReductions = blocks * batch;

        long prepareCalls = KAIQ4KBatchQ8K9OneReduceKernel.prepareCalls();
        long quantizations = KAIQ4KBatchQ8K9OneReduceKernel.activationQuantizations();
        long panels = KAIQ4KBatchQ8K9OneReduceKernel.tokenPanels();
        long q4Loads = KAIQ4KBatchQ8K9OneReduceKernel.q4SegmentVectorLoads();
        long q8Loads = KAIQ4KBatchQ8K9OneReduceKernel.q8SegmentVectorLoads();
        long products = KAIQ4KBatchQ8K9OneReduceKernel.integerProducts();
        long scaled = KAIQ4KBatchQ8K9OneReduceKernel.scaledVectorAccumulations();
        long reductions = KAIQ4KBatchQ8K9OneReduceKernel.horizontalReductions();

        boolean structural = prepareCalls == 1L
                && quantizations == batch
                && panels == expectedPanels
                && q4Loads == expectedQ4Loads
                && q8Loads == expectedQ8Loads
                && products == expectedProducts
                && scaled == expectedScaled
                && reductions == expectedReductions;

        boolean selector = "Q4_K_PREFILL_AVX2_Q8_K_BATCH9_PACKED_1RED".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV58ForProbe(
                                10.0, 8.0, 7.0, 5.0, 4.0, 0.03))
                && "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV58ForProbe(
                                10.0, 8.0, 7.0, 5.0, 4.9, 0.03))
                && "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV58ForProbe(
                                10.0, 8.0, 6.0, 5.9, 5.85, 0.03));

        boolean numerical = q8MaxAbs <= 0.001
                && err.rmsRelative <= 0.03
                && err.maxNormalizedAbs <= 0.60;
        boolean certified = numerical && structural && selector;
        String detail = String.format(Locale.ROOT,
                "q8MaxAbs=%.9f rmsRel=%.6f maxNormAbs=%.6f maxAbsF32=%.6f "
                + "prepare=%d quant=%d panels=%d/%d q4Loads=%d/%d q8Loads=%d/%d "
                + "products=%d/%d scaled=%d/%d reductions=%d/%d selector=%s status=%s",
                q8MaxAbs, err.rmsRelative, err.maxNormalizedAbs, err.maxAbs,
                prepareCalls, quantizations, panels, expectedPanels,
                q4Loads, expectedQ4Loads, q8Loads, expectedQ8Loads,
                products, expectedProducts, scaled, expectedScaled,
                reductions, expectedReductions, selector,
                KAIQ4KBatchQ8K9OneReduceKernel.status());
        return new Result(certified, KAIQ4KBatchQ8K9OneReduceKernel.available(),
                q8MaxAbs, err.rmsRelative, err.maxNormalizedAbs,
                prepareCalls, quantizations, panels, q4Loads, q8Loads,
                products, scaled, reductions, selector, detail);
    }

    private static ErrorStats errorStats(float[][] ref, float[][] got) {
        double se = 0.0, sr = 0.0, maxNorm = 0.0, maxAbs = 0.0;
        for (int b = 0; b < ref.length; b++) {
            for (int r = 0; r < ref[b].length; r++) {
                double rv = ref[b][r], gv = got[b][r];
                double e = gv - rv;
                se += e * e;
                sr += rv * rv;
                maxAbs = Math.max(maxAbs, Math.abs(e));
                maxNorm = Math.max(maxNorm, Math.abs(e) / Math.max(1.0, Math.abs(rv)));
            }
        }
        return new ErrorStats(Math.sqrt(se / Math.max(1.0e-30, sr)), maxNorm, maxAbs);
    }

    private static float[][] vectors(int batch, int cols, long seed) {
        Random r = new Random(seed);
        float[][] out = new float[batch][cols];
        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < cols; c++) {
                out[b][c] = (float) (0.83 * Math.sin((b + 1) * (c + 1) * 0.0031)
                        + 0.14 * Math.cos(c * 0.017) + (r.nextFloat() - 0.5) * 0.06);
            }
        }
        return out;
    }

    private static float[] transpose(float[][] vectors, int cols) {
        int batch = vectors.length;
        float[] out = new float[cols * batch];
        for (int c = 0; c < cols; c++) {
            int base = c * batch;
            for (int b = 0; b < batch; b++) out[base + b] = vectors[b][c];
        }
        return out;
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocateDirect(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ4_KCodec.BLOCK_BYTES;
                out.putShort(off, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                out.putShort(off + 2, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                for (int i = 0; i < 12; i++) out.put(off + 4 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 128; i++) out.put(off + 16 + i, (byte) r.nextInt(256));
            }
        }
        return out;
    }

    private static double maxAbs(float[][] a, float[][] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                max = Math.max(max, Math.abs((double) a[i][j] - b[i][j]));
            }
        }
        return max;
    }

    private record ErrorStats(double rmsRelative, double maxNormalizedAbs, double maxAbs) { }

    public record Result(boolean certified, boolean available, double q8ReferenceMaxAbs,
            double rmsRelativeError, double maxNormalizedAbsError,
            long prepareCalls, long activationQuantizations, long panels,
            long q4VectorLoads, long q8VectorLoads, long integerProducts,
            long scaledAccumulations, long reductions, boolean selector, String detail) { }
}
