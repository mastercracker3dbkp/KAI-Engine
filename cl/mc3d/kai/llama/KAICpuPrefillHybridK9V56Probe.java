package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural certification for the batch-9 hybrid kernel. */
public final class KAICpuPrefillHybridK9V56Probe {

    public Result certify() {
        boolean executable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!executable) {
            return new Result(true, false, 0.0, 0.0, 0L, 0L, 0L, 0L, 0L, 0L,
                    0L, true, "hybrid K9 probe skipped; Vector API module unresolved");
        }

        final int rows = 13;
        final int cols = 512;
        final int batch = 9;
        ByteBuffer packed = makeQ4(rows, cols, 0x62056L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[][] vectors = vectors(batch, cols, 0x560056L);
        float[] byColumn = transpose(vectors, cols);
        double crossBatchMaxAbs = certifyCrossBatch(segment, rows, cols);

        float[][] scalar = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    segment, row, cols, byColumn, batch, scalar, sums, block);
        }

        KAIQ4KBatchFeatureK9ReuseKernel.resetStats();
        float[][] hybrid = new float[batch][rows];
        KAIQ4KBatchFeatureK9ReuseKernel.dotRowsForProbe(
                segment, 0, rows, cols, vectors, batch, hybrid);
        double maxAbs = maxAbs(scalar, hybrid);

        long panels = (long) rows * ((batch + KAIQ4KBatchFeatureK9ReuseKernel.TOKEN_PANEL - 1)
                / KAIQ4KBatchFeatureK9ReuseKernel.TOKEN_PANEL);
        long blocks = panels * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        long expectedQ4Loads = blocks * 4L;
        long expectedMetaLoads = blocks;
        long expectedWeightVectorDecodes = blocks * 4L * 4L * 2L;
        long expectedVectorTokenReuses = expectedWeightVectorDecodes * batch;
        long expectedReductions = (long) rows * batch;

        long q4Loads = KAIQ4KBatchFeatureK9ReuseKernel.q4SegmentVectorLoads();
        long metaLoads = KAIQ4KBatchFeatureK9ReuseKernel.metaSegmentVectorLoads();
        long weightVectors = KAIQ4KBatchFeatureK9ReuseKernel.weightVectorDecodes();
        long vectorTokenReuses = KAIQ4KBatchFeatureK9ReuseKernel.weightVectorTokenReuses();
        long scalarReuses = KAIQ4KBatchFeatureK9ReuseKernel.weightScalarReuses();
        long reductions = KAIQ4KBatchFeatureK9ReuseKernel.horizontalReductions();

        boolean structural = panels == rows
                && q4Loads == expectedQ4Loads
                && metaLoads == expectedMetaLoads
                && weightVectors == expectedWeightVectorDecodes
                && vectorTokenReuses == expectedVectorTokenReuses
                && scalarReuses == 0L
                && reductions == expectedReductions;
        boolean selector = "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV56ForProbe(
                                10.0, 8.0, 7.0, 5.0, 0.03))
                && "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV56ForProbe(
                                10.0, 8.0, 6.0, 5.9, 0.03))
                && "Q4_K_PREFILL_AVX2_MATMUL_N16".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV56ForProbe(
                                10.0, 7.0, 6.9, 6.85, 0.03));

        boolean certified = maxAbs <= 0.01 && crossBatchMaxAbs <= 0.01 && structural && selector;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f crossBatchMaxAbs=%.9f panels=%d q4Loads=%d/%d metaLoads=%d/%d "
                + "weightVectors=%d/%d vectorTokenReuses=%d/%d scalarReuses=%d "
                + "reductions=%d/%d selector=%s status=%s",
                maxAbs, crossBatchMaxAbs, panels, q4Loads, expectedQ4Loads, metaLoads, expectedMetaLoads,
                weightVectors, expectedWeightVectorDecodes,
                vectorTokenReuses, expectedVectorTokenReuses, scalarReuses,
                reductions, expectedReductions, selector,
                KAIQ4KBatchFeatureK9ReuseKernel.status());
        return new Result(certified, KAIQ4KBatchFeatureK9ReuseKernel.available(), maxAbs, crossBatchMaxAbs,
                panels, q4Loads, metaLoads, weightVectors, vectorTokenReuses,
                scalarReuses, reductions, selector, detail);
    }

    private static double certifyCrossBatch(MemorySegment segment, int rows, int cols) {
        int[] batches = {1, 2, 7, 8, 9, 10, 16, 17};
        double max = 0.0;
        for (int batch : batches) {
            float[][] v = vectors(batch, cols, 0x560000L + batch);
            float[] byColumn = transpose(v, cols);
            float[][] scalar = new float[batch][rows];
            float[] sums = new float[batch];
            float[] block = new float[batch];
            for (int row = 0; row < rows; row++) {
                KAIQ4_KCodec.dotRowBatchTransposed(
                        segment, row, cols, byColumn, batch, scalar, sums, block);
            }
            float[][] hybrid = new float[batch][rows];
            KAIQ4KBatchFeatureK9ReuseKernel.dotRowsForProbe(
                    segment, 0, rows, cols, v, batch, hybrid);
            max = Math.max(max, maxAbs(scalar, hybrid));
        }
        return max;
    }

    private static float[][] vectors(int batch, int cols, long seed) {
        Random r = new Random(seed);
        float[][] out = new float[batch][cols];
        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < cols; c++) out[b][c] = (r.nextFloat() - 0.5f) * 2.0f;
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

    public record Result(boolean certified, boolean available, double maxAbs, double crossBatchMaxAbs,
            long panels, long q4VectorLoads, long metaVectorLoads,
            long weightVectorDecodes, long vectorTokenReuses, long scalarReuses,
            long reductions, boolean selector, String detail) { }
}
