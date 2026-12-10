package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural certification for Q6_K feature-K9 prefill. */
public final class KAICpuPrefillQ6HybridK9V57Probe {

    public Result certify() {
        boolean executable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!executable) {
            return new Result(true, false, 0.0, 0.0, 0L, 0L, 0L, 0L, 0L,
                    0L, 0L, 0L, true,
                    "Q6 hybrid K9 probe skipped; Vector API module unresolved");
        }

        final int rows = 13;
        final int cols = 512;
        final int batch = 9;
        ByteBuffer packed = makeQ6(rows, cols, 0x62057L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[][] vectors = vectors(batch, cols, 0x570057L);
        float[] byColumn = transpose(vectors, cols);
        double crossBatchMaxAbs = certifyCrossBatch(segment, rows, cols);

        float[][] scalar = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ6_KCodec.dotRowBatchTransposed(
                    segment, row, cols, byColumn, batch, scalar, sums, block);
        }

        KAIQ6KBatchFeatureK9ReuseKernel.resetStats();
        float[][] hybrid = new float[batch][rows];
        KAIQ6KBatchFeatureK9ReuseKernel.dotRowsForProbe(
                segment, 0, rows, cols, vectors, batch, hybrid);
        double maxAbs = maxAbs(scalar, hybrid);

        long panels = (long) rows * ((batch + KAIQ6KBatchFeatureK9ReuseKernel.TOKEN_PANEL - 1)
                / KAIQ6KBatchFeatureK9ReuseKernel.TOKEN_PANEL);
        long blocks = panels * (cols / KAIQ6_KCodec.BLOCK_ELEMENTS);
        long expectedQlLoads = blocks * 4L;
        long expectedQhLoads = blocks * 2L;
        long expectedScaleLoads = blocks;
        long expectedWeightVectors = blocks * 8L * 4L;
        long expectedTokenReuses = expectedWeightVectors * batch;
        long expectedReductions = (long) rows * batch;

        long qlLoads = KAIQ6KBatchFeatureK9ReuseKernel.qlSegmentVectorLoads();
        long qhLoads = KAIQ6KBatchFeatureK9ReuseKernel.qhSegmentVectorLoads();
        long scaleLoads = KAIQ6KBatchFeatureK9ReuseKernel.scaleSegmentVectorLoads();
        long weightVectors = KAIQ6KBatchFeatureK9ReuseKernel.weightVectorDecodes();
        long tokenReuses = KAIQ6KBatchFeatureK9ReuseKernel.weightVectorTokenReuses();
        long scalarReuses = KAIQ6KBatchFeatureK9ReuseKernel.weightScalarReuses();
        long reductions = KAIQ6KBatchFeatureK9ReuseKernel.horizontalReductions();

        boolean structural = panels == rows
                && qlLoads == expectedQlLoads
                && qhLoads == expectedQhLoads
                && scaleLoads == expectedScaleLoads
                && weightVectors == expectedWeightVectors
                && tokenReuses == expectedTokenReuses
                && scalarReuses == 0L
                && reductions == expectedReductions;
        boolean selector = "Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE".equals(
                    KAICpuThreadAutotuner.prefillQ6KernelCandidateV57ForProbe(10.0, 6.0, 0.03))
                && "Q6_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(
                    KAICpuThreadAutotuner.prefillQ6KernelCandidateV57ForProbe(10.0, 9.8, 0.03))
                && "Q6_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(
                    KAICpuThreadAutotuner.prefillQ6KernelCandidateV57ForProbe(8.0, 9.0, 0.03));

        boolean certified = maxAbs <= 0.02 && crossBatchMaxAbs <= 0.02 && structural && selector;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f crossBatchMaxAbs=%.9f panels=%d ql=%d/%d qh=%d/%d scales=%d/%d "
                + "weightVectors=%d/%d tokenReuses=%d/%d scalarReuses=%d reductions=%d/%d selector=%s status=%s",
                maxAbs, crossBatchMaxAbs, panels,
                qlLoads, expectedQlLoads, qhLoads, expectedQhLoads, scaleLoads, expectedScaleLoads,
                weightVectors, expectedWeightVectors, tokenReuses, expectedTokenReuses,
                scalarReuses, reductions, expectedReductions, selector,
                KAIQ6KBatchFeatureK9ReuseKernel.status());
        return new Result(certified, KAIQ6KBatchFeatureK9ReuseKernel.available(), maxAbs,
                crossBatchMaxAbs, panels, qlLoads, qhLoads, scaleLoads, weightVectors,
                tokenReuses, scalarReuses, reductions, selector, detail);
    }

    private static double certifyCrossBatch(MemorySegment segment, int rows, int cols) {
        int[] batches = {1, 2, 7, 8, 9, 10, 16, 17};
        double max = 0.0;
        for (int batch : batches) {
            float[][] v = vectors(batch, cols, 0x570000L + batch);
            float[] byColumn = transpose(v, cols);
            float[][] scalar = new float[batch][rows];
            float[] sums = new float[batch];
            float[] block = new float[batch];
            for (int row = 0; row < rows; row++) {
                KAIQ6_KCodec.dotRowBatchTransposed(
                        segment, row, cols, byColumn, batch, scalar, sums, block);
            }
            float[][] hybrid = new float[batch][rows];
            KAIQ6KBatchFeatureK9ReuseKernel.dotRowsForProbe(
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

    private static ByteBuffer makeQ6(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocateDirect(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) r.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (r.nextInt(127) - 63));
                out.putShort(off + 208, Float.floatToFloat16(0.0015f + r.nextFloat() * 0.02f));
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
            long panels, long qlVectorLoads, long qhVectorLoads, long scaleVectorLoads,
            long weightVectorDecodes, long vectorTokenReuses, long scalarReuses,
            long reductions, boolean selector, String detail) { }
}
