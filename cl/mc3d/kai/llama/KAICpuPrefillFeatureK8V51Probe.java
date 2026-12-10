package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural certification for feature-lane Q4_K prefill. */
public final class KAICpuPrefillFeatureK8V51Probe {

    public Result certify() {
        boolean executable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!executable) {
            return new Result(true, false, 0.0, 0L, 0L, 0L, 0L, 0L, 0L,
                    true, "feature K8 probe skipped; Vector API module unresolved");
        }

        final int rows = 13;
        final int cols = 512;
        final int batch = 9;
        ByteBuffer packed = makeQ4(rows, cols, 0x62051L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[][] vectors = vectors(batch, cols, 0x510051L);
        float[] byColumn = transpose(vectors, cols);

        float[][] scalar = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    segment, row, cols, byColumn, batch, scalar, sums, block);
        }

        KAIQ4KBatchFeatureVectorKernel.resetStats();
        float[][] feature = new float[batch][rows];
        KAIQ4KBatchFeatureVectorKernel.dotRowsForProbe(
                segment, 0, rows, cols, vectors, batch, feature);
        double maxAbs = maxAbs(scalar, feature);

        long panels = (long) rows * ((batch + KAIQ4KBatchFeatureVectorKernel.TOKEN_PANEL - 1)
                / KAIQ4KBatchFeatureVectorKernel.TOKEN_PANEL);
        long blocks = panels * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        long expectedQ4Loads = blocks * 4L;
        long expectedMetaLoads = blocks;
        long expectedWeightVectorDecodes = blocks * 4L * 4L * 2L;
        long expectedReductions = (long) rows * batch;
        long q4Loads = KAIQ4KBatchFeatureVectorKernel.q4SegmentVectorLoads();
        long metaLoads = KAIQ4KBatchFeatureVectorKernel.metaSegmentVectorLoads();
        long weightVectors = KAIQ4KBatchFeatureVectorKernel.weightVectorDecodes();
        long reductions = KAIQ4KBatchFeatureVectorKernel.horizontalReductions();

        boolean structural = q4Loads == expectedQ4Loads
                && metaLoads == expectedMetaLoads
                && weightVectors == expectedWeightVectorDecodes
                && reductions == expectedReductions;
        boolean selector = "Q4_K_PREFILL_AVX2_FEATURE_K8".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV51ForProbe(10.0, 8.0, 6.0, 0.03))
                && "Q4_K_PREFILL_AVX2_MATMUL_N16".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV51ForProbe(10.0, 7.0, 6.9, 0.03))
                && "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV51ForProbe(10.0, 9.8, 9.7, 0.03));

        boolean certified = maxAbs <= 0.01 && structural && selector;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f panels=%d q4Loads=%d/%d metaLoads=%d/%d "
                + "weightVectors=%d/%d reductions=%d/%d selector=%s status=%s",
                maxAbs, panels, q4Loads, expectedQ4Loads, metaLoads, expectedMetaLoads,
                weightVectors, expectedWeightVectorDecodes, reductions, expectedReductions,
                selector, KAIQ4KBatchFeatureVectorKernel.status());
        return new Result(certified, KAIQ4KBatchFeatureVectorKernel.available(), maxAbs,
                panels, q4Loads, metaLoads, weightVectors, reductions,
                KAIQ4KBatchFeatureVectorKernel.inputVectorLoads(), selector, detail);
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

    public record Result(boolean certified, boolean available, double maxAbs,
            long panels, long q4VectorLoads, long metaVectorLoads,
            long weightVectorDecodes, long reductions, long inputVectorLoads,
            boolean selector, String detail) { }
}
