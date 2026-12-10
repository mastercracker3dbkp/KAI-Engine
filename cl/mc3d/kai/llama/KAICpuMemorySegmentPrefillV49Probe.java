package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

/** V6.32.0 numerical certification for MemorySegment prompt/dequant paths. */
public final class KAICpuMemorySegmentPrefillV49Probe {

    public Result certify() {
        try {
            final int rows = 7;
            final int cols = 512;
            final int batch = 9;
            float[] byColumn = vectorsByColumn(cols, batch, 0x62049L);

            ByteBuffer q4 = makeQ4(rows, cols, 0x449L);
            MemorySegment q4s = MemorySegment.ofBuffer(q4).asReadOnly();
            float[][] q4Legacy = new float[batch][rows];
            float[][] q4Segment = new float[batch][rows];
            runQ4Scalar(q4, rows, cols, byColumn, batch, q4Legacy);
            runQ4Scalar(q4s, rows, cols, byColumn, batch, q4Segment);
            double q4ScalarAbs = maxAbs(q4Legacy, q4Segment);

            float[] q4d0 = new float[cols];
            float[] q4d1 = new float[cols];
            KAIQ4_KCodec.dequantizeRow(q4, 3, cols, q4d0, 0);
            KAIQ4_KCodec.dequantizeRow(q4s, 3, cols, q4d1, 0);
            double q4DequantAbs = maxAbs(q4d0, q4d1);

            ByteBuffer q6 = makeQ6(rows, cols, 0x669L);
            MemorySegment q6s = MemorySegment.ofBuffer(q6).asReadOnly();
            float[][] q6Legacy = new float[batch][rows];
            float[][] q6Segment = new float[batch][rows];
            runQ6Scalar(q6, rows, cols, byColumn, batch, q6Legacy);
            runQ6Scalar(q6s, rows, cols, byColumn, batch, q6Segment);
            double q6ScalarAbs = maxAbs(q6Legacy, q6Segment);

            float[] q6d0 = new float[cols];
            float[] q6d1 = new float[cols];
            KAIQ6_KCodec.dequantizeRow(q6, 3, cols, q6d0, 0);
            KAIQ6_KCodec.dequantizeRow(q6s, 3, cols, q6d1, 0);
            double q6DequantAbs = maxAbs(q6d0, q6d1);

            boolean vectorAvailable = KAIQ4KBatchMatmulVectorKernel.available();
            double q4MatmulAbs = 0.0;
            if (vectorAvailable) {
                float[][] q4Matmul = new float[batch][rows];
                KAIQ4KBatchMatmulVectorKernel.dotRows(
                        q4s, 0, rows, cols, byColumn, batch, q4Matmul);
                q4MatmulAbs = maxAbs(q4Legacy, q4Matmul);
            }

            boolean exactScalar = q4ScalarAbs == 0.0 && q6ScalarAbs == 0.0
                    && q4DequantAbs == 0.0 && q6DequantAbs == 0.0;
            // N16 changes accumulation order, so allow normal FP32 rounding.
            boolean vectorOk = !vectorAvailable || q4MatmulAbs <= 0.01;
            boolean certified = exactScalar && vectorOk;
            return new Result(certified, vectorAvailable, q4ScalarAbs, q6ScalarAbs,
                    q4DequantAbs, q6DequantAbs, q4MatmulAbs,
                    "q4Scalar=" + q4ScalarAbs
                    + " q6Scalar=" + q6ScalarAbs
                    + " q4Dequant=" + q4DequantAbs
                    + " q6Dequant=" + q6DequantAbs
                    + " q4N16=" + (vectorAvailable ? Double.toString(q4MatmulAbs) : "SKIPPED_HOST"));
        } catch (Throwable ex) {
            return new Result(false, false, Double.NaN, Double.NaN,
                    Double.NaN, Double.NaN, Double.NaN,
                    ex.getClass().getSimpleName() + ":" + ex.getMessage());
        }
    }

    private static void runQ4Scalar(ByteBuffer q4, int rows, int cols,
                                    float[] byColumn, int batch, float[][] out) {
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(q4, row, cols, byColumn, batch, out, sums, block);
        }
    }

    private static void runQ4Scalar(MemorySegment q4, int rows, int cols,
                                    float[] byColumn, int batch, float[][] out) {
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(q4, row, cols, byColumn, batch, out, sums, block);
        }
    }

    private static void runQ6Scalar(ByteBuffer q6, int rows, int cols,
                                    float[] byColumn, int batch, float[][] out) {
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ6_KCodec.dotRowBatchTransposed(q6, row, cols, byColumn, batch, out, sums, block);
        }
    }

    private static void runQ6Scalar(MemorySegment q6, int rows, int cols,
                                    float[] byColumn, int batch, float[][] out) {
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ6_KCodec.dotRowBatchTransposed(q6, row, cols, byColumn, batch, out, sums, block);
        }
    }

    private static float[] vectorsByColumn(int cols, int batch, long seed) {
        Random r = new Random(seed);
        float[] out = new float[cols * batch];
        for (int i = 0; i < out.length; i++) out[i] = (r.nextFloat() - 0.5f) * 2.0f;
        return out;
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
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

    private static ByteBuffer makeQ6(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) r.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (r.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    private static double maxAbs(float[][] a, float[][] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) max = Math.max(max, maxAbs(a[i], b[i]));
        return max;
    }

    private static double maxAbs(float[] a, float[] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) max = Math.max(max, Math.abs((double) a[i] - b[i]));
        return max;
    }

    public record Result(boolean certified, boolean vectorAvailable,
                         double q4ScalarMaxAbs, double q6ScalarMaxAbs,
                         double q4DequantMaxAbs, double q6DequantMaxAbs,
                         double q4MatmulMaxAbs, String detail) { }
}
