package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * CPU codec compatible with ggml block_q5_K (QK_K=256, 176 bytes).
 *
 * Physical GGUF layout per block:
 *   fp16 d, fp16 dmin, uint8 scales[12], uint8 qh[32], uint8 qs[128].
 *
 * V6.32.0 intentionally starts with a direct scalar/FMA MemorySegment path.
 * Q5_K remains CPU-only until an independent packed/vector/GPU route is
 * benchmarked and certified; existing Q4_K/Q6_K production kernels are not
 * changed by this class.
 */
final class KAIQ5_KCodec {
    static final int BLOCK_ELEMENTS = 256;
    static final int BLOCK_BYTES = 176;

    private static final long D_OFFSET = 0L;
    private static final long DMIN_OFFSET = 2L;
    private static final long SCALES_OFFSET = 4L;
    private static final long QH_OFFSET = 16L;
    private static final long QS_OFFSET = 48L;

    private static final ValueLayout.OfByte SEG_BYTE = ValueLayout.JAVA_BYTE;
    private static final ValueLayout.OfShort SEG_LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private KAIQ5_KCodec() {}

    static long rowBytes(int cols) {
        if (cols <= 0 || cols % BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q5_K cols must be aligned to 256");
        }
        return Math.multiplyExact((long) cols / BLOCK_ELEMENTS, BLOCK_BYTES);
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (source == null) throw new IllegalArgumentException("source");
        if (vector == null || vector.length != cols) {
            throw new IllegalArgumentException("Q5_K vector length mismatch");
        }
        long rb = rowBytes(cols);
        long rowBase = Math.multiplyExact((long) row, rb);
        float sum = 0.0f;
        int blocks = cols / BLOCK_ELEMENTS;
        for (int blk = 0; blk < blocks; blk++) {
            sum += dotBlock(source, rowBase + (long) blk * BLOCK_BYTES,
                    vector, blk * BLOCK_ELEMENTS);
        }
        return sum;
    }

    static void dotRows(
            MemorySegment source,
            int fromRow,
            int toRow,
            int cols,
            float[] vector,
            float[] output) {
        if (fromRow < 0 || toRow < fromRow || output == null || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q5_K row range");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
    }

    static void dequantizeRow(
            MemorySegment source,
            int row,
            int cols,
            float[] out,
            int outOffset) {
        if (source == null) throw new IllegalArgumentException("source");
        if (row < 0 || out == null || outOffset < 0 || outOffset + cols > out.length) {
            throw new IllegalArgumentException("invalid Q5_K dequantize row/range");
        }
        long rb = rowBytes(cols);
        long rowBase = Math.multiplyExact((long) row, rb);
        int blocks = cols / BLOCK_ELEMENTS;
        for (int blk = 0; blk < blocks; blk++) {
            decodeBlock(source, rowBase + (long) blk * BLOCK_BYTES,
                    out, outOffset + blk * BLOCK_ELEMENTS);
        }
    }

    /**
     * Prompt-batch primitive used by V6.32.0. vectorsByColumn has layout
     * [cols][batch], matching the existing Q4_K/Q6_K scalar batch fallbacks.
     */
    static void dotRowBatchTransposed(
            MemorySegment source,
            int row,
            int cols,
            float[] vectorsByColumn,
            int batch,
            float[][] outputs,
            float[] sums,
            float[] blockSums) {
        if (source == null || vectorsByColumn == null || outputs == null
                || sums == null || blockSums == null || batch <= 0
                || sums.length < batch || blockSums.length < batch
                || vectorsByColumn.length < Math.multiplyExact(cols, batch)
                || outputs.length < batch) {
            throw new IllegalArgumentException("invalid Q5_K batch arguments");
        }
        java.util.Arrays.fill(sums, 0, batch, 0.0f);
        long rb = rowBytes(cols);
        long rowBase = Math.multiplyExact((long) row, rb);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, batch, 0.0f);
            long off = rowBase + (long) blk * BLOCK_BYTES;
            float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + D_OFFSET));
            float dmin = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + DMIN_OFFSET));
            long scales = off + SCALES_OFFSET;
            long qh = off + QH_OFFSET;
            long qs = off + QS_OFFSET;
            int blockVectorBase = blk * BLOCK_ELEMENTS;

            for (int sub = 0; sub < 8; sub++) {
                int sc = scale(source, scales, sub);
                int mn = min(source, scales, sub);
                float ds = d * sc;
                float dm = dmin * mn;
                int group = sub >>> 1;
                int shift = (sub & 1) << 2;
                int highMask = 1 << sub;
                int subVectorBase = blockVectorBase + sub * 32;
                long qlBase = qs + (long) group * 32L;

                for (int i = 0; i < 32; i++) {
                    int packed = source.get(SEG_BYTE, qlBase + i) & 0xff;
                    int q = (packed >>> shift) & 0x0f;
                    if (((source.get(SEG_BYTE, qh + i) & 0xff) & highMask) != 0) {
                        q += 16;
                    }
                    float weight = ds * q - dm;
                    int xBase = (subVectorBase + i) * batch;
                    for (int b = 0; b < batch; b++) {
                        blockSums[b] += weight * vectorsByColumn[xBase + b];
                    }
                }
            }
            for (int b = 0; b < batch; b++) sums[b] += blockSums[b];
        }
        for (int b = 0; b < batch; b++) outputs[b][row] = sums[b];
    }

    private static float dotBlock(
            MemorySegment source, long off, float[] vector, int vectorOffset) {
        float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + D_OFFSET));
        float dmin = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + DMIN_OFFSET));
        long scales = off + SCALES_OFFSET;
        long qh = off + QH_OFFSET;
        long qs = off + QS_OFFSET;

        float sum = 0.0f;
        for (int sub = 0; sub < 8; sub++) {
            int sc = scale(source, scales, sub);
            int mn = min(source, scales, sub);
            float ds = d * sc;
            float dm = dmin * mn;
            int group = sub >>> 1;
            int shift = (sub & 1) << 2;
            int highMask = 1 << sub;
            int xBase = vectorOffset + sub * 32;
            long qlBase = qs + (long) group * 32L;
            for (int i = 0; i < 32; i++) {
                int packed = source.get(SEG_BYTE, qlBase + i) & 0xff;
                int q = (packed >>> shift) & 0x0f;
                if (((source.get(SEG_BYTE, qh + i) & 0xff) & highMask) != 0) {
                    q += 16;
                }
                sum += (ds * q - dm) * vector[xBase + i];
            }
        }
        return sum;
    }

    private static void decodeBlock(
            MemorySegment source, long off, float[] out, int dst) {
        float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + D_OFFSET));
        float dmin = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + DMIN_OFFSET));
        long scales = off + SCALES_OFFSET;
        long qh = off + QH_OFFSET;
        long qs = off + QS_OFFSET;

        for (int sub = 0; sub < 8; sub++) {
            int sc = scale(source, scales, sub);
            int mn = min(source, scales, sub);
            float ds = d * sc;
            float dm = dmin * mn;
            int group = sub >>> 1;
            int shift = (sub & 1) << 2;
            int highMask = 1 << sub;
            long qlBase = qs + (long) group * 32L;
            for (int i = 0; i < 32; i++) {
                int packed = source.get(SEG_BYTE, qlBase + i) & 0xff;
                int q = (packed >>> shift) & 0x0f;
                if (((source.get(SEG_BYTE, qh + i) & 0xff) & highMask) != 0) {
                    q += 16;
                }
                out[dst + sub * 32 + i] = ds * q - dm;
            }
        }
    }

    // Same 6-bit scale/min packing used by block_q4_K/get_scale_min_k4.
    private static int scale(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(SEG_BYTE, s + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(SEG_BYTE, s + 8L + j) & 0xff;
        int lo = source.get(SEG_BYTE, s + j) & 0xff;
        return (md & 0x0f) | ((lo >> 2) & 0x30);
    }

    private static int min(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(SEG_BYTE, s + 4L + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(SEG_BYTE, s + 8L + j) & 0xff;
        int m = source.get(SEG_BYTE, s + 4L + j) & 0xff;
        return ((md >> 4) & 0x0f) | ((m >> 2) & 0x30);
    }
}
