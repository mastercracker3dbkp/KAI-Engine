package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for Java-25 MemorySegment Q6_K x Q8_K 1RED. */
public final class KAIQ6KMemorySegmentQ8OneReduceProbe {
    public Result certify() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) {
            return new Result(true, false, "VECTOR_MODULE_UNRESOLVED", 0.0, 0.0,
                    0L, 0L, 0L, 0L, 0L, "SKIPPED:VECTOR_MODULE_UNRESOLVED");
        }
        boolean available = KAIQ6KMemorySegmentQ8OneReduceKernel.available();
        String status = KAIQ6KMemorySegmentQ8OneReduceKernel.status();
        if (!available) {
            return new Result(true, false, status, 0.0, 0.0, 0L, 0L, 0L, 0L, 0L,
                    "SKIPPED:" + status);
        }

        final int rows = 48;
        final int cols = 3584;
        ByteBuffer weights = makeWeights(rows, cols, 0x62048L);
        MemorySegment segment = MemorySegment.ofBuffer(weights);
        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ6_KCodec.quantizeActivation(vector);

        double maxAbsVsScalar = 0.0;
        double maxAbsVsByteBuffer = 0.0;
        for (int row = 0; row < rows; row++) {
            float reference = KAIQ6_KCodec.dotRowQ8(weights, row, cols, q8);
            float old1Red = KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
            float actual = KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            maxAbsVsScalar = Math.max(maxAbsVsScalar, Math.abs((double) actual - reference));
            maxAbsVsByteBuffer = Math.max(maxAbsVsByteBuffer, Math.abs((double) actual - old1Red));
        }

        for (int warm = 0; warm < 32; warm++) {
            for (int row = 0; row < rows; row++) {
                KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
                KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            }
        }

        long[] oldNs = new long[7];
        long[] msNs = new long[7];
        double checksum = 0.0;
        for (int sample = 0; sample < oldNs.length; sample++) {
            long start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum += KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
            oldNs[sample] = System.nanoTime() - start;
            start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum += KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            msNs[sample] = System.nanoTime() - start;
        }
        long oldMedian = median(oldNs);
        long memoryMedian = median(msNs);

        KAIQ6KMemorySegmentQ8OneReduceKernel.resetStats();
        float[] out = new float[rows];
        KAIQ6KMemorySegmentQ8OneReduceKernel.dotRows(segment, 0, rows, cols, q8, out);
        long blocks = (long) rows * (cols / KAIQ6_KCodec.BLOCK_ELEMENTS);
        boolean structural = KAIQ6KMemorySegmentQ8OneReduceKernel.rowCalls() == rows
                && KAIQ6KMemorySegmentQ8OneReduceKernel.q6SegmentVectorLoads() == blocks * 16L
                && KAIQ6KMemorySegmentQ8OneReduceKernel.q8SegmentVectorLoads() == blocks * 8L
                && KAIQ6KMemorySegmentQ8OneReduceKernel.integerProducts() == blocks * 16L
                && KAIQ6KMemorySegmentQ8OneReduceKernel.scaledVectorAccumulations() == blocks * 32L
                && KAIQ6KMemorySegmentQ8OneReduceKernel.horizontalReductions() == blocks;
        boolean certified = maxAbsVsScalar <= 2.5e-4
                && maxAbsVsByteBuffer == 0.0
                && structural && Double.isFinite(checksum);
        String detail = String.format(Locale.ROOT,
                "maxAbsVsScalar=%.9g maxAbsVsByteBuffer1Red=%.9g rows=%d blocks=%d q6SegmentLoads=%d q8SegmentLoads=%d reductions=%d byteBuffer/memorySegment=%.3f/%.3fms speedup=%.3fx structural=%s checksum=%.6f",
                maxAbsVsScalar, maxAbsVsByteBuffer, rows, blocks,
                KAIQ6KMemorySegmentQ8OneReduceKernel.q6SegmentVectorLoads(),
                KAIQ6KMemorySegmentQ8OneReduceKernel.q8SegmentVectorLoads(),
                KAIQ6KMemorySegmentQ8OneReduceKernel.horizontalReductions(),
                oldMedian / 1_000_000.0, memoryMedian / 1_000_000.0,
                memoryMedian > 0 ? (double) oldMedian / memoryMedian : 0.0,
                structural, checksum);
        return new Result(certified, true, status, maxAbsVsScalar, maxAbsVsByteBuffer,
                oldMedian, memoryMedian, blocks,
                KAIQ6KMemorySegmentQ8OneReduceKernel.horizontalReductions(),
                KAIQ6KMemorySegmentQ8OneReduceKernel.q6SegmentVectorLoads(), detail);
    }

    private static long median(long[] values) {
        long[] copy = values.clone();
        Arrays.sort(copy);
        return copy[copy.length / 2];
    }

    private static float[] vector(int cols) {
        float[] vector = new float[cols];
        for (int i = 0; i < cols; i++) {
            vector[i] = (float) (Math.sin(i * 0.017) * 0.75 + Math.cos(i * 0.0031) * 0.2);
        }
        return vector;
    }

    private static ByteBuffer makeWeights(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random random = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int block = 0; block < cols / 256; block++) {
                int off = base + block * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) random.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) random.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (random.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + random.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    public record Result(boolean certified, boolean available, String status,
                         double maxAbsVsScalar, double maxAbsVsByteBuffer,
                         long byteBufferNanos, long memorySegmentNanos,
                         long blocks, long horizontalReductions,
                         long q6SegmentVectorLoads, String detail) {
        public double speedup() {
            return memorySegmentNanos > 0 ? (double) byteBufferNanos / memorySegmentNanos : 0.0;
        }
    }
}
