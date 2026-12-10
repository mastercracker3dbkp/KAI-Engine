package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for the Java-25 MemorySegment Q4_K/Q8_K 1RED kernel. */
public final class KAIQ4KMemorySegmentQ8OneReduceProbe {

    public Result certify() {
        boolean available = KAIQ4KVectorQ8OneReduceKernel.available()
                && KAIQ4KMemorySegmentQ8OneReduceKernel.available();
        if (!available) {
            return new Result(true, false, KAIQ4KMemorySegmentQ8OneReduceKernel.status(),
                    0.0, 0.0, 0L, 0L, 0L, 0L,
                    0.0, 0.0, 0.0,
                    "MemorySegment candidate skipped; certified ByteBuffer/Vector path remains available");
        }

        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED);
        boolean profileRoundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(mode)
                && "MEMORYSEGMENT_Q8_AVX2_1RED".equals(KAICpuThreadAutotuner.q4ShortModeForProbe(mode));

        final int rows = 48;
        final int cols = 3584;
        ByteBuffer packed = makeQ4(rows, cols, 0x62047L);
        MemorySegment segment = MemorySegment.ofBuffer(packed);
        float[] vector = vector(cols, 0x4700L);
        KAIQ8_KActivation q8 = new KAIQ8_KActivation();
        q8.quantize(vector);

        double maxAbsVsScalar = 0.0;
        double maxAbsVsByteBuffer1Red = 0.0;
        for (int row = 0; row < rows; row++) {
            float scalar = KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
            float oldOneRed = KAIQ4KVectorQ8OneReduceKernel.dotRow(packed, row, cols, q8);
            float memorySegment = KAIQ4KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            maxAbsVsScalar = Math.max(maxAbsVsScalar, Math.abs((double) memorySegment - scalar));
            maxAbsVsByteBuffer1Red = Math.max(maxAbsVsByteBuffer1Red,
                    Math.abs((double) memorySegment - oldOneRed));
        }

        long blocks = (long) rows * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        KAIQ4KMemorySegmentQ8OneReduceKernel.resetStats();
        float[] out = new float[rows];
        KAIQ4KMemorySegmentQ8OneReduceKernel.dotRows(segment, 0, rows, cols, q8, out);
        long q4Loads = KAIQ4KMemorySegmentQ8OneReduceKernel.q4SegmentVectorLoads();
        long q8Loads = KAIQ4KMemorySegmentQ8OneReduceKernel.q8SegmentVectorLoads();
        long reductions = KAIQ4KMemorySegmentQ8OneReduceKernel.horizontalReductions();
        boolean structure = q4Loads == blocks * 4L
                && q8Loads == blocks * 8L
                && reductions == blocks;

        final int benchRows = 192;
        ByteBuffer bench = makeQ4(benchRows, cols, 0x4710L);
        MemorySegment benchSegment = MemorySegment.ofBuffer(bench);
        float[] benchVector = vector(cols, 0x4720L);
        KAIQ8_KActivation benchQ8 = new KAIQ8_KActivation();
        benchQ8.quantize(benchVector);
        for (int warm = 0; warm < 20; warm++) {
            timeByteBuffer(bench, benchRows, cols, benchQ8);
            timeMemorySegment(benchSegment, benchRows, cols, benchQ8);
        }
        long[] byteBufferSamples = new long[7];
        long[] memorySegmentSamples = new long[7];
        for (int sample = 0; sample < byteBufferSamples.length; sample++) {
            if ((sample & 1) == 0) {
                byteBufferSamples[sample] = timeByteBuffer(bench, benchRows, cols, benchQ8);
                memorySegmentSamples[sample] = timeMemorySegment(benchSegment, benchRows, cols, benchQ8);
            } else {
                memorySegmentSamples[sample] = timeMemorySegment(benchSegment, benchRows, cols, benchQ8);
                byteBufferSamples[sample] = timeByteBuffer(bench, benchRows, cols, benchQ8);
            }
        }
        long byteBufferNs = median(byteBufferSamples);
        long memorySegmentNs = median(memorySegmentSamples);
        double speedup = memorySegmentNs > 0 ? (double) byteBufferNs / memorySegmentNs : 0.0;

        boolean numerical = maxAbsVsScalar <= 0.02 && maxAbsVsByteBuffer1Red <= 0.02;
        boolean certified = numerical && structure && profileRoundTrip;
        String detail = String.format(Locale.ROOT,
                "maxAbsVsScalar=%.9f maxAbsVsByteBuffer1Red=%.9f profileRoundTrip=%s "
                + "blocks=%d q4SegmentLoads=%d q8SegmentLoads=%d reductions=%d "
                + "byteBuffer/memorySegment=%.3f/%.3fms speedup=%.3fx",
                maxAbsVsScalar, maxAbsVsByteBuffer1Red, profileRoundTrip,
                blocks, q4Loads, q8Loads, reductions,
                byteBufferNs / 1_000_000.0, memorySegmentNs / 1_000_000.0, speedup);
        return new Result(certified, true, KAIQ4KMemorySegmentQ8OneReduceKernel.status(),
                maxAbsVsScalar, maxAbsVsByteBuffer1Red,
                blocks, q4Loads, q8Loads, reductions,
                byteBufferNs / 1_000_000.0, memorySegmentNs / 1_000_000.0, speedup, detail);
    }

    private static long timeByteBuffer(ByteBuffer p, int rows, int cols, KAIQ8_KActivation q8) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KVectorQ8OneReduceKernel.dotRow(p, row, cols, q8);
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeMemorySegment(MemorySegment p, int rows, int cols, KAIQ8_KActivation q8) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KMemorySegmentQ8OneReduceKernel.dotRow(p, row, cols, q8);
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long median(long[] values) {
        long[] c = values.clone();
        Arrays.sort(c);
        return c[c.length >>> 1];
    }

    private static float[] vector(int cols, long seed) {
        Random r = new Random(seed);
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) out[i] = (r.nextFloat() - 0.5f) * 1.4f;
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

    public record Result(
            boolean certified,
            boolean available,
            String status,
            double maxAbsVsScalar,
            double maxAbsVsByteBuffer1Red,
            long blocks,
            long q4SegmentVectorLoads,
            long q8SegmentVectorLoads,
            long horizontalReductions,
            double byteBufferMillis,
            double memorySegmentMillis,
            double speedup,
            String detail) { }
}
