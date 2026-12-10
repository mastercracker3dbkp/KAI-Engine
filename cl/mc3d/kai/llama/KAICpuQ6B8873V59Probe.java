package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural certification for the llama.cpp b8873-style Q6_K zero-point path. */
public final class KAICpuQ6B8873V59Probe {
    public Result certify() {
        final int rows = 48;
        final int cols = 3584;
        ByteBuffer weights = makeWeights(rows, cols, 0x62059L);
        MemorySegment segment = MemorySegment.ofBuffer(weights);
        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ6_KCodec.quantizeActivation(vector);

        boolean sums16 = verifySums16(q8);
        double maxAbsVsOld = 0.0;
        double maxAbsVsScalar = 0.0;
        for (int row = 0; row < rows; row++) {
            float old = KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            float actual = KAIQ6KMemorySegmentQ8B8873Kernel.dotRow(segment, row, cols, q8);
            float scalar = KAIQ6_KCodec.dotRowQ8(weights, row, cols, q8);
            maxAbsVsOld = Math.max(maxAbsVsOld, Math.abs((double) actual - old));
            maxAbsVsScalar = Math.max(maxAbsVsScalar, Math.abs((double) actual - scalar));
        }

        for (int warm = 0; warm < 16; warm++) {
            for (int row = 0; row < rows; row++) {
                KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
                KAIQ6KMemorySegmentQ8B8873Kernel.dotRow(segment, row, cols, q8);
            }
        }
        long[] oldNs = new long[5];
        long[] newNs = new long[5];
        double checksum = 0.0;
        for (int sample = 0; sample < oldNs.length; sample++) {
            long start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum +=
                    KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(segment, row, cols, q8);
            oldNs[sample] = System.nanoTime() - start;
            start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum +=
                    KAIQ6KMemorySegmentQ8B8873Kernel.dotRow(segment, row, cols, q8);
            newNs[sample] = System.nanoTime() - start;
        }
        long oldMedian = median(oldNs);
        long newMedian = median(newNs);

        String mode = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873);
        boolean roundTrip = mode.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(mode));
        boolean config = "Z_MEMORYSEGMENT_Q4_Q6_B8873_SHARED".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873));
        boolean shared = KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873);
        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("LLAMA_B8873_Q6_ZEROPOINT_SUM16");
        boolean certified = maxAbsVsOld == 0.0 && maxAbsVsScalar <= 2.5e-4
                && sums16 && roundTrip && config && shared && compatibility
                && Double.isFinite(checksum);
        String detail = String.format(Locale.ROOT,
                "maxAbsVsOld=%.9g maxAbsVsScalar=%.9g sums16=%s old/new=%.3f/%.3fms speedup=%.3fx roundTrip=%s config=%s shared=%s compat=%s checksum=%.6f",
                maxAbsVsOld, maxAbsVsScalar, sums16,
                oldMedian / 1_000_000.0, newMedian / 1_000_000.0,
                newMedian > 0 ? (double) oldMedian / newMedian : 0.0,
                roundTrip, config, shared, compatibility, checksum);
        return new Result(certified, maxAbsVsOld, maxAbsVsScalar,
                oldMedian, newMedian, sums16, roundTrip, config, shared, compatibility, detail);
    }

    private static boolean verifySums16(KAIQ8_KActivation q8) {
        byte[] q = q8.quants();
        for (int block = 0; block < q8.blocks(); block++) {
            int base = block * KAIQ6_KCodec.BLOCK_ELEMENTS;
            for (int sub = 0; sub < 16; sub++) {
                int sum = 0;
                int off = base + sub * 16;
                for (int i = 0; i < 16; i++) sum += q[off + i];
                if (sum != q8.sum16(block, sub)) return false;
            }
        }
        return true;
    }

    private static long median(long[] values) {
        long[] copy = values.clone();
        Arrays.sort(copy);
        return copy[copy.length / 2];
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.017) * 0.75 + Math.cos(i * 0.0031) * 0.2);
        }
        return out;
    }

    private static ByteBuffer makeWeights(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random random = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int block = 0; block < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; block++) {
                int off = base + block * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) random.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) random.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (random.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + random.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    public record Result(boolean certified, double maxAbsVsOld, double maxAbsVsScalar,
                         long oldNanos, long newNanos, boolean sums16,
                         boolean roundTrip, boolean config, boolean shared,
                         boolean compatibility, String detail) {
        public double speedup() { return newNanos > 0 ? (double) oldNanos / newNanos : 0.0; }
    }
}
