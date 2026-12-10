package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for the packed-native Q4_K/Q8_K one-reduction kernel. */
public final class KAIQ4KVectorQ8OneReduceProbe {

    public Result certify() {
        boolean available = KAIQ4KVectorQ8NativeKernel.available()
                && KAIQ4KVectorQ8OneReduceKernel.available();
        if (!available) {
            return new Result(true, false, KAIQ4KVectorQ8OneReduceKernel.status(),
                    0.0, 0.0, 0L, 0L, 0L, 0L,
                    0.0, 0.0, 0.0,
                    "AVX2 1RED candidate skipped; existing portable/Q8 kernels remain available");
        }

        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED);
        boolean profileRoundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(mode)
                && "VECTOR_Q8_AVX2_1RED".equals(KAICpuThreadAutotuner.q4ShortModeForProbe(mode));

        final int rows = 48;
        final int cols = 3584;
        ByteBuffer packed = makeQ4(rows, cols, 0x62038L);
        float[] vector = vector(cols, 0x3800L);
        KAIQ8_KActivation q8 = new KAIQ8_KActivation();
        q8.quantize(vector);

        double maxAbsVsScalar = 0.0;
        double maxAbsVsOldQ8 = 0.0;
        for (int row = 0; row < rows; row++) {
            float scalar = KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
            float oldQ8 = KAIQ4KVectorQ8NativeKernel.dotRow(packed, row, cols, q8);
            float oneRed = KAIQ4KVectorQ8OneReduceKernel.dotRow(packed, row, cols, q8);
            maxAbsVsScalar = Math.max(maxAbsVsScalar, Math.abs((double) oneRed - scalar));
            maxAbsVsOldQ8 = Math.max(maxAbsVsOldQ8, Math.abs((double) oneRed - oldQ8));
        }

        long blocks = (long) rows * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        KAIQ4KVectorQ8NativeKernel.resetStats();
        float[] oldOut = new float[rows];
        KAIQ4KVectorQ8NativeKernel.dotRows(packed, 0, rows, cols, q8, oldOut);
        long oldReductions = KAIQ4KVectorQ8NativeKernel.horizontalReductions();

        KAIQ4KVectorQ8OneReduceKernel.resetStats();
        float[] oneRedOut = new float[rows];
        KAIQ4KVectorQ8OneReduceKernel.dotRows(packed, 0, rows, cols, q8, oneRedOut);
        long oneRedReductions = KAIQ4KVectorQ8OneReduceKernel.horizontalReductions();
        long scaledAccumulates = KAIQ4KVectorQ8OneReduceKernel.scaledVectorAccumulations();

        boolean reductionStructure = oldReductions == blocks * 8L
                && oneRedReductions == blocks
                && scaledAccumulates == blocks * 8L;

        final int benchRows = 192;
        ByteBuffer bench = makeQ4(benchRows, cols, 0x3810L);
        float[] benchVector = vector(cols, 0x3820L);
        KAIQ8_KActivation benchQ8 = new KAIQ8_KActivation();
        benchQ8.quantize(benchVector);
        for (int warm = 0; warm < 20; warm++) {
            timeOld(bench, benchRows, cols, benchQ8);
            timeOneRed(bench, benchRows, cols, benchQ8);
        }
        long[] oldSamples = new long[7];
        long[] oneSamples = new long[7];
        for (int sample = 0; sample < oldSamples.length; sample++) {
            if ((sample & 1) == 0) {
                oldSamples[sample] = timeOld(bench, benchRows, cols, benchQ8);
                oneSamples[sample] = timeOneRed(bench, benchRows, cols, benchQ8);
            } else {
                oneSamples[sample] = timeOneRed(bench, benchRows, cols, benchQ8);
                oldSamples[sample] = timeOld(bench, benchRows, cols, benchQ8);
            }
        }
        long oldNs = median(oldSamples);
        long oneNs = median(oneSamples);
        double speedup = oneNs > 0 ? (double) oldNs / oneNs : 0.0;

        boolean numerical = maxAbsVsScalar <= 0.02 && maxAbsVsOldQ8 <= 0.02;
        boolean certified = numerical && reductionStructure && profileRoundTrip;
        String detail = String.format(Locale.ROOT,
                "maxAbsVsScalar=%.9f maxAbsVsOldQ8=%.9f profileRoundTrip=%s "
                + "blocks=%d oldReductions=%d oneRedReductions=%d scaledAcc=%d "
                + "old/oneRed=%.3f/%.3fms speedup=%.3fx",
                maxAbsVsScalar, maxAbsVsOldQ8, profileRoundTrip,
                blocks, oldReductions, oneRedReductions, scaledAccumulates,
                oldNs / 1_000_000.0, oneNs / 1_000_000.0, speedup);
        return new Result(certified, true, KAIQ4KVectorQ8OneReduceKernel.status(),
                maxAbsVsScalar, maxAbsVsOldQ8,
                blocks, oldReductions, oneRedReductions, scaledAccumulates,
                oldNs / 1_000_000.0, oneNs / 1_000_000.0, speedup, detail);
    }

    private static long timeOld(ByteBuffer p, int rows, int cols, KAIQ8_KActivation q8) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KVectorQ8NativeKernel.dotRow(p, row, cols, q8);
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeOneRed(ByteBuffer p, int rows, int cols, KAIQ8_KActivation q8) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KVectorQ8OneReduceKernel.dotRow(p, row, cols, q8);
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

    public record Result(
            boolean certified,
            boolean available,
            String status,
            double maxAbsVsScalar,
            double maxAbsVsOldQ8,
            long blocks,
            long oldHorizontalReductions,
            long oneRedHorizontalReductions,
            long scaledVectorAccumulations,
            double oldQ8Millis,
            double oneRedMillis,
            double speedup,
            String detail) { }
}
