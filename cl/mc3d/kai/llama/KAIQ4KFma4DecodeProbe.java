package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 certification for the Q4_K dual-byte / four-accumulator FMA
 * decode candidate. The probe validates numerical compatibility against the
 * scalar reference and the existing V6.32.0 FMA2 baseline, then reports a
 * synthetic timing comparison without using it as a certification gate.
 */
public final class KAIQ4KFma4DecodeProbe {

    public Result certify() {
        final int rows = 32;
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62017L);
        float[] vector = vector(cols);

        double fma2MaxAbs = 0.0;
        double fma4MaxAbs = 0.0;
        double fma4VsFma2MaxAbs = 0.0;
        double fma4MaxRel = 0.0;
        KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
        boolean dispatchMatch = true;
        try {
            for (int row = 0; row < rows; row++) {
                float reference = KAIQ4_KCodec.dotRow(packed, row, cols, vector);
                float fma2 = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
                float fma4 = KAIQ4_KCodec.dotRowDecodeFma4(packed, row, cols, vector);
                double e2 = Math.abs((double) fma2 - reference);
                double e4 = Math.abs((double) fma4 - reference);
                fma2MaxAbs = Math.max(fma2MaxAbs, e2);
                fma4MaxAbs = Math.max(fma4MaxAbs, e4);
                fma4VsFma2MaxAbs = Math.max(
                        fma4VsFma2MaxAbs, Math.abs((double) fma4 - fma2));
                fma4MaxRel = Math.max(fma4MaxRel,
                        e4 / Math.max(1.0e-9, Math.abs((double) reference)));

                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.FMA4);
                float dispatched = KAIQ4_KCodec.dotRowDecode(packed, row, cols, vector);
                dispatchMatch &= Float.floatToIntBits(dispatched) == Float.floatToIntBits(fma4);
            }
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x417L);
        float[] benchVector = vector(benchCols);
        double checksum = 0.0;
        for (int warm = 0; warm < 12; warm++) {
            for (int row = 0; row < benchRows; row++) {
                checksum += KAIQ4_KCodec.dotRowDecodeFma2(bench, row, benchCols, benchVector);
                checksum += KAIQ4_KCodec.dotRowDecodeFma4(bench, row, benchCols, benchVector);
            }
        }

        long[] fma2Samples = new long[5];
        long[] fma4Samples = new long[5];
        for (int sample = 0; sample < 5; sample++) {
            if ((sample & 1) == 0) {
                fma2Samples[sample] = timeFma2(bench, benchRows, benchCols, benchVector);
                fma4Samples[sample] = timeFma4(bench, benchRows, benchCols, benchVector);
            } else {
                fma4Samples[sample] = timeFma4(bench, benchRows, benchCols, benchVector);
                fma2Samples[sample] = timeFma2(bench, benchRows, benchCols, benchVector);
            }
        }
        long fma2Ns = median(fma2Samples);
        long fma4Ns = median(fma4Samples);

        String fma4Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA4);
        boolean profileModeRoundTrip = fma4Name.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(fma4Name));
        boolean numerical = fma4MaxRel <= 2.5e-4 || fma4MaxAbs <= 3.0e-3;
        boolean certified = numerical && dispatchMatch && profileModeRoundTrip;
        String detail = String.format(Locale.ROOT,
                "fma2Abs=%.9g fma4Abs=%.9g fma4Rel=%.9g fma4VsFma2=%.9g "
                + "dispatch=%s profileRoundTrip=%s synthetic=%.3f->%.3fms speedup=%.3fx checksum=%.6f",
                fma2MaxAbs, fma4MaxAbs, fma4MaxRel, fma4VsFma2MaxAbs,
                dispatchMatch, profileModeRoundTrip,
                fma2Ns / 1_000_000.0, fma4Ns / 1_000_000.0,
                fma4Ns > 0 ? (double) fma2Ns / fma4Ns : 0.0, checksum);
        return new Result(certified, fma2MaxAbs, fma4MaxAbs, fma4MaxRel,
                fma4VsFma2MaxAbs, dispatchMatch, profileModeRoundTrip,
                fma2Ns, fma4Ns, detail);
    }

    private static long timeFma2(
            ByteBuffer packed, int rows, int cols, float[] vector) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            sink += KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
        }
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeFma4(
            ByteBuffer packed, int rows, int cols, float[] vector) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            sink += KAIQ4_KCodec.dotRowDecodeFma4(packed, row, cols, vector);
        }
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long median(long[] values) {
        long[] copy = values.clone();
        Arrays.sort(copy);
        return copy[copy.length >>> 1];
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.017) * 0.75
                    + Math.cos(i * 0.0031) * 0.2);
        }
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
            double fma2MaxAbsError,
            double fma4MaxAbsError,
            double fma4MaxRelativeError,
            double fma4VsFma2MaxAbsError,
            boolean dispatchMatch,
            boolean profileModeRoundTrip,
            long fma2Nanos,
            long fma4Nanos,
            String detail) {
        public double fma2Millis() { return fma2Nanos / 1_000_000.0; }
        public double fma4Millis() { return fma4Nanos / 1_000_000.0; }
        public double syntheticSpeedup() {
            return fma4Nanos > 0 ? (double) fma2Nanos / fma4Nanos : 0.0;
        }
    }
}
