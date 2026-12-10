package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for the Q4_K FMA2 64-bit wide-load decode candidate. */
public final class KAIQ4KWide64DecodeProbe {

    public Result certify() {
        final int rows = 32;
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62022L);
        float[] vector = vector(cols);

        double maxAbs = 0.0;
        boolean bitExact = true;
        boolean dispatchMatch = true;
        KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
        try {
            for (int row = 0; row < rows; row++) {
                float baseline = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
                float wide = KAIQ4_KCodec.dotRowDecodeWide64(packed, row, cols, vector);
                maxAbs = Math.max(maxAbs, Math.abs((double) wide - baseline));
                bitExact &= Float.floatToIntBits(wide) == Float.floatToIntBits(baseline);
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.WIDE64);
                float dispatched = KAIQ4_KCodec.dotRowDecode(packed, row, cols, vector);
                dispatchMatch &= Float.floatToIntBits(dispatched) == Float.floatToIntBits(wide);
            }
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }

        String wideName = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.WIDE64);
        boolean profileRoundTrip = wideName.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(wideName));
        String baselineName = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2);
        boolean nearTiePolicy = baselineName.equals(
                KAICpuThreadAutotuner.q4Wide64WinnerForProbe(1000.0, 980.0, 0.03))
                && KAICpuThreadAutotuner.q4Wide64NearTieForProbe(1000.0, 980.0, 0.03)
                && wideName.equals(
                        KAICpuThreadAutotuner.q4Wide64WinnerForProbe(1000.0, 940.0, 0.03))
                && !KAICpuThreadAutotuner.q4Wide64NearTieForProbe(1000.0, 940.0, 0.03)
                && baselineName.equals(
                        KAICpuThreadAutotuner.q4Wide64WinnerForProbe(940.0, 1000.0, 0.03));

        KAIQ4_KCodec.resetQ8Stats();
        try {
            KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.WIDE64);
            KAIQ4_KCodec.recordWideProjection(10, 512);
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }
        KAIQ4_KCodec.Stats stats = KAIQ4_KCodec.stats();
        boolean statsOk = stats.wideProjections() == 1L
                && stats.wideRows() == 10L
                && stats.wideLoads() == 320L
                && stats.widePackedBytes() == 2560L;
        KAIQ4_KCodec.resetQ8Stats();

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x22064L);
        float[] benchVector = vector(benchCols);
        double checksum = 0.0;
        for (int warm = 0; warm < 10; warm++) {
            for (int row = 0; row < benchRows; row++) {
                checksum += KAIQ4_KCodec.dotRowDecodeFma2(bench, row, benchCols, benchVector);
                checksum += KAIQ4_KCodec.dotRowDecodeWide64(bench, row, benchCols, benchVector);
            }
        }
        long[] baseSamples = new long[5];
        long[] wideSamples = new long[5];
        for (int sample = 0; sample < 5; sample++) {
            if ((sample & 1) == 0) {
                baseSamples[sample] = time(bench, benchRows, benchCols, benchVector, false);
                wideSamples[sample] = time(bench, benchRows, benchCols, benchVector, true);
            } else {
                wideSamples[sample] = time(bench, benchRows, benchCols, benchVector, true);
                baseSamples[sample] = time(bench, benchRows, benchCols, benchVector, false);
            }
        }
        long baselineNs = median(baseSamples);
        long wideNs = median(wideSamples);
        boolean certified = bitExact && maxAbs == 0.0 && dispatchMatch && profileRoundTrip
                && nearTiePolicy && statsOk;
        String detail = String.format(Locale.ROOT,
                "bitExact=%s maxAbs=%.9g dispatch=%s profileRoundTrip=%s nearTie=%s stats=%s "
                + "synthetic=%.3f->%.3fms speedup=%.3fx checksum=%.6f",
                bitExact, maxAbs, dispatchMatch, profileRoundTrip, nearTiePolicy, statsOk,
                baselineNs / 1_000_000.0, wideNs / 1_000_000.0,
                wideNs > 0 ? (double) baselineNs / wideNs : 0.0, checksum);
        return new Result(certified, bitExact, maxAbs, dispatchMatch, profileRoundTrip,
                nearTiePolicy, statsOk, baselineNs, wideNs, detail);
    }

    private static long time(ByteBuffer packed, int rows, int cols, float[] vector, boolean wide) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            sink += wide
                    ? KAIQ4_KCodec.dotRowDecodeWide64(packed, row, cols, vector)
                    : KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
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
            out[i] = (float) (Math.sin(i * 0.017) * 0.75 + Math.cos(i * 0.0031) * 0.2);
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

    public record Result(boolean certified, boolean bitExact, double maxAbsError,
                         boolean dispatchMatch, boolean profileModeRoundTrip,
                         boolean nearTiePolicy, boolean statsOk, long baselineNanos, long wideNanos,
                         String detail) {
        public double baselineMillis() { return baselineNanos / 1_000_000.0; }
        public double wideMillis() { return wideNanos / 1_000_000.0; }
        public double syntheticSpeedup() { return wideNanos > 0 ? (double) baselineNanos / wideNanos : 0.0; }
    }
}
