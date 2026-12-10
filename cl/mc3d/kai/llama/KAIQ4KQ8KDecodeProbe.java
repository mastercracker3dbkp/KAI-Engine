package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 certification for the Q4_K x Q8_K packed decode candidate.
 *
 * The probe verifies numerical quality against the certified FMA2/F32 path,
 * proves that one Q8_K activation is reused across all matrix rows, validates
 * persistent-profile mode round-trip, and checks the near-tie policy. Synthetic
 * timing is diagnostic only; the real GGUF A/B remains authoritative.
 */
public final class KAIQ4KQ8KDecodeProbe {

    public Result certify() {
        final int rows = 48;
        final int cols = 1024;
        ByteBuffer packed = makeQ4(rows, cols, 0x62019L);
        float[] vector = vector(cols);

        KAIQ4_KCodec.resetQ8Stats();
        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
        double squaredError = 0.0;
        double squaredReference = 0.0;
        double maxNormalizedAbs = 0.0;
        double maxAbs = 0.0;
        boolean finite = true;
        for (int row = 0; row < rows; row++) {
            float reference = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
            float candidate = KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
            finite &= Float.isFinite(reference) && Float.isFinite(candidate);
            double error = (double) candidate - reference;
            squaredError += error * error;
            squaredReference += (double) reference * reference;
            maxAbs = Math.max(maxAbs, Math.abs(error));
            maxNormalizedAbs = Math.max(maxNormalizedAbs,
                    Math.abs(error) / Math.max(1.0, Math.abs((double) reference)));
        }
        double rmsRelative = Math.sqrt(squaredError / Math.max(1.0e-30, squaredReference));
        KAIQ4_KCodec.Stats stats = KAIQ4_KCodec.stats();
        boolean quantizedOnce = stats.quantizeCalls() == 1L;

        String q8Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.Q8);
        boolean profileRoundTrip = q8Name.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(q8Name));
        String nearTieWinner = KAICpuThreadAutotuner.q4Q8TieCandidateForProbe(
                100.0, 98.0, 0.03);
        String clearQ8Winner = KAICpuThreadAutotuner.q4Q8TieCandidateForProbe(
                100.0, 94.0, 0.03);
        boolean nearTie = KAICpuThreadAutotuner.q4Q8NearTieForProbe(
                100.0, 98.0, 0.03);
        boolean policy = nearTie
                && KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2).equals(nearTieWinner)
                && q8Name.equals(clearQ8Winner);

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x419L);
        float[] benchVector = vector(benchCols);
        for (int warm = 0; warm < 8; warm++) {
            timeFma2(bench, benchRows, benchCols, benchVector);
            timeQ8(bench, benchRows, benchCols, benchVector);
        }
        long[] fma2Samples = new long[5];
        long[] q8Samples = new long[5];
        for (int sample = 0; sample < 5; sample++) {
            if ((sample & 1) == 0) {
                fma2Samples[sample] = timeFma2(bench, benchRows, benchCols, benchVector);
                q8Samples[sample] = timeQ8(bench, benchRows, benchCols, benchVector);
            } else {
                q8Samples[sample] = timeQ8(bench, benchRows, benchCols, benchVector);
                fma2Samples[sample] = timeFma2(bench, benchRows, benchCols, benchVector);
            }
        }
        long fma2Ns = median(fma2Samples);
        long q8Ns = median(q8Samples);

        // Q8_K is intentionally approximate. These bounds are loose enough to
        // cover normal activation quantization error while still detecting a
        // packing/scales/minimum-term implementation defect.
        boolean numerical = finite && rmsRelative <= 0.025 && maxNormalizedAbs <= 0.10;
        boolean certified = numerical && quantizedOnce && profileRoundTrip && policy;
        String detail = String.format(Locale.ROOT,
                "rmsRel=%.6f maxNormAbs=%.6f maxAbs=%.6f quantizeCalls=%d "
                + "profileRoundTrip=%s nearTie=%s nearTieWinner=%s clearWinner=%s "
                + "synthetic=%.3f->%.3fms speedup=%.3fx",
                rmsRelative, maxNormalizedAbs, maxAbs, stats.quantizeCalls(),
                profileRoundTrip, nearTie, nearTieWinner, clearQ8Winner,
                fma2Ns / 1_000_000.0, q8Ns / 1_000_000.0,
                q8Ns > 0 ? (double) fma2Ns / q8Ns : 0.0);
        return new Result(certified, rmsRelative, maxNormalizedAbs, maxAbs,
                quantizedOnce, profileRoundTrip, policy, nearTieWinner,
                clearQ8Winner, fma2Ns, q8Ns, detail);
    }

    private static long timeFma2(ByteBuffer packed, int rows, int cols, float[] vector) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            sink += KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
        }
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeQ8(ByteBuffer packed, int rows, int cols, float[] vector) {
        long start = System.nanoTime();
        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
        double sink = 0.0;
        for (int row = 0; row < rows; row++) {
            sink += KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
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
            out[i] = (float) (Math.sin(i * 0.0137) * 0.78
                    + Math.cos(i * 0.0043) * 0.19
                    + Math.sin(i * 0.00071) * 0.07);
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
            double rmsRelativeError,
            double maxNormalizedAbsError,
            double maxAbsError,
            boolean quantizedOnce,
            boolean profileModeRoundTrip,
            boolean nearTiePolicy,
            String nearTieWinner,
            String clearQ8Winner,
            long fma2Nanos,
            long q8Nanos,
            String detail) {
        public double fma2Millis() { return fma2Nanos / 1_000_000.0; }
        public double q8Millis() { return q8Nanos / 1_000_000.0; }
        public double syntheticSpeedup() {
            return q8Nanos > 0 ? (double) fma2Nanos / q8Nanos : 0.0;
        }
    }
}
