package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 Q6_K CPU-kernel certification.
 *
 * 1) The new packing-aware 4-way F32 kernel is checked against the exact
 *    V6.32.0 scalar indexing formula.
 * 2) The optional llama.cpp-style Q6_K x Q8_K path is checked against a
 *    literal dequantized-Q8 reference.
 * 3) Warmed synthetic timing is evidence only, never a correctness gate.
 */
public final class KAIQ6KQ8KDecodeProbe {

    public Result certify() {
        final int rows = 24;
        final int cols = 512;
        ByteBuffer weights = makeWeights(rows, cols, 0x62010L);
        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ6_KCodec.quantizeActivation(vector);

        double packedMaxAbs = 0.0;
        double packedMaxRel = 0.0;
        double q8MaxAbs = 0.0;
        double q8MaxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float legacy = legacyDotRow(weights, row, cols, vector);
            float packed = KAIQ6_KCodec.dotRow(weights, row, cols, vector);
            double packedAbs = Math.abs((double) packed - legacy);
            double packedRel = packedAbs / Math.max(1.0e-9, Math.abs((double) legacy));
            packedMaxAbs = Math.max(packedMaxAbs, packedAbs);
            packedMaxRel = Math.max(packedMaxRel, packedRel);

            float q8Actual = KAIQ6_KCodec.dotRowQ8(weights, row, cols, q8);
            float q8Reference = KAIQ6_KCodec.dotRowQ8Reference(weights, row, cols, q8);
            double q8Abs = Math.abs((double) q8Actual - q8Reference);
            double q8Rel = q8Abs / Math.max(1.0e-9, Math.abs((double) q8Reference));
            q8MaxAbs = Math.max(q8MaxAbs, q8Abs);
            q8MaxRel = Math.max(q8MaxRel, q8Rel);
        }

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeWeights(benchRows, benchCols, 0x6a8b10L);
        float[] benchVector = vector(benchCols);

        // Give C2 enough repetitions to compile both scalar kernels before
        // timing. This avoids treating interpreter/JIT transition as kernel cost.
        for (int warm = 0; warm < 20; warm++) {
            KAIQ8_KActivation warmQ8 = KAIQ6_KCodec.quantizeActivation(benchVector);
            for (int r = 0; r < benchRows; r++) {
                KAIQ6_KCodec.dotRow(bench, r, benchCols, benchVector);
                KAIQ6_KCodec.dotRowQ8(bench, r, benchCols, warmQ8);
                legacyDotRow(bench, r, benchCols, benchVector);
            }
        }

        long[] packedSamples = new long[5];
        long[] legacySamples = new long[5];
        long[] q8Samples = new long[5];
        double checksum = 0.0;
        for (int sample = 0; sample < 5; sample++) {
            long start = System.nanoTime();
            for (int r = 0; r < benchRows; r++) {
                checksum += KAIQ6_KCodec.dotRow(bench, r, benchCols, benchVector);
            }
            packedSamples[sample] = System.nanoTime() - start;

            start = System.nanoTime();
            for (int r = 0; r < benchRows; r++) {
                checksum += legacyDotRow(bench, r, benchCols, benchVector);
            }
            legacySamples[sample] = System.nanoTime() - start;

            start = System.nanoTime();
            KAIQ8_KActivation timedQ8 = KAIQ6_KCodec.quantizeActivation(benchVector);
            for (int r = 0; r < benchRows; r++) {
                checksum += KAIQ6_KCodec.dotRowQ8(bench, r, benchCols, timedQ8);
            }
            q8Samples[sample] = System.nanoTime() - start;
        }
        long packedNanos = median(packedSamples);
        long legacyNanos = median(legacySamples);
        long q8Nanos = median(q8Samples);

        boolean packedCertified = packedMaxRel <= 2.0e-5 || packedMaxAbs <= 2.0e-4;
        boolean q8Certified = q8MaxRel <= 6.0e-5 || q8MaxAbs <= 2.0e-4;
        boolean certified = packedCertified && q8Certified;
        String detail = String.format(Locale.ROOT,
                "packedAbs=%.9g packedRel=%.9g q8Abs=%.9g q8Rel=%.9g packedMs=%.3f legacyMs=%.3f q8Ms=%.3f checksum=%.6f",
                packedMaxAbs, packedMaxRel, q8MaxAbs, q8MaxRel,
                packedNanos / 1_000_000.0, legacyNanos / 1_000_000.0,
                q8Nanos / 1_000_000.0, checksum);
        return new Result(certified, packedMaxAbs, packedMaxRel,
                q8MaxAbs, q8MaxRel, packedNanos, legacyNanos, q8Nanos, detail);
    }

    private static long median(long[] values) {
        long[] copy = values.clone();
        Arrays.sort(copy);
        return copy[copy.length / 2];
    }

    private static float[] vector(int cols) {
        float[] vector = new float[cols];
        for (int i = 0; i < cols; i++) {
            vector[i] = (float) (Math.sin(i * 0.017) * 0.75
                    + Math.cos(i * 0.0031) * 0.2);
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
                out.putShort(off + 208,
                        Float.floatToFloat16(0.0025f + random.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    /** Exact V6.32.0 scalar indexing formula retained only for certification. */
    private static float legacyDotRow(ByteBuffer b, int row, int cols, float[] vector) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float sum = 0.0f;
        for (int blk = 0; blk < cols / 256; blk++) {
            int off = base + blk * 210;
            int ql = off;
            int qh = off + 128;
            int scales = off + 192;
            float d = Float.float16ToFloat(b.getShort(off + 208));
            int voff = blk * 256;
            for (int idx = 0; idx < 256; idx++) {
                int g = idx / 32;
                int i = idx % 32;
                int qlSrc = ql + (g / 4) * 64 + (g % 2) * 32 + i;
                int low = ((b.get(qlSrc) & 0xff) >>> ((g % 4) >= 2 ? 4 : 0)) & 15;
                int high = ((b.get(qh + (g / 4) * 32 + i) & 0xff) >>> ((g % 4) * 2)) & 3;
                int q = (low | (high << 4)) - 32;
                int scale = b.get(scales + idx / 16);
                sum += (d * scale * q) * vector[voff + idx];
            }
        }
        return sum;
    }

    public record Result(
            boolean certified,
            double packedMaxAbsError,
            double packedMaxRelativeError,
            double q8MaxAbsError,
            double q8MaxRelativeError,
            long packedNanos,
            long legacyNanos,
            long q8Nanos,
            String detail) {
        public double packedMillis() { return packedNanos / 1_000_000.0; }
        public double legacyMillis() { return legacyNanos / 1_000_000.0; }
        public double q8Millis() { return q8Nanos / 1_000_000.0; }
        public double packedVsLegacySpeedup() {
            return packedNanos > 0 ? (double) legacyNanos / packedNanos : 0.0;
        }
        public double q8VsPackedSpeedup() {
            return q8Nanos > 0 ? (double) packedNanos / q8Nanos : 0.0;
        }
    }
}
