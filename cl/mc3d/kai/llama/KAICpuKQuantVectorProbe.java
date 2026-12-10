package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 CPU K-quant FMA/ILP certification.
 *
 * This is deliberately pure Java. It does not require jdk.incubator.vector,
 * JNI, FFM/Panama or native libraries. Math.fma is a JDK intrinsic on CPUs
 * that support hardware FMA, while independent accumulation lanes remove the
 * single reduction dependency chain and make the loops friendlier to C2.
 */
public final class KAICpuKQuantVectorProbe {

    public Result certify() {
        final int rows = 32;
        final int cols = 512;
        ByteBuffer q4 = makeQ4(rows, cols, 0x42011L);
        ByteBuffer q6 = makeQ6(rows, cols, 0x62011L);
        float[] vector = vector(cols);

        double q4MaxAbs = 0.0, q4MaxRel = 0.0;
        double q6MaxAbs = 0.0, q6MaxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float q4Ref = KAIQ4_KCodec.dotRow(q4, row, cols, vector);
            float q4Fast = KAIQ4_KCodec.dotRowDecodeFma2(q4, row, cols, vector);
            double a4 = Math.abs((double) q4Fast - q4Ref);
            q4MaxAbs = Math.max(q4MaxAbs, a4);
            q4MaxRel = Math.max(q4MaxRel, a4 / Math.max(1.0e-9, Math.abs((double) q4Ref)));

            float q6Ref = KAIQ6_KCodec.dotRow(q6, row, cols, vector);
            float q6Fast = KAIQ6_KCodec.dotRowDecodeFma4(q6, row, cols, vector);
            double a6 = Math.abs((double) q6Fast - q6Ref);
            q6MaxAbs = Math.max(q6MaxAbs, a6);
            q6MaxRel = Math.max(q6MaxRel, a6 / Math.max(1.0e-9, Math.abs((double) q6Ref)));
        }

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer b4 = makeQ4(benchRows, benchCols, 0x4411L);
        ByteBuffer b6 = makeQ6(benchRows, benchCols, 0x6611L);
        float[] bv = vector(benchCols);
        double checksum = 0.0;

        for (int warm = 0; warm < 16; warm++) {
            for (int row = 0; row < benchRows; row++) {
                checksum += KAIQ4_KCodec.dotRow(b4, row, benchCols, bv);
                checksum += KAIQ4_KCodec.dotRowDecodeFma2(b4, row, benchCols, bv);
                checksum += KAIQ6_KCodec.dotRow(b6, row, benchCols, bv);
                checksum += KAIQ6_KCodec.dotRowDecodeFma4(b6, row, benchCols, bv);
            }
        }

        long[] q4Old = new long[5], q4Fast = new long[5];
        long[] q6Old = new long[5], q6Fast = new long[5];
        for (int sample = 0; sample < 5; sample++) {
            long t = System.nanoTime();
            for (int row = 0; row < benchRows; row++) checksum += KAIQ4_KCodec.dotRow(b4, row, benchCols, bv);
            q4Old[sample] = System.nanoTime() - t;
            t = System.nanoTime();
            for (int row = 0; row < benchRows; row++) checksum += KAIQ4_KCodec.dotRowDecodeFma2(b4, row, benchCols, bv);
            q4Fast[sample] = System.nanoTime() - t;
            t = System.nanoTime();
            for (int row = 0; row < benchRows; row++) checksum += KAIQ6_KCodec.dotRow(b6, row, benchCols, bv);
            q6Old[sample] = System.nanoTime() - t;
            t = System.nanoTime();
            for (int row = 0; row < benchRows; row++) checksum += KAIQ6_KCodec.dotRowDecodeFma4(b6, row, benchCols, bv);
            q6Fast[sample] = System.nanoTime() - t;
        }

        long q4OldNs = median(q4Old), q4FastNs = median(q4Fast);
        long q6OldNs = median(q6Old), q6FastNs = median(q6Fast);
        // Different reduction order/FMA contraction is expected. Keep a tight
        // relative-or-absolute numerical gate rather than requiring bit identity.
        boolean q4Ok = q4MaxRel <= 2.0e-4 || q4MaxAbs <= 2.0e-3;
        boolean q6Ok = q6MaxRel <= 8.0e-5 || q6MaxAbs <= 5.0e-4;
        boolean certified = q4Ok && q6Ok;
        String detail = String.format(Locale.ROOT,
                "q4Abs=%.9g q4Rel=%.9g q6Abs=%.9g q6Rel=%.9g q4=%.3f->%.3fms q6=%.3f->%.3fms checksum=%.6f",
                q4MaxAbs, q4MaxRel, q6MaxAbs, q6MaxRel,
                q4OldNs / 1_000_000.0, q4FastNs / 1_000_000.0,
                q6OldNs / 1_000_000.0, q6FastNs / 1_000_000.0, checksum);
        return new Result(certified, q4MaxAbs, q4MaxRel, q6MaxAbs, q6MaxRel,
                q4OldNs, q4FastNs, q6OldNs, q6FastNs,
                KAILlamaWeightMatrix.kQuantVectorizationMode(),
                KAILlamaWeightMatrix.incubatorVectorModuleResolved(), detail);
    }

    private static long median(long[] v) {
        long[] c = v.clone();
        Arrays.sort(c);
        return c[c.length / 2];
    }

    private static float[] vector(int cols) {
        float[] v = new float[cols];
        for (int i = 0; i < cols; i++) {
            v[i] = (float) (Math.sin(i * 0.017) * 0.75 + Math.cos(i * 0.0031) * 0.2);
        }
        return v;
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / 256; blk++) {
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
            for (int blk = 0; blk < cols / 256; blk++) {
                int off = base + blk * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) r.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (r.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    public record Result(
            boolean certified,
            double q4MaxAbsError,
            double q4MaxRelativeError,
            double q6MaxAbsError,
            double q6MaxRelativeError,
            long q4LegacyNanos,
            long q4FmaNanos,
            long q6LegacyNanos,
            long q6FmaNanos,
            String mode,
            boolean incubatorVectorModuleResolved,
            String detail) {
        public double q4LegacyMillis() { return q4LegacyNanos / 1_000_000.0; }
        public double q4FmaMillis() { return q4FmaNanos / 1_000_000.0; }
        public double q6LegacyMillis() { return q6LegacyNanos / 1_000_000.0; }
        public double q6FmaMillis() { return q6FmaNanos / 1_000_000.0; }
        public double q4Speedup() { return q4FmaNanos > 0 ? (double) q4LegacyNanos / q4FmaNanos : 0.0; }
        public double q6Speedup() { return q6FmaNanos > 0 ? (double) q6LegacyNanos / q6FmaNanos : 0.0; }
    }
}
