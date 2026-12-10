package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for packed-native Q6_K x Q8_K AVX2 one-reduction. */
public final class KAIQ6KVectorQ8OneReduceProbe {
    public Result certify() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) {
            return new Result(true, false, "VECTOR_MODULE_UNRESOLVED", 0.0,
                    0L, 0L, 0L, 0L, 0L, 0L, "SKIPPED:VECTOR_MODULE_UNRESOLVED");
        }
        boolean available = KAIQ6KVectorQ8OneReduceKernel.available();
        String status = KAIQ6KVectorQ8OneReduceKernel.status();
        if (!available) {
            return new Result(true, false, status, 0.0, 0L, 0L, 0L, 0L, 0L, 0L,
                    "SKIPPED:" + status);
        }

        final int rows = 48;
        final int cols = 3584;
        ByteBuffer weights = makeWeights(rows, cols, 0x62039L);
        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ6_KCodec.quantizeActivation(vector);

        double maxAbs = 0.0;
        for (int row = 0; row < rows; row++) {
            float reference = KAIQ6_KCodec.dotRowQ8(weights, row, cols, q8);
            float actual = KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
            maxAbs = Math.max(maxAbs, Math.abs((double) actual - reference));
        }

        for (int warm = 0; warm < 32; warm++) {
            for (int row = 0; row < rows; row++) {
                KAIQ6_KCodec.dotRowDecodeFma4(weights, row, cols, vector);
                KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
            }
        }

        long[] fma = new long[7];
        long[] vec = new long[7];
        double checksum = 0.0;
        for (int sample = 0; sample < fma.length; sample++) {
            long start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum += KAIQ6_KCodec.dotRowDecodeFma4(weights, row, cols, vector);
            fma[sample] = System.nanoTime() - start;
            start = System.nanoTime();
            for (int row = 0; row < rows; row++) checksum += KAIQ6KVectorQ8OneReduceKernel.dotRow(weights, row, cols, q8);
            vec[sample] = System.nanoTime() - start;
        }
        long fmaNanos = median(fma);
        long vectorNanos = median(vec);

        KAIQ6KVectorQ8OneReduceKernel.resetStats();
        float[] out = new float[rows];
        KAIQ6KVectorQ8OneReduceKernel.dotRows(weights, 0, rows, cols, q8, out);
        long blocks = (long) rows * (cols / KAIQ6_KCodec.BLOCK_ELEMENTS);
        long reductions = KAIQ6KVectorQ8OneReduceKernel.horizontalReductions();
        boolean structural = reductions == blocks
                && KAIQ6KVectorQ8OneReduceKernel.rowCalls() == rows
                && KAIQ6KVectorQ8OneReduceKernel.q6VectorLoads() == blocks * 16L
                && KAIQ6KVectorQ8OneReduceKernel.q8VectorLoads() == blocks * 8L
                && KAIQ6KVectorQ8OneReduceKernel.integerProducts() == blocks * 16L
                && KAIQ6KVectorQ8OneReduceKernel.scaledVectorAccumulations() == blocks * 32L;
        boolean certified = maxAbs <= 2.5e-4 && structural && Double.isFinite(checksum);
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9g rows=%d blocks=%d reductions=%d fma/vector=%.3f/%.3fms speedup=%.3fx structural=%s checksum=%.6f",
                maxAbs, rows, blocks, reductions, fmaNanos / 1_000_000.0,
                vectorNanos / 1_000_000.0,
                vectorNanos > 0 ? (double) fmaNanos / vectorNanos : 0.0,
                structural, checksum);
        return new Result(certified, true, status, maxAbs, fmaNanos, vectorNanos,
                blocks, reductions,
                KAIQ6KVectorQ8OneReduceKernel.q6VectorLoads(),
                KAIQ6KVectorQ8OneReduceKernel.q8VectorLoads(), detail);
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
                         double maxAbsError, long fmaNanos, long vectorNanos,
                         long blocks, long horizontalReductions,
                         long q6VectorLoads, long q8VectorLoads, String detail) {
        public double speedup() { return vectorNanos > 0 ? (double) fmaNanos / vectorNanos : 0.0; }
    }
}
