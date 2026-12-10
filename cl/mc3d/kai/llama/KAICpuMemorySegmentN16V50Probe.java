package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 certification for the Q4_K prompt N16 MemorySegment bulk-load path.
 *
 * Numerical comparison is against the direct MemorySegment scalar prompt path.
 * Structural counters guarantee that packed Q4 bytes and scale/min metadata are
 * consumed through ByteVector bulk loads instead of per-quant foreign-memory
 * byte reads in the N16 kernel.
 */
public final class KAICpuMemorySegmentN16V50Probe {

    public Result certify() {
        boolean productionAvailable = KAIQ4KBatchMatmulVectorKernel.available();
        boolean probeExecutable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!probeExecutable) {
            return new Result(true, false, 0.0, 0L, 0L, 0L, 0L,
                    0.0, 0.0, 0.0,
                    "N16 bulk MemorySegment probe skipped; Vector API module unresolved");
        }

        final int rows = 48;
        final int cols = 3584;
        final int batch = 9;
        ByteBuffer packed = makeQ4(rows, cols, 0x62050L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[] byColumn = vectorsByColumn(cols, batch, 0x5050L);

        float[][] scalar = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    segment, row, cols, byColumn, batch, scalar, sums, block);
        }

        KAIQ4KBatchMatmulVectorKernel.resetStats();
        float[][] n16 = new float[batch][rows];
        KAIQ4KBatchMatmulVectorKernel.dotRowsForProbe(
                segment, 0, rows, cols, byColumn, batch, n16);
        double maxAbs = maxAbs(scalar, n16);

        long panels = (long) rows * ((batch + KAIQ4KBatchMatmulVectorKernel.TOKEN_PANEL - 1)
                / KAIQ4KBatchMatmulVectorKernel.TOKEN_PANEL);
        long blocks = panels * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        long expectedQ4Loads = blocks * 4L;
        long expectedMetaLoads = blocks;
        long q4Loads = KAIQ4KBatchMatmulVectorKernel.q4SegmentVectorLoads();
        long metaLoads = KAIQ4KBatchMatmulVectorKernel.metaSegmentVectorLoads();
        long weightDecodes = KAIQ4KBatchMatmulVectorKernel.weightDecodes();
        long expectedWeightDecodes = blocks * KAIQ4_KCodec.BLOCK_ELEMENTS;

        boolean structure = q4Loads == expectedQ4Loads
                && metaLoads == expectedMetaLoads
                && weightDecodes == expectedWeightDecodes;

        // Diagnostic only. Runtime AUTO remains the authority for speed because
        // the production model/JIT/cache state is more representative than this
        // compact synthetic matrix.
        for (int warm = 0; warm < 6; warm++) {
            timeScalar(segment, rows, cols, byColumn, batch);
            timeN16(segment, rows, cols, byColumn, batch);
        }
        long[] scalarNs = new long[5];
        long[] n16Ns = new long[5];
        for (int i = 0; i < scalarNs.length; i++) {
            if ((i & 1) == 0) {
                scalarNs[i] = timeScalar(segment, rows, cols, byColumn, batch);
                n16Ns[i] = timeN16(segment, rows, cols, byColumn, batch);
            } else {
                n16Ns[i] = timeN16(segment, rows, cols, byColumn, batch);
                scalarNs[i] = timeScalar(segment, rows, cols, byColumn, batch);
            }
        }
        long scalarMedian = median(scalarNs);
        long n16Median = median(n16Ns);
        double speedup = n16Median > 0 ? (double) scalarMedian / n16Median : 0.0;

        boolean certified = maxAbs <= 0.01 && structure;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f blocks=%d q4VectorLoads=%d/%d metaVectorLoads=%d/%d "
                + "weightDecodes=%d/%d scalar/n16=%.3f/%.3fms speedup=%.3fx structure=%s",
                maxAbs, blocks,
                q4Loads, expectedQ4Loads,
                metaLoads, expectedMetaLoads,
                weightDecodes, expectedWeightDecodes,
                scalarMedian / 1_000_000.0, n16Median / 1_000_000.0,
                speedup, structure) + " productionAvailable=" + productionAvailable;
        return new Result(certified, productionAvailable, maxAbs, blocks, q4Loads, metaLoads,
                weightDecodes, scalarMedian / 1_000_000.0,
                n16Median / 1_000_000.0, speedup, detail);
    }

    private static long timeScalar(MemorySegment source, int rows, int cols,
                                   float[] byColumn, int batch) {
        float[][] out = new float[batch][rows];
        float[] sums = new float[batch];
        float[] block = new float[batch];
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    source, row, cols, byColumn, batch, out, sums, block);
        }
        long elapsed = System.nanoTime() - start;
        if (out[0][0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeN16(MemorySegment source, int rows, int cols,
                                float[] byColumn, int batch) {
        float[][] out = new float[batch][rows];
        long start = System.nanoTime();
        KAIQ4KBatchMatmulVectorKernel.dotRowsForProbe(
                source, 0, rows, cols, byColumn, batch, out);
        long elapsed = System.nanoTime() - start;
        if (out[0][0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long median(long[] values) {
        long[] c = values.clone();
        Arrays.sort(c);
        return c[c.length >>> 1];
    }

    private static float[] vectorsByColumn(int cols, int batch, long seed) {
        Random r = new Random(seed);
        float[] out = new float[cols * batch];
        for (int i = 0; i < out.length; i++) {
            out[i] = (r.nextFloat() - 0.5f) * 2.0f;
        }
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

    private static double maxAbs(float[][] a, float[][] b) {
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                max = Math.max(max, Math.abs((double) a[i][j] - b[i][j]));
            }
        }
        return max;
    }

    public record Result(
            boolean certified,
            boolean available,
            double maxAbs,
            long blocks,
            long q4VectorLoads,
            long metaVectorLoads,
            long weightDecodes,
            double scalarMillis,
            double n16Millis,
            double speedup,
            String detail) { }
}
