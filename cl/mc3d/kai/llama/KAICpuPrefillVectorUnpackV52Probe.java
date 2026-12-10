package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 numerical/structural probe for N16 + SIMD Q4 unpack/reuse. */
public final class KAICpuPrefillVectorUnpackV52Probe {

    public Result certify() {
        boolean executable = KAIQ4KVectorApiKernel.moduleResolved();
        if (!executable) {
            return new Result(true, false, 0.0, 0L, 0L, 0L, 0L, 0L,
                    0.0, 0.0, 0.0, true,
                    "V52 N16 vector-unpack probe skipped; Vector API module unresolved");
        }

        final int rows = 48;
        final int cols = 3584;
        final int batch = 9;
        ByteBuffer packed = makeQ4(rows, cols, 0x62052L);
        MemorySegment segment = MemorySegment.ofBuffer(packed).asReadOnly();
        float[] byColumn = vectorsByColumn(cols, batch, 0x5252L);

        float[][] n16 = new float[batch][rows];
        KAIQ4KBatchMatmulVectorKernel.dotRowsForProbe(
                segment, 0, rows, cols, byColumn, batch, n16);

        KAIQ4KBatchVectorUnpackReuseKernel.resetStats();
        float[][] vectorUnpack = new float[batch][rows];
        KAIQ4KBatchVectorUnpackReuseKernel.dotRowsForProbe(
                segment, 0, rows, cols, byColumn, batch, vectorUnpack);
        double maxAbs = maxAbs(n16, vectorUnpack);

        long panels = (long) rows * ((batch + KAIQ4KBatchVectorUnpackReuseKernel.TOKEN_PANEL - 1)
                / KAIQ4KBatchVectorUnpackReuseKernel.TOKEN_PANEL);
        long blocks = panels * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS);
        long expectedQ4Loads = blocks * 4L;
        long expectedMetaLoads = blocks;
        long expectedWeightVectorDecodes = blocks * 4L * 4L * 2L;
        long expectedWeightScalarReuses = blocks * KAIQ4_KCodec.BLOCK_ELEMENTS;
        long q4Loads = KAIQ4KBatchVectorUnpackReuseKernel.q4SegmentVectorLoads();
        long metaLoads = KAIQ4KBatchVectorUnpackReuseKernel.metaSegmentVectorLoads();
        long weightVectors = KAIQ4KBatchVectorUnpackReuseKernel.weightVectorDecodes();
        long weightReuses = KAIQ4KBatchVectorUnpackReuseKernel.weightScalarReuses();
        boolean structural = q4Loads == expectedQ4Loads
                && metaLoads == expectedMetaLoads
                && weightVectors == expectedWeightVectorDecodes
                && weightReuses == expectedWeightScalarReuses;

        // Compact timing is diagnostic only; real-model AUTO is authoritative.
        for (int warm = 0; warm < 6; warm++) {
            timeN16(segment, rows, cols, byColumn, batch);
            timeVectorUnpack(segment, rows, cols, byColumn, batch);
        }
        long[] n16Ns = new long[5];
        long[] vectorNs = new long[5];
        for (int i = 0; i < n16Ns.length; i++) {
            if ((i & 1) == 0) {
                n16Ns[i] = timeN16(segment, rows, cols, byColumn, batch);
                vectorNs[i] = timeVectorUnpack(segment, rows, cols, byColumn, batch);
            } else {
                vectorNs[i] = timeVectorUnpack(segment, rows, cols, byColumn, batch);
                n16Ns[i] = timeN16(segment, rows, cols, byColumn, batch);
            }
        }
        long n16Median = median(n16Ns);
        long vectorMedian = median(vectorNs);
        double speedup = vectorMedian > 0 ? (double) n16Median / vectorMedian : 0.0;

        boolean selector = "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV52ForProbe(10.0, 8.0, 6.0, 0.03))
                && "Q4_K_PREFILL_AVX2_MATMUL_N16".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV52ForProbe(10.0, 7.0, 6.9, 0.03))
                && "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(
                        KAICpuThreadAutotuner.prefillKernelCandidateV52ForProbe(10.0, 9.8, 9.7, 0.03));

        boolean certified = maxAbs <= 0.01 && structural && selector;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f blocks=%d q4Loads=%d/%d metaLoads=%d/%d "
                + "weightVectors=%d/%d weightReuses=%d/%d n16/vectorUnpack=%.3f/%.3fms "
                + "speedup=%.3fx selector=%s status=%s",
                maxAbs, blocks, q4Loads, expectedQ4Loads, metaLoads, expectedMetaLoads,
                weightVectors, expectedWeightVectorDecodes,
                weightReuses, expectedWeightScalarReuses,
                n16Median / 1_000_000.0, vectorMedian / 1_000_000.0,
                speedup, selector, KAIQ4KBatchVectorUnpackReuseKernel.status());
        return new Result(certified, KAIQ4KBatchVectorUnpackReuseKernel.available(), maxAbs,
                blocks, q4Loads, metaLoads, weightVectors, weightReuses,
                n16Median / 1_000_000.0, vectorMedian / 1_000_000.0,
                speedup, selector, detail);
    }

    private static long timeN16(MemorySegment source, int rows, int cols,
                                float[] byColumn, int batch) {
        float[][] out = new float[batch][rows];
        long start = System.nanoTime();
        KAIQ4KBatchMatmulVectorKernel.dotRowsForProbe(source, 0, rows, cols, byColumn, batch, out);
        long elapsed = System.nanoTime() - start;
        if (out[0][0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeVectorUnpack(MemorySegment source, int rows, int cols,
                                         float[] byColumn, int batch) {
        float[][] out = new float[batch][rows];
        long start = System.nanoTime();
        KAIQ4KBatchVectorUnpackReuseKernel.dotRowsForProbe(source, 0, rows, cols, byColumn, batch, out);
        long elapsed = System.nanoTime() - start;
        if (out[0][0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long median(long[] values) {
        long[] c = values.clone(); Arrays.sort(c); return c[c.length >>> 1];
    }

    private static float[] vectorsByColumn(int cols, int batch, long seed) {
        Random r = new Random(seed);
        float[] out = new float[cols * batch];
        for (int i = 0; i < out.length; i++) out[i] = (r.nextFloat() - 0.5f) * 2.0f;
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

    public record Result(boolean certified, boolean available, double maxAbs, long blocks,
                         long q4VectorLoads, long metaVectorLoads, long weightVectorDecodes,
                         long weightScalarReuses, double n16Millis, double vectorUnpackMillis,
                         double speedup, boolean selector, String detail) { }
}
