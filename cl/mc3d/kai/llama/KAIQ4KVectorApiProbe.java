package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 packed-native Vector API certification with allocation-free warmed benchmark. */
public final class KAIQ4KVectorApiProbe {

    public Result certify() {
        if (!KAIQ4KVectorApiKernel.available()) {
            return new Result(true, false, KAIQ4KVectorApiKernel.moduleResolved(),
                    KAIQ4KVectorApiKernel.status(), 0, 0, 0.0, 0.0,
                    true, true, 0L, 0L,
                    "optional Vector API candidate skipped: " + KAIQ4KVectorApiKernel.status());
        }

        final int rows = 32;
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62024L);
        float[] vector = vector(cols);
        double maxAbs = 0.0;
        double maxRel = 0.0;
        boolean dispatchMatch = true;
        KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
        try {
            for (int row = 0; row < rows; row++) {
                float baseline = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
                float candidate = KAIQ4_KCodec.dotRowDecodeVectorApi(packed, row, cols, vector);
                double abs = Math.abs((double) candidate - baseline);
                maxAbs = Math.max(maxAbs, abs);
                maxRel = Math.max(maxRel, abs / Math.max(1.0e-9, Math.abs((double) baseline)));
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.VECTOR);
                float dispatched = KAIQ4_KCodec.dotRowDecode(packed, row, cols, vector);
                dispatchMatch &= Float.floatToIntBits(dispatched) == Float.floatToIntBits(candidate);
            }
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }

        // Same tolerance envelope already accepted by the FMA/ILP certification.
        boolean numerical = maxRel <= 2.0e-4 || maxAbs <= 2.0e-3;
        String vectorName = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR);
        String fmaName = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2);
        boolean profileRoundTrip = vectorName.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(vectorName));
        boolean nearTiePolicy = fmaName.equals(
                KAICpuThreadAutotuner.q4VectorWinnerForProbe(1000.0, 980.0, 0.03))
                && KAICpuThreadAutotuner.q4VectorNearTieForProbe(1000.0, 980.0, 0.03)
                && vectorName.equals(
                        KAICpuThreadAutotuner.q4VectorWinnerForProbe(1000.0, 940.0, 0.03))
                && !KAICpuThreadAutotuner.q4VectorNearTieForProbe(1000.0, 940.0, 0.03)
                && fmaName.equals(
                        KAICpuThreadAutotuner.q4VectorWinnerForProbe(940.0, 1000.0, 0.03));

        KAIQ4KVectorApiKernel.resetStats();
        KAIQ4_KCodec.dotRowDecodeVectorApi(packed, 0, cols, vector);
        boolean statsOk = KAIQ4KVectorApiKernel.rowCalls() == 1L
                && KAIQ4KVectorApiKernel.vectorChunks() > 0L
                && KAIQ4KVectorApiKernel.packedLongLoads() > 0L
                && KAIQ4KVectorApiKernel.horizontalReductions() == 2L;
        KAIQ4KVectorApiKernel.resetStats();

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x240624L);
        float[] benchVector = vector(benchCols);
        float[] benchOutput = new float[benchRows];
        // V6.32.0: enough warmup to reach the same C2 state seen by the real
        // model A/B; reuse output so allocation/GC is not charged to Vector.
        for (int warm = 0; warm < 24; warm++) {
            time(bench, benchRows, benchCols, benchVector, benchOutput, false);
            time(bench, benchRows, benchCols, benchVector, benchOutput, true);
        }
        long[] fmaSamples = new long[7];
        long[] vectorSamples = new long[7];
        for (int sample = 0; sample < 7; sample++) {
            if ((sample & 1) == 0) {
                fmaSamples[sample] = time(bench, benchRows, benchCols, benchVector, benchOutput, false);
                vectorSamples[sample] = time(bench, benchRows, benchCols, benchVector, benchOutput, true);
            } else {
                vectorSamples[sample] = time(bench, benchRows, benchCols, benchVector, benchOutput, true);
                fmaSamples[sample] = time(bench, benchRows, benchCols, benchVector, benchOutput, false);
            }
        }
        long fmaNs = median(fmaSamples);
        long vectorNs = median(vectorSamples);
        boolean certified = numerical && dispatchMatch && profileRoundTrip && nearTiePolicy && statsOk;
        if (!certified) {
            KAIQ4KVectorApiKernel.disable("CERTIFICATION_FAILED");
        }
        String detail = String.format(Locale.ROOT,
                "available=true lanes=%d bits=%d maxAbs=%.9g maxRel=%.9g dispatch=%s "
                + "profile=%s nearTie=%s stats=%s packedLongLoads=%d reductions=%d scratchFloats=0 synthetic=%.3f->%.3fms speedup=%.3fx",
                KAIQ4KVectorApiKernel.lanes(), KAIQ4KVectorApiKernel.vectorBits(),
                maxAbs, maxRel, dispatchMatch, profileRoundTrip, nearTiePolicy, statsOk,
                KAIQ4KVectorApiKernel.packedLongLoads(), KAIQ4KVectorApiKernel.horizontalReductions(),
                fmaNs / 1_000_000.0, vectorNs / 1_000_000.0,
                vectorNs > 0 ? (double) fmaNs / vectorNs : 0.0);
        return new Result(certified, true, true, KAIQ4KVectorApiKernel.status(),
                KAIQ4KVectorApiKernel.lanes(), KAIQ4KVectorApiKernel.vectorBits(),
                maxAbs, maxRel, dispatchMatch, profileRoundTrip, fmaNs, vectorNs, detail);
    }

    private static long time(ByteBuffer packed, int rows, int cols, float[] vector,
                             float[] output, boolean useVector) {
        double sink = 0.0;
        long start = System.nanoTime();
        if (useVector) {
            KAIQ4KVectorApiKernel.dotRows(packed, 0, rows, cols, vector, output);
            for (int i = 0; i < rows; i++) sink += output[i];
        } else {
            for (int row = 0; row < rows; row++) {
                sink += KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
            }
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

    public record Result(boolean certified, boolean candidateAvailable, boolean moduleResolved,
                         String status, int lanes, int vectorBits,
                         double maxAbsError, double maxRelativeError,
                         boolean dispatchMatch, boolean profileModeRoundTrip,
                         long fmaNanos, long vectorNanos, String detail) {
        public double fmaMillis() { return fmaNanos / 1_000_000.0; }
        public double vectorMillis() { return vectorNanos / 1_000_000.0; }
        public double speedup() { return vectorNanos > 0 ? (double) fmaNanos / vectorNanos : 0.0; }
    }
}
