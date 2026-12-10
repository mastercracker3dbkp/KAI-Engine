package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for packed-native Q4_KxQ8_K and blocked Q4_K MATMUL. */
public final class KAIHaswellPackedNativeProbe {

    public Result certify() {
        boolean available = KAIQ4KVectorQ8NativeKernel.available()
                && KAIQ4KBatchMatmulVectorKernel.available();
        if (!available) {
            return new Result(true, false, KAIQ4KVectorQ8NativeKernel.status(),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0L, 0L, 0L, 0L,
                    "AVX2-specific candidates skipped; portable kernels remain available");
        }

        String vectorQ8Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8);
        boolean profileRoundTrip = vectorQ8Name.equals(
                KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(vectorQ8Name))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(vectorQ8Name);

        final int rows = 48;
        final int cols = 1024;
        ByteBuffer packed = makeQ4(rows, cols, 0x62036L);
        float[] vector = vector(cols, 0x1234L);
        KAIQ8_KActivation q8 = new KAIQ8_KActivation();
        q8.quantize(vector);
        double q8MaxAbs = 0.0;
        for (int row = 0; row < rows; row++) {
            float reference = KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
            float candidate = KAIQ4KVectorQ8NativeKernel.dotRow(packed, row, cols, q8);
            q8MaxAbs = Math.max(q8MaxAbs, Math.abs((double) candidate - reference));
        }

        final int batch = 9;
        float[][] vectors = batch(batch, cols, 0x2345L);
        float[] byColumn = transpose(vectors, cols);
        float[][] scalarOut = new float[batch][rows];
        float[][] vectorOut = new float[batch][rows];
        float[] sums = new float[batch];
        float[] blockSums = new float[batch];
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(
                    packed, row, cols, byColumn, batch, scalarOut, sums, blockSums);
        }
        KAIQ4KBatchMatmulVectorKernel.dotRows(
                packed, 0, rows, cols, byColumn, batch, vectorOut);
        double matmulMaxAbs = 0.0;
        double matmulRmsNumerator = 0.0;
        double matmulRmsDenominator = 0.0;
        for (int b = 0; b < batch; b++) {
            for (int row = 0; row < rows; row++) {
                double ref = scalarOut[b][row];
                double err = vectorOut[b][row] - ref;
                matmulMaxAbs = Math.max(matmulMaxAbs, Math.abs(err));
                matmulRmsNumerator += err * err;
                matmulRmsDenominator += ref * ref;
            }
        }
        double matmulRmsRel = Math.sqrt(matmulRmsNumerator / Math.max(1.0e-30, matmulRmsDenominator));

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x236L);
        float[] benchVector = vector(benchCols, 0x3456L);
        KAIQ8_KActivation benchQ8 = new KAIQ8_KActivation();
        benchQ8.quantize(benchVector);
        float[][] benchBatch = batch(batch, benchCols, 0x4567L);
        float[] benchByColumn = transpose(benchBatch, benchCols);
        float[][] benchScalarOut = new float[batch][benchRows];
        float[][] benchVectorOut = new float[batch][benchRows];

        for (int warm = 0; warm < 12; warm++) {
            timePackedF32(bench, benchRows, benchCols, benchVector);
            timeNativeQ8(bench, benchRows, benchCols, benchQ8);
            timeBatchScalar(bench, benchRows, benchCols, benchByColumn, batch, benchScalarOut);
            timeBatchVector(bench, benchRows, benchCols, benchByColumn, batch, benchVectorOut);
        }
        long[] packedSamples = new long[5];
        long[] q8Samples = new long[5];
        long[] batchScalarSamples = new long[5];
        long[] batchVectorSamples = new long[5];
        for (int sample = 0; sample < 5; sample++) {
            if ((sample & 1) == 0) {
                packedSamples[sample] = timePackedF32(bench, benchRows, benchCols, benchVector);
                q8Samples[sample] = timeNativeQ8(bench, benchRows, benchCols, benchQ8);
                batchScalarSamples[sample] = timeBatchScalar(bench, benchRows, benchCols, benchByColumn, batch, benchScalarOut);
                batchVectorSamples[sample] = timeBatchVector(bench, benchRows, benchCols, benchByColumn, batch, benchVectorOut);
            } else {
                q8Samples[sample] = timeNativeQ8(bench, benchRows, benchCols, benchQ8);
                packedSamples[sample] = timePackedF32(bench, benchRows, benchCols, benchVector);
                batchVectorSamples[sample] = timeBatchVector(bench, benchRows, benchCols, benchByColumn, batch, benchVectorOut);
                batchScalarSamples[sample] = timeBatchScalar(bench, benchRows, benchCols, benchByColumn, batch, benchScalarOut);
            }
        }
        long packedNs = median(packedSamples);
        long nativeQ8Ns = median(q8Samples);
        long batchScalarNs = median(batchScalarSamples);
        long batchVectorNs = median(batchVectorSamples);

        boolean numerical = q8MaxAbs <= 0.0015
                && matmulRmsRel <= 0.00005
                && matmulMaxAbs <= 0.01;
        boolean certified = numerical && profileRoundTrip;
        String detail = String.format(Locale.ROOT,
                "q8MaxAbs=%.9f matmulMaxAbs=%.9f matmulRmsRel=%.9g profileRoundTrip=%s "
                + "decodePacked/nativeQ8=%.3f/%.3fms batchScalar/vector=%.3f/%.3fms "
                + "decodeSpeedup=%.3fx matmulSpeedup=%.3fx",
                q8MaxAbs, matmulMaxAbs, matmulRmsRel, profileRoundTrip,
                packedNs / 1_000_000.0, nativeQ8Ns / 1_000_000.0,
                batchScalarNs / 1_000_000.0, batchVectorNs / 1_000_000.0,
                nativeQ8Ns > 0 ? (double) packedNs / nativeQ8Ns : 0.0,
                batchVectorNs > 0 ? (double) batchScalarNs / batchVectorNs : 0.0);
        return new Result(certified, true, KAIQ4KVectorQ8NativeKernel.status(),
                q8MaxAbs, matmulMaxAbs, matmulRmsRel,
                packedNs / 1_000_000.0, nativeQ8Ns / 1_000_000.0,
                batchVectorNs > 0 ? (double) batchScalarNs / batchVectorNs : 0.0,
                packedNs, nativeQ8Ns, batchScalarNs, batchVectorNs, detail);
    }

    private static long timePackedF32(ByteBuffer p, int rows, int cols, float[] v) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KVectorDirectKernel.dotRow(p, row, cols, v);
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeNativeQ8(ByteBuffer p, int rows, int cols, KAIQ8_KActivation q8) {
        double sink = 0.0;
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) sink += KAIQ4KVectorQ8NativeKernel.dotRow(p, row, cols, q8);
        long elapsed = System.nanoTime() - start;
        if (sink == Double.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeBatchScalar(ByteBuffer p, int rows, int cols, float[] x,
                                        int batch, float[][] out) {
        float[] sums = new float[batch];
        float[] blockSums = new float[batch];
        long start = System.nanoTime();
        for (int row = 0; row < rows; row++) {
            KAIQ4_KCodec.dotRowBatchTransposed(p, row, cols, x, batch, out, sums, blockSums);
        }
        return System.nanoTime() - start;
    }

    private static long timeBatchVector(ByteBuffer p, int rows, int cols, float[] x,
                                        int batch, float[][] out) {
        long start = System.nanoTime();
        KAIQ4KBatchMatmulVectorKernel.dotRows(p, 0, rows, cols, x, batch, out);
        return System.nanoTime() - start;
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

    private static float[][] batch(int batch, int cols, long seed) {
        float[][] out = new float[batch][];
        for (int b = 0; b < batch; b++) out[b] = vector(cols, seed + b * 7919L);
        return out;
    }

    private static float[] transpose(float[][] vectors, int cols) {
        int batch = vectors.length;
        float[] out = new float[Math.multiplyExact(batch, cols)];
        for (int col = 0; col < cols; col++) {
            int base = col * batch;
            for (int b = 0; b < batch; b++) out[base + b] = vectors[b][col];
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
            boolean available,
            String status,
            double q8MaxAbsError,
            double matmulMaxAbsError,
            double matmulRmsRelativeError,
            double packedVectorMillis,
            double nativeQ8Millis,
            double matmulSpeedup,
            long packedVectorNanos,
            long nativeQ8Nanos,
            long batchScalarNanos,
            long batchVectorNanos,
            String detail) {
        public double decodeSpeedup() {
            return nativeQ8Nanos > 0 ? (double) packedVectorNanos / nativeQ8Nanos : 0.0;
        }
        public double batchScalarMillis() { return batchScalarNanos / 1_000_000.0; }
        public double batchVectorMillis() { return batchVectorNanos / 1_000_000.0; }
    }
}
