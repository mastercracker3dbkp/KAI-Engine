package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for BLOCKEXP, DIRECTPAIR, and DIRECTPAIR_LOWREG. */
public final class KAIQ4K8x8RepackProbe {

    public Result certify() {
        if (!KAIQ4K8x8RepackedMatrix.globallyEligible()) {
            return new Result(true, false, 0.0, 0.0, 0L, 0L, 0L,
                    "optional repack8x8 candidates skipped");
        }

        final int rows = 40;
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62028L);
        KAIQ4K8x8RepackedMatrix repacked =
                KAIQ4K8x8RepackedMatrix.maybeCreate("blk.0.ffn_gate.weight", packed, rows, cols);
        if (repacked == null) {
            return new Result(false, false, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY,
                    0L, 0L, 0L, "repack construction failed");
        }

        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
        float[] blockOut = new float[rows];
        float[] directOut = new float[rows];
        float[] lowRegOut = new float[rows];

        KAIQ4K8x8VectorKernel.resetStats();
        KAIQ4K8x8VectorKernel.dotRows(repacked, 0, rows, q8, blockOut);
        boolean blockStats = KAIQ4K8x8VectorKernel.tileCalls() == 5L
                && KAIQ4K8x8VectorKernel.fusedTilePairs() == 2L
                && KAIQ4K8x8VectorKernel.singleTiles() == 1L
                && KAIQ4K8x8VectorKernel.q8PairBuilds() == 256L
                && KAIQ4K8x8VectorKernel.q8BlockExpansions() == 4L
                && KAIQ4K8x8VectorKernel.qBulkCopies() == 5L
                && KAIQ4K8x8VectorKernel.metaBulkCopies() == 5L
                && KAIQ4K8x8VectorKernel.qVectorBits() == 256
                && KAIQ4K8x8VectorKernel.qLongLoads() == 0L
                && KAIQ4K8x8VectorKernel.metaScalarLoads() == 0L
                && KAIQ4K8x8VectorKernel.horizontalReductions() == 0L;

        KAIQ4K8x8DirectPairKernel.resetStats();
        KAIQ4K8x8DirectPairKernel.dotRows(repacked, 0, rows, q8, directOut);
        long expectedDirectPairs = 3L * (cols / KAIQ4_KCodec.BLOCK_ELEMENTS)
                * KAIQ4K8x8RepackedMatrix.GROUPS * 32L; // 2 fused streams + 1 trailing single
        boolean directStats = KAIQ4K8x8DirectPairKernel.tileCalls() == 5L
                && KAIQ4K8x8DirectPairKernel.fusedTilePairs() == 2L
                && KAIQ4K8x8DirectPairKernel.singleTiles() == 1L
                && KAIQ4K8x8DirectPairKernel.q8PairBuilds() == expectedDirectPairs
                && KAIQ4K8x8DirectPairKernel.q8BlockExpansions() == 0L
                && KAIQ4K8x8DirectPairKernel.q8SharedBlockBytes() == 0
                && KAIQ4K8x8DirectPairKernel.qBulkCopies() == 5L
                && KAIQ4K8x8DirectPairKernel.metaBulkCopies() == 5L
                && KAIQ4K8x8DirectPairKernel.qVectorBits() == 256;
        long blockCertFusedPairs = KAIQ4K8x8VectorKernel.fusedTilePairs();
        long blockCertQ8Pairs = KAIQ4K8x8VectorKernel.q8PairBuilds();
        long blockCertExpansions = KAIQ4K8x8VectorKernel.q8BlockExpansions();
        long directCertFusedPairs = KAIQ4K8x8DirectPairKernel.fusedTilePairs();
        long directCertSingles = KAIQ4K8x8DirectPairKernel.singleTiles();
        long directCertQ8Pairs = KAIQ4K8x8DirectPairKernel.q8PairBuilds();

        KAIQ4K8x8DirectPairLowRegKernel.resetStats();
        KAIQ4K8x8DirectPairLowRegKernel.dotRows(repacked, 0, rows, q8, lowRegOut);
        boolean lowRegStats = KAIQ4K8x8DirectPairLowRegKernel.tileCalls() == 5L
                && KAIQ4K8x8DirectPairLowRegKernel.fusedTilePairs() == 2L
                && KAIQ4K8x8DirectPairLowRegKernel.singleTiles() == 1L
                && KAIQ4K8x8DirectPairLowRegKernel.q8PairBuilds() == expectedDirectPairs
                && KAIQ4K8x8DirectPairLowRegKernel.q8BlockExpansions() == 0L
                && KAIQ4K8x8DirectPairLowRegKernel.q8SharedBlockBytes() == 0
                && KAIQ4K8x8DirectPairLowRegKernel.qBulkCopies() == 5L
                && KAIQ4K8x8DirectPairLowRegKernel.metaBulkCopies() == 5L
                && KAIQ4K8x8DirectPairLowRegKernel.metaVectorLoads() == 160L
                && KAIQ4K8x8DirectPairLowRegKernel.qVectorBits() == 256;
        long lowRegCertFusedPairs = KAIQ4K8x8DirectPairLowRegKernel.fusedTilePairs();
        long lowRegCertSingles = KAIQ4K8x8DirectPairLowRegKernel.singleTiles();
        long lowRegCertQ8Pairs = KAIQ4K8x8DirectPairLowRegKernel.q8PairBuilds();
        long lowRegCertMetaLoads = KAIQ4K8x8DirectPairLowRegKernel.metaVectorLoads();

        double maxAbs = 0.0;
        double squaredError = 0.0;
        double squaredReference = 0.0;
        double maxNormAbs = 0.0;
        double directVsBlock = 0.0;
        double lowRegVsDirect = 0.0;
        for (int row = 0; row < rows; row++) {
            float baseline = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
            double error = (double) lowRegOut[row] - baseline;
            double abs = Math.abs(error);
            maxAbs = Math.max(maxAbs, abs);
            squaredError += error * error;
            squaredReference += (double) baseline * baseline;
            maxNormAbs = Math.max(maxNormAbs, abs / Math.max(1.0, Math.abs((double) baseline)));
            directVsBlock = Math.max(directVsBlock,
                    Math.abs((double) directOut[row] - blockOut[row]));
            lowRegVsDirect = Math.max(lowRegVsDirect,
                    Math.abs((double) lowRegOut[row] - directOut[row]));
        }
        double rmsRel = Math.sqrt(squaredError / Math.max(1.0e-30, squaredReference));
        boolean numerical = rmsRel <= 0.025 && maxNormAbs <= 0.10
                && directVsBlock <= 1.0 && lowRegVsDirect <= 1.0;

        String blockMode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK8);
        String directMode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT);
        String lowRegMode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG);
        boolean profile = blockMode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(blockMode))
                && directMode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(directMode))
                && lowRegMode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(lowRegMode));

        final int benchRows = 192;
        final int benchCols = 3584;
        ByteBuffer benchHeap = makeQ4(benchRows, benchCols, 0x280628L);
        ByteBuffer bench = ByteBuffer.allocateDirect(benchHeap.capacity()).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < benchHeap.capacity(); i++) bench.put(i, benchHeap.get(i));
        KAIQ4K8x8RepackedMatrix benchRepack =
                KAIQ4K8x8RepackedMatrix.maybeCreate("blk.0.ffn_gate.weight", bench, benchRows, benchCols);
        float[] benchVector = vector(benchCols);
        float[] packedOut = new float[benchRows];
        float[] blockBenchOut = new float[benchRows];
        float[] directBenchOut = new float[benchRows];
        float[] lowRegBenchOut = new float[benchRows];
        KAIQ8_KActivation benchQ8 = KAIQ4_KCodec.quantizeActivation(benchVector);

        // Certify the real-model-width metadata target explicitly: 3584 cols
        // means 14 Q4_K blocks, so 32 vectors/fused pair/block = 28/row.
        KAIQ4K8x8DirectPairLowRegKernel.resetStats();
        timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
        long expectedLowRegMeta = (long) benchRows * 28L;
        boolean lowRegModelShapeStats = KAIQ4K8x8DirectPairLowRegKernel.singleTiles() == 0L
                && KAIQ4K8x8DirectPairLowRegKernel.metaVectorLoads() == expectedLowRegMeta;
        KAIQ4K8x8DirectPairLowRegKernel.resetStats();

        // V6.32.0: deliberately over-warm the repack candidates here. This
        // certification runs before the real-model autotune, so C2 can finish
        // compiling the larger DIRECTPAIR/LOWREG methods without contaminating
        // the persistent A/B profile with a cold compilation sample.
        for (int warm = 0; warm < 64; warm++) {
            timePacked(bench, benchRows, benchCols, benchVector, packedOut);
            timeBlock(benchRepack, benchRows, benchQ8, blockBenchOut);
            timeDirect(benchRepack, benchRows, benchQ8, directBenchOut);
            timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
        }
        long[] packedSamples = new long[7];
        long[] blockSamples = new long[7];
        long[] directSamples = new long[7];
        long[] lowRegSamples = new long[7];
        for (int i = 0; i < 7; i++) {
            int rotation = i % 4;
            if (rotation == 0) {
                packedSamples[i] = timePacked(bench, benchRows, benchCols, benchVector, packedOut);
                blockSamples[i] = timeBlock(benchRepack, benchRows, benchQ8, blockBenchOut);
                directSamples[i] = timeDirect(benchRepack, benchRows, benchQ8, directBenchOut);
                lowRegSamples[i] = timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
            } else if (rotation == 1) {
                blockSamples[i] = timeBlock(benchRepack, benchRows, benchQ8, blockBenchOut);
                directSamples[i] = timeDirect(benchRepack, benchRows, benchQ8, directBenchOut);
                lowRegSamples[i] = timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
                packedSamples[i] = timePacked(bench, benchRows, benchCols, benchVector, packedOut);
            } else if (rotation == 2) {
                directSamples[i] = timeDirect(benchRepack, benchRows, benchQ8, directBenchOut);
                lowRegSamples[i] = timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
                packedSamples[i] = timePacked(bench, benchRows, benchCols, benchVector, packedOut);
                blockSamples[i] = timeBlock(benchRepack, benchRows, benchQ8, blockBenchOut);
            } else {
                lowRegSamples[i] = timeLowReg(benchRepack, benchRows, benchQ8, lowRegBenchOut);
                packedSamples[i] = timePacked(bench, benchRows, benchCols, benchVector, packedOut);
                blockSamples[i] = timeBlock(benchRepack, benchRows, benchQ8, blockBenchOut);
                directSamples[i] = timeDirect(benchRepack, benchRows, benchQ8, directBenchOut);
            }
        }
        long packedNs = median(packedSamples);
        long blockNs = median(blockSamples);
        long directNs = median(directSamples);
        long lowRegNs = median(lowRegSamples);
        boolean certified = numerical && blockStats && directStats && lowRegStats
                && lowRegModelShapeStats && profile;

        String detail = String.format(Locale.ROOT,
                "available=true maxAbs=%.9g rmsRel=%.9g maxNormAbs=%.9g directVsBlock=%.9g lowRegVsDirect=%.9g "
                + "blockStats=%s directStats=%s lowRegStats=%s profile=%s bytes=%d tiles=%d "
                + "block.fusedPairs=%d block.q8PairBuilds=%d block.q8BlockExpansions=%d block.q8SharedBlockBytes=%d "
                + "direct.fusedPairs=%d direct.singleTiles=%d direct.q8PairBuilds=%d direct.q8BlockExpansions=%d direct.q8SharedBlockBytes=%d "
                + "direct.qVectorLoads=%d direct.metaVectorLoads=%d direct.qBulkCopies=%d direct.metaBulkCopies=%d "
                + "lowReg.fusedPairs=%d lowReg.singleTiles=%d lowReg.q8PairBuilds=%d lowReg.metaVectorLoads=%d lowReg.model3584MetaPerRow=%.1f lowReg.modelShapeStats=%s "
                + "syntheticPackedVector=%.3fms blockExp=%.3fms directPair=%.3fms lowReg=%.3fms lowRegVsDirectSpeedup=%.3fx lowRegVsPacked=%.3fx",
                maxAbs, rmsRel, maxNormAbs, directVsBlock, lowRegVsDirect,
                blockStats, directStats, lowRegStats, profile, repacked.byteSize(), repacked.tiles(),
                blockCertFusedPairs, blockCertQ8Pairs, blockCertExpansions, KAIQ4K8x8VectorKernel.q8SharedBlockBytes(),
                directCertFusedPairs, directCertSingles, directCertQ8Pairs, KAIQ4K8x8DirectPairKernel.q8BlockExpansions(),
                KAIQ4K8x8DirectPairKernel.q8SharedBlockBytes(), KAIQ4K8x8DirectPairKernel.qVectorLoads(),
                KAIQ4K8x8DirectPairKernel.metaVectorLoads(), KAIQ4K8x8DirectPairKernel.qBulkCopies(),
                KAIQ4K8x8DirectPairKernel.metaBulkCopies(),
                lowRegCertFusedPairs, lowRegCertSingles, lowRegCertQ8Pairs, lowRegCertMetaLoads,
                28.0, lowRegModelShapeStats,
                packedNs / 1_000_000.0, blockNs / 1_000_000.0, directNs / 1_000_000.0, lowRegNs / 1_000_000.0,
                lowRegNs > 0 ? (double) directNs / lowRegNs : 0.0,
                lowRegNs > 0 ? (double) packedNs / lowRegNs : 0.0);

        KAIQ4K8x8VectorKernel.resetStats();
        KAIQ4K8x8DirectPairKernel.resetStats();
        KAIQ4K8x8DirectPairLowRegKernel.resetStats();
        KAIQ4K8x8RepackedMatrix.resetStats();
        return new Result(certified, true, maxAbs, rmsRel, packedNs, lowRegNs,
                repacked.byteSize(), detail);
    }

    private static long timePacked(ByteBuffer packed, int rows, int cols,
                                   float[] vector, float[] out) {
        long start = System.nanoTime();
        KAIQ4KVectorApiKernel.dotRows(packed, 0, rows, cols, vector, out);
        long elapsed = System.nanoTime() - start;
        if (out[0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeBlock(KAIQ4K8x8RepackedMatrix repacked, int rows,
                                  KAIQ8_KActivation q8, float[] out) {
        long start = System.nanoTime();
        KAIQ4K8x8VectorKernel.dotRows(repacked, 0, rows, q8, out);
        long elapsed = System.nanoTime() - start;
        if (out[0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeDirect(KAIQ4K8x8RepackedMatrix repacked, int rows,
                                   KAIQ8_KActivation q8, float[] out) {
        long start = System.nanoTime();
        KAIQ4K8x8DirectPairKernel.dotRows(repacked, 0, rows, q8, out);
        long elapsed = System.nanoTime() - start;
        if (out[0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
        return elapsed;
    }

    private static long timeLowReg(KAIQ4K8x8RepackedMatrix repacked, int rows,
                                   KAIQ8_KActivation q8, float[] out) {
        long start = System.nanoTime();
        KAIQ4K8x8DirectPairLowRegKernel.dotRows(repacked, 0, rows, q8, out);
        long elapsed = System.nanoTime() - start;
        if (out[0] == Float.NEGATIVE_INFINITY) throw new AssertionError();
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

    public record Result(boolean certified, boolean available,
                         double maxAbsError, double maxRelativeError,
                         long packedVectorNanos, long repack8x8Nanos,
                         long repackBytes, String detail) {
        public double packedVectorMillis() { return packedVectorNanos / 1_000_000.0; }
        public double repack8x8Millis() { return repack8x8Nanos / 1_000_000.0; }
        public double speedup() { return repack8x8Nanos > 0 ? (double) packedVectorNanos / repack8x8Nanos : 0.0; }
    }
}
