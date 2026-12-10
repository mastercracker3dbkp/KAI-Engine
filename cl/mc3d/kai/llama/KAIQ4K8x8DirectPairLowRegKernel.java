package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 LOWREG direct-pair Q4_K 2x8 candidate.
 *
 * Two adjacent 8-row tiles share each compact-Q8 register pair directly, as in
 * V6.32.0 DIRECTPAIR. The V6.32.0 route reloads ds metadata once per
 * 8-position phase; LOWREG hoists ds0/ds1 once per group and postpones dm0/dm1
 * until the Q4 unpack temporaries are dead. This reduces metadata from 80
 * vectors per fused pair/block to 32 (28 vectors/row at 14 Q4_K blocks) while
 * preserving the phase-local ShortVector arithmetic and zero Q8 block-expansion
 * traffic.
 *
 * The persistent repacked layout and numerical contract are unchanged.
 */
final class KAIQ4K8x8DirectPairLowRegKernel {
    private static final FloatVector FV_ZERO = FloatVector.zero(FloatVector.SPECIES_256);
    private static final ShortVector SV_ZERO = ShortVector.zero(ShortVector.SPECIES_256);
    private static final VectorMask<Short> UPPER_8 =
            VectorMask.fromLong(ShortVector.SPECIES_256, 0xff00L);

    private static final ThreadLocal<float[]> RESULT =
            ThreadLocal.withInitial(() -> new float[16]);
    private static final ThreadLocal<Scratch> SCRATCH =
            ThreadLocal.withInitial(Scratch::new);

    private static final LongAdder WORKER_CALLS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();
    private static final LongAdder TILE_CALLS = new LongAdder();
    private static final LongAdder FUSED_TILE_PAIRS = new LongAdder();
    private static final LongAdder SINGLE_TILES = new LongAdder();
    private static final LongAdder Q8_PAIR_BUILDS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder Q_VECTOR_LOADS = new LongAdder();
    private static final LongAdder META_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q_BULK_COPIES = new LongAdder();
    private static final LongAdder Q_BULK_BYTES = new LongAdder();
    private static final LongAdder META_BULK_COPIES = new LongAdder();
    private static final LongAdder META_BULK_BYTES = new LongAdder();

    private KAIQ4K8x8DirectPairLowRegKernel() { }

    static boolean available() {
        return KAIQ4K8x8RepackedMatrix.globallyEligible();
    }

    static void dotRows(
            KAIQ4K8x8RepackedMatrix repacked,
            int fromRow,
            int toRow,
            KAIQ8_KActivation activation,
            float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K LOWREG direct-pair repack Vector API unavailable");
        }
        if (repacked == null || fromRow < 0 || toRow < fromRow
                || toRow > repacked.rows() || output == null || output.length < toRow
                || activation == null || activation.elements() != repacked.cols()) {
            throw new IllegalArgumentException("invalid Q4_K LOWREG direct-pair row range/shape");
        }
        if (fromRow == toRow) return;

        long workerStart = System.nanoTime();
        int firstTile = fromRow / KAIQ4K8x8RepackedMatrix.TILE_ROWS;
        int lastTile = (toRow - 1) / KAIQ4K8x8RepackedMatrix.TILE_ROWS;
        ByteBuffer data = repacked.view();
        FloatBuffer floatView = data.asFloatBuffer();
        float[] result = RESULT.get();
        Scratch scratch = SCRATCH.get();
        int metaFloats = repacked.metaStripeFloats();
        int qBytes = repacked.qStripeBytes();
        float[] metaScratch = scratch.meta(Math.multiplyExact(metaFloats, 2));
        byte[] qScratch = scratch.q(Math.multiplyExact(qBytes, 2));
        byte[] q8 = activation.quants();
        int[] sums32 = activation.sums32();
        float[] q8Scales = activation.scales();

        long localTiles = 0L;
        long localPairs = 0L;
        long localSingles = 0L;
        long localRows = 0L;

        int tile = firstTile;
        while (tile <= lastTile) {
            if (tile + 1 <= lastTile) {
                dotTilePairInto(data, floatView, repacked, tile,
                        metaScratch, qScratch, q8, sums32, q8Scales, result);
                localRows += storeTileResult(repacked, tile, fromRow, toRow, result, 0, output);
                localRows += storeTileResult(repacked, tile + 1, fromRow, toRow, result, 8, output);
                localTiles += 2L;
                localPairs++;
                tile += 2;
            } else {
                dotSingleTileInto(data, floatView, repacked, tile,
                        metaScratch, qScratch, q8, sums32, q8Scales, result);
                localRows += storeTileResult(repacked, tile, fromRow, toRow, result, 0, output);
                localTiles++;
                localSingles++;
                tile++;
            }
        }

        WORKER_CALLS.increment();
        WORKER_NANOS.add(System.nanoTime() - workerStart);
        TILE_CALLS.add(localTiles);
        FUSED_TILE_PAIRS.add(localPairs);
        SINGLE_TILES.add(localSingles);
        ROWS.add(localRows);

        long blockTiles = Math.multiplyExact(localTiles, (long) repacked.blocks());
        Q_VECTOR_LOADS.add(Math.multiplyExact(blockTiles, 32L));
        // LOWREG loads ds/dm once per group after Q temporaries are dead:
        // 32 metadata vectors / fused pair / Q4_K block. Singles retain 16.
        long pairMeta = Math.multiplyExact(localPairs,
                Math.multiplyExact((long) repacked.blocks(), 32L));
        long singleMeta = Math.multiplyExact(localSingles,
                Math.multiplyExact((long) repacked.blocks(), 16L));
        META_VECTOR_LOADS.add(Math.addExact(pairMeta, singleMeta));

        long q8PairsPerTileStream = Math.multiplyExact((long) repacked.blocks(),
                Math.multiplyExact((long) KAIQ4K8x8RepackedMatrix.GROUPS, 32L));
        // One pair stream serves two tiles; odd singles use one stream too.
        Q8_PAIR_BUILDS.add(Math.multiplyExact(localPairs + localSingles, q8PairsPerTileStream));

        Q_BULK_COPIES.add(localTiles);
        Q_BULK_BYTES.add(Math.multiplyExact(localTiles, (long) qBytes));
        META_BULK_COPIES.add(localTiles);
        META_BULK_BYTES.add(Math.multiplyExact(localTiles, (long) repacked.metaStripeBytes()));
    }

    private static int storeTileResult(
            KAIQ4K8x8RepackedMatrix repacked,
            int tile,
            int fromRow,
            int toRow,
            float[] result,
            int resultBase,
            float[] output) {
        int tileRow = tile * KAIQ4K8x8RepackedMatrix.TILE_ROWS;
        int lo = Math.max(fromRow, tileRow);
        int hi = Math.min(toRow, tileRow + repacked.validRowsInTile(tile));
        for (int row = lo; row < hi; row++) {
            output[row] = result[resultBase + row - tileRow];
        }
        return Math.max(0, hi - lo);
    }

    private static void dotTilePairInto(
            ByteBuffer data,
            FloatBuffer floatView,
            KAIQ4K8x8RepackedMatrix repacked,
            int tileA,
            float[] metaScratch,
            byte[] qScratch,
            byte[] q8,
            int[] sums32,
            float[] q8Scales,
            float[] result) {
        int tileB = tileA + 1;
        int metaFloats = repacked.metaStripeFloats();
        int qBytes = repacked.qStripeBytes();
        floatView.get(repacked.tileMetaOffset(tileA) >>> 2, metaScratch, 0, metaFloats);
        floatView.get(repacked.tileMetaOffset(tileB) >>> 2, metaScratch, metaFloats, metaFloats);
        data.get(repacked.tileQOffset(tileA), qScratch, 0, qBytes);
        data.get(repacked.tileQOffset(tileB), qScratch, qBytes, qBytes);

        FloatVector accA = FV_ZERO;
        FloatVector accB = FV_ZERO;

        for (int block = 0; block < repacked.blocks(); block++) {
            int actBase = block * KAIQ4_KCodec.BLOCK_ELEMENTS;
            int sumBase = block * 8;
            float d8 = q8Scales[block];
            int metaBlockA = repacked.metaBlockOffsetInScratch(block) / Float.BYTES;
            int metaBlockB = metaFloats + metaBlockA;
            int qBlockA = repacked.qBlockOffsetInScratch(block);
            int qBlockB = qBytes + qBlockA;

            for (int group = 0; group < KAIQ4K8x8RepackedMatrix.GROUPS; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                int a0 = actBase + sub0 * 32;
                int a1 = actBase + sub1 * 32;
                int metaBaseA = metaBlockA
                        + group * (KAIQ4K8x8RepackedMatrix.META_GROUP_BYTES / Float.BYTES);
                int metaBaseB = metaBlockB
                        + group * (KAIQ4K8x8RepackedMatrix.META_GROUP_BYTES / Float.BYTES);
                int qBaseA = qBlockA + group * KAIQ4K8x8RepackedMatrix.Q_GROUP_BYTES;
                int qBaseB = qBlockB + group * KAIQ4K8x8RepackedMatrix.Q_GROUP_BYTES;

                // Hoist only the scale vectors. Min vectors are loaded after Q
                // temporaries die. This keeps the live set lower than the old
                // all-metadata experiment while removing the 4x ds reload.
                FloatVector ds0A = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseA);
                FloatVector ds1A = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseA + 16);
                FloatVector ds0B = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseB);
                FloatVector ds1B = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseB + 16);

                for (int phase = 0; phase < 4; phase++) {
                    int phaseStart = phase * 8;
                    ShortVector lowShortA = SV_ZERO;
                    ShortVector highShortA = SV_ZERO;
                    ShortVector lowShortB = SV_ZERO;
                    ShortVector highShortB = SV_ZERO;

                    for (int i = phaseStart; i < phaseStart + 8; i += 4) {
                        ByteVector packedA = ByteVector.fromArray(ByteVector.SPECIES_256,
                                qScratch, qBaseA + i * KAIQ4K8x8RepackedMatrix.TILE_ROWS);
                        ByteVector lowBytesA = packedA.and((byte) 0x0f);
                        ByteVector highBytesA = packedA.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                        ByteVector packedB = ByteVector.fromArray(ByteVector.SPECIES_256,
                                qScratch, qBaseB + i * KAIQ4K8x8RepackedMatrix.TILE_ROWS);
                        ByteVector lowBytesB = packedB.and((byte) 0x0f);
                        ByteVector highBytesB = packedB.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);

                        for (int part = 0; part < 2; part++) {
                            int activationOffset = i + (part << 1);
                            ShortVector lowAct = q8Pair(q8, a0 + activationOffset);
                            ShortVector highAct = q8Pair(q8, a1 + activationOffset);

                            ShortVector lowQA = (ShortVector) lowBytesA.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            ShortVector highQA = (ShortVector) highBytesA.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            lowShortA = lowShortA.add(lowQA.mul(lowAct));
                            highShortA = highShortA.add(highQA.mul(highAct));

                            ShortVector lowQB = (ShortVector) lowBytesB.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            ShortVector highQB = (ShortVector) highBytesB.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            lowShortB = lowShortB.add(lowQB.mul(lowAct));
                            highShortB = highShortB.add(highQB.mul(highAct));
                        }
                    }

                    FloatVector lowFA = shortPhaseToFloat(lowShortA);
                    FloatVector highFA = shortPhaseToFloat(highShortA);
                    accA = accA.add(ds0A.mul(lowFA).add(ds1A.mul(highFA)).mul(d8));
                    FloatVector lowFB = shortPhaseToFloat(lowShortB);
                    FloatVector highFB = shortPhaseToFloat(highShortB);
                    accB = accB.add(ds0B.mul(lowFB).add(ds1B.mul(highFB)).mul(d8));
                }

                float sum0 = (float) sums32[sumBase + sub0];
                float sum1 = (float) sums32[sumBase + sub1];
                FloatVector dm0A = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseA + 8);
                FloatVector dm1A = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseA + 24);
                accA = accA.sub(dm0A.mul(sum0).add(dm1A.mul(sum1)).mul(d8));
                FloatVector dm0B = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseB + 8);
                FloatVector dm1B = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBaseB + 24);
                accB = accB.sub(dm0B.mul(sum0).add(dm1B.mul(sum1)).mul(d8));
            }
        }

        accA.intoArray(result, 0);
        accB.intoArray(result, 8);
    }

    /** Certified V6.32.0-style compact-Q8 fallback for an odd trailing tile. */
    private static void dotSingleTileInto(
            ByteBuffer data,
            FloatBuffer floatView,
            KAIQ4K8x8RepackedMatrix repacked,
            int tile,
            float[] metaScratch,
            byte[] qScratch,
            byte[] q8,
            int[] sums32,
            float[] q8Scales,
            float[] result) {
        int metaFloats = repacked.metaStripeFloats();
        int qBytes = repacked.qStripeBytes();
        floatView.get(repacked.tileMetaOffset(tile) >>> 2, metaScratch, 0, metaFloats);
        data.get(repacked.tileQOffset(tile), qScratch, 0, qBytes);

        FloatVector acc = FV_ZERO;
        for (int block = 0; block < repacked.blocks(); block++) {
            int actBase = block * KAIQ4_KCodec.BLOCK_ELEMENTS;
            int sumBase = block * 8;
            float d8 = q8Scales[block];
            int metaBlock = repacked.metaBlockOffsetInScratch(block) / Float.BYTES;
            int qBlock = repacked.qBlockOffsetInScratch(block);
            for (int group = 0; group < KAIQ4K8x8RepackedMatrix.GROUPS; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                int metaBase = metaBlock
                        + group * (KAIQ4K8x8RepackedMatrix.META_GROUP_BYTES / Float.BYTES);
                FloatVector ds0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase);
                FloatVector dm0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 8);
                FloatVector ds1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 16);
                FloatVector dm1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 24);
                int qBase = qBlock + group * KAIQ4K8x8RepackedMatrix.Q_GROUP_BYTES;
                int a0 = actBase + sub0 * 32;
                int a1 = actBase + sub1 * 32;
                IntVector lowDot = IntVector.zero(IntVector.SPECIES_256);
                IntVector highDot = IntVector.zero(IntVector.SPECIES_256);
                for (int phase = 0; phase < 4; phase++) {
                    int phaseStart = phase * 8;
                    ShortVector lowShort = SV_ZERO;
                    ShortVector highShort = SV_ZERO;
                    for (int i = phaseStart; i < phaseStart + 8; i += 4) {
                        ByteVector packed = ByteVector.fromArray(ByteVector.SPECIES_256,
                                qScratch, qBase + i * KAIQ4K8x8RepackedMatrix.TILE_ROWS);
                        ByteVector lowBytes = packed.and((byte) 0x0f);
                        ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                        for (int part = 0; part < 2; part++) {
                            ShortVector lowQ = (ShortVector) lowBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            ShortVector highQ = (ShortVector) highBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            int activationOffset = i + (part << 1);
                            ShortVector lowAct = q8Pair(q8, a0 + activationOffset);
                            ShortVector highAct = q8Pair(q8, a1 + activationOffset);
                            lowShort = lowShort.add(lowQ.mul(lowAct));
                            highShort = highShort.add(highQ.mul(highAct));
                        }
                    }
                    lowDot = lowDot.add(shortHalfToInt(lowShort, 0)).add(shortHalfToInt(lowShort, 1));
                    highDot = highDot.add(shortHalfToInt(highShort, 0)).add(shortHalfToInt(highShort, 1));
                }
                FloatVector lowF = intToFloat(lowDot);
                FloatVector highF = intToFloat(highDot);
                FloatVector weighted0 = ds0.mul(lowF).sub(dm0.mul((float) sums32[sumBase + sub0]));
                FloatVector weighted1 = ds1.mul(highF).sub(dm1.mul((float) sums32[sumBase + sub1]));
                acc = acc.add(weighted0.add(weighted1).mul(d8));
            }
        }
        acc.intoArray(result, 0);
    }

    private static ShortVector q8Pair(byte[] q8, int first) {
        ShortVector lo = ShortVector.broadcast(ShortVector.SPECIES_256, (short) q8[first]);
        ShortVector hi = ShortVector.broadcast(ShortVector.SPECIES_256, (short) q8[first + 1]);
        return lo.blend(hi, UPPER_8);
    }

    private static IntVector shortHalfToInt(ShortVector shorts, int part) {
        return (IntVector) shorts.convertShape(VectorOperators.S2I, IntVector.SPECIES_256, part);
    }

    private static FloatVector intToFloat(IntVector ints) {
        return (FloatVector) ints.convertShape(VectorOperators.I2F, FloatVector.SPECIES_256, 0);
    }

    private static FloatVector shortPhaseToFloat(ShortVector shorts) {
        IntVector lo = shortHalfToInt(shorts, 0);
        IntVector hi = shortHalfToInt(shorts, 1);
        return intToFloat(lo.add(hi));
    }

    static void resetStats() {
        WORKER_CALLS.reset();
        WORKER_NANOS.reset();
        TILE_CALLS.reset();
        FUSED_TILE_PAIRS.reset();
        SINGLE_TILES.reset();
        Q8_PAIR_BUILDS.reset();
        ROWS.reset();
        Q_VECTOR_LOADS.reset();
        META_VECTOR_LOADS.reset();
        Q_BULK_COPIES.reset();
        Q_BULK_BYTES.reset();
        META_BULK_COPIES.reset();
        META_BULK_BYTES.reset();
    }

    static long workerCalls() { return WORKER_CALLS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
    static long tileCalls() { return TILE_CALLS.sum(); }
    static long fusedTilePairs() { return FUSED_TILE_PAIRS.sum(); }
    static long singleTiles() { return SINGLE_TILES.sum(); }
    static long q8PairBuilds() { return Q8_PAIR_BUILDS.sum(); }
    static long rows() { return ROWS.sum(); }
    static long qVectorLoads() { return Q_VECTOR_LOADS.sum(); }
    static long metaVectorLoads() { return META_VECTOR_LOADS.sum(); }
    static long qBulkCopies() { return Q_BULK_COPIES.sum(); }
    static long qBulkBytes() { return Q_BULK_BYTES.sum(); }
    static long metaBulkCopies() { return META_BULK_COPIES.sum(); }
    static long metaBulkBytes() { return META_BULK_BYTES.sum(); }
    static int qVectorBits() { return 256; }
    static long q8BlockExpansions() { return 0L; }
    static int q8SharedBlockBytes() { return 0; }

    private static final class Scratch {
        private float[] meta = new float[0];
        private byte[] q = new byte[0];
        float[] meta(int required) {
            if (meta.length < required) meta = new float[required];
            return meta;
        }
        byte[] q(int required) {
            if (q.length < required) q = new byte[required];
            return q;
        }
    }
}
