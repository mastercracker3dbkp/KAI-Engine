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
 * V6.32.0 Q4_K compact-Q8 tile-stripe kernel with 2x8 output-tile fusion.
 *
 * Two adjacent 8-row repacked tiles are consumed together. The compact Q8
 * activation pair is broadcast/blended once and reused by both tiles, while
 * each tile keeps its own Q4/meta stream and FloatVector accumulator. This
 * halves Q8 pair construction for fully paired ranges without changing the
 * repacked matrix format, Q4 arithmetic, metadata interpretation, or output
 * precision. A trailing odd tile uses the certified 8x8 path.
 *
 * Scratch, Q8 arrays, sums, and scales are resolved once per worker call. The
 * optional per-tile phase profiler remains disabled by default and can be
 * enabled with -Dkai.cpu.q4k.repack8x8.phaseProfile=true.
 *
 * No JDK-internal API, native binding, JNI/JNA/FFM, or preview API is used.
 */
final class KAIQ4K8x8VectorKernel {
    private static final FloatVector FV_ZERO = FloatVector.zero(FloatVector.SPECIES_256);
    private static final IntVector IV_ZERO = IntVector.zero(IntVector.SPECIES_256);
    private static final ShortVector SV_ZERO = ShortVector.zero(ShortVector.SPECIES_256);
    private static final VectorMask<Short> UPPER_8 =
            VectorMask.fromLong(ShortVector.SPECIES_256, 0xff00L);
    private static final boolean PHASE_PROFILE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4k.repack8x8.phaseProfile", "false"));

    private static final ThreadLocal<float[]> RESULT =
            ThreadLocal.withInitial(() -> new float[16]);
    private static final ThreadLocal<Scratch> SCRATCH =
            ThreadLocal.withInitial(Scratch::new);
    private static final ThreadLocal<long[]> PHASES =
            ThreadLocal.withInitial(() -> new long[4]);

    private static final LongAdder WORKER_CALLS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();
    private static final LongAdder TILE_CALLS = new LongAdder();
    private static final LongAdder FUSED_TILE_PAIRS = new LongAdder();
    private static final LongAdder SINGLE_TILES = new LongAdder();
    private static final LongAdder Q8_PAIR_BUILDS = new LongAdder();
    private static final LongAdder Q8_BLOCK_EXPANSIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder COMPUTED_TILE_ROWS = new LongAdder();
    private static final LongAdder Q_VECTOR_LOADS = new LongAdder();
    private static final LongAdder META_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q_BULK_COPIES = new LongAdder();
    private static final LongAdder Q_BULK_BYTES = new LongAdder();
    private static final LongAdder META_BULK_COPIES = new LongAdder();
    private static final LongAdder META_BULK_BYTES = new LongAdder();
    private static final LongAdder Q_BULK_NANOS = new LongAdder();
    private static final LongAdder META_BULK_NANOS = new LongAdder();
    private static final LongAdder DOT_SCALE_NANOS = new LongAdder();
    private static final LongAdder OUTPUT_STORE_NANOS = new LongAdder();
    private static final LongAdder Q8_PREP_CALLS = new LongAdder();
    private static final LongAdder Q8_PREP_NANOS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4K8x8VectorKernel() { }

    static boolean available() {
        return KAIQ4K8x8RepackedMatrix.globallyEligible();
    }

    static KAIQ8_KActivation quantizeActivation(float[] vector) {
        long start = System.nanoTime();
        KAIQ8_KActivation activation = KAIQ4_KCodec.quantizeActivation(vector);
        Q8_PREP_CALLS.increment();
        Q8_PREP_NANOS.add(System.nanoTime() - start);
        return activation;
    }

    static void dotRows(
            KAIQ4K8x8RepackedMatrix repacked,
            int fromRow,
            int toRow,
            KAIQ8_KActivation activation,
            float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K 2x8 repack Vector API unavailable");
        }
        if (repacked == null || fromRow < 0 || toRow < fromRow
                || toRow > repacked.rows() || output == null || output.length < toRow
                || activation == null || activation.elements() != repacked.cols()) {
            throw new IllegalArgumentException("invalid Q4_K 2x8 row range/shape");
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
        long[] phases = PHASE_PROFILE ? PHASES.get() : null;
        if (phases != null) phases[0] = phases[1] = phases[2] = phases[3] = 0L;

        long localTiles = 0L;
        long localRows = 0L;
        long localPairs = 0L;
        long localSingles = 0L;

        int tile = firstTile;
        while (tile <= lastTile) {
            if (tile + 1 <= lastTile) {
                dotTilePairInto(data, floatView, repacked, tile,
                        metaScratch, qScratch, q8, sums32, q8Scales, result, phases);
                long storeStart = phases != null ? System.nanoTime() : 0L;
                localRows += storeTileResult(repacked, tile, fromRow, toRow, result, 0, output);
                localRows += storeTileResult(repacked, tile + 1, fromRow, toRow, result, 8, output);
                if (phases != null) phases[3] += System.nanoTime() - storeStart;
                localTiles += 2L;
                localPairs++;
                tile += 2;
            } else {
                dotSingleTileInto(data, floatView, repacked, tile,
                        metaScratch, qScratch, q8, sums32, q8Scales, result, phases);
                long storeStart = phases != null ? System.nanoTime() : 0L;
                localRows += storeTileResult(repacked, tile, fromRow, toRow, result, 0, output);
                if (phases != null) phases[3] += System.nanoTime() - storeStart;
                localTiles++;
                localSingles++;
                tile++;
            }
        }

        long elapsed = System.nanoTime() - workerStart;
        WORKER_CALLS.increment();
        WORKER_NANOS.add(elapsed);
        TILE_CALLS.add(localTiles);
        FUSED_TILE_PAIRS.add(localPairs);
        SINGLE_TILES.add(localSingles);
        ROWS.add(localRows);
        COMPUTED_TILE_ROWS.add(Math.multiplyExact(
                localTiles, (long) KAIQ4K8x8RepackedMatrix.TILE_ROWS));

        long blockTiles = Math.multiplyExact(localTiles, (long) repacked.blocks());
        Q_VECTOR_LOADS.add(Math.multiplyExact(blockTiles, 32L));
        META_VECTOR_LOADS.add(Math.multiplyExact(blockTiles, 16L));

        // One compact-Q8 pair build stream per fused pair or trailing single tile.
        long q8PairsPerSingle = Math.multiplyExact((long) repacked.blocks(),
                Math.multiplyExact((long) KAIQ4K8x8RepackedMatrix.GROUPS, 32L));
        Q8_PAIR_BUILDS.add(Math.multiplyExact(localSingles, q8PairsPerSingle));
        Q8_BLOCK_EXPANSIONS.add(Math.multiplyExact(localPairs, (long) repacked.blocks()));

        // The persistent stripe contract remains one Q and one metadata copy per physical tile.
        Q_BULK_COPIES.add(localTiles);
        Q_BULK_BYTES.add(Math.multiplyExact(localTiles, (long) qBytes));
        META_BULK_COPIES.add(localTiles);
        META_BULK_BYTES.add(Math.multiplyExact(localTiles, (long) repacked.metaStripeBytes()));
        if (phases != null) {
            META_BULK_NANOS.add(phases[0]);
            Q_BULK_NANOS.add(phases[1]);
            DOT_SCALE_NANOS.add(phases[2]);
            OUTPUT_STORE_NANOS.add(phases[3]);
        }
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
            float[] result,
            long[] phases) {
        int tileB = tileA + 1;
        int metaFloats = repacked.metaStripeFloats();
        int qBytes = repacked.qStripeBytes();

        long t = phases != null ? System.nanoTime() : 0L;
        floatView.get(repacked.tileMetaOffset(tileA) >>> 2, metaScratch, 0, metaFloats);
        floatView.get(repacked.tileMetaOffset(tileB) >>> 2, metaScratch, metaFloats, metaFloats);
        if (phases != null) phases[0] += System.nanoTime() - t;

        t = phases != null ? System.nanoTime() : 0L;
        data.get(repacked.tileQOffset(tileA), qScratch, 0, qBytes);
        data.get(repacked.tileQOffset(tileB), qScratch, qBytes, qBytes);
        if (phases != null) phases[1] += System.nanoTime() - t;

        long computeStart = phases != null ? System.nanoTime() : 0L;
        FloatVector accA = FV_ZERO;
        FloatVector accB = FV_ZERO;
        short[] q8ExpandedBlock = SCRATCH.get().q8Expanded();

        // V6.32.0: fuse activation preparation, not the entire register set.
        // A 4 KiB repeated-Q8 block is prepared once and consumed by both
        // adjacent tiles sequentially. This keeps the shared-activation win
        // while avoiding the severe C2 register spilling of a fully
        // simultaneous 16-row integer dot loop.
        for (int block = 0; block < repacked.blocks(); block++) {
            int actBase = block * KAIQ4_KCodec.BLOCK_ELEMENTS;
            expandQ8Block(q8, actBase, q8ExpandedBlock);
            int sumBase = block * 8;
            float d8 = q8Scales[block];
            int metaBlockA = repacked.metaBlockOffsetInScratch(block) / Float.BYTES;
            int metaBlockB = metaFloats + metaBlockA;
            int qBlockA = repacked.qBlockOffsetInScratch(block);
            int qBlockB = qBytes + qBlockA;

            accA = dotBlockTile(accA, metaScratch, qScratch,
                    metaBlockA, qBlockA, q8ExpandedBlock, sums32, sumBase, d8);
            accB = dotBlockTile(accB, metaScratch, qScratch,
                    metaBlockB, qBlockB, q8ExpandedBlock, sums32, sumBase, d8);
        }

        if (phases != null) phases[2] += System.nanoTime() - computeStart;
        accA.intoArray(result, 0);
        accB.intoArray(result, 8);
    }

    private static FloatVector dotBlockTile(
            FloatVector acc,
            float[] metaScratch,
            byte[] qScratch,
            int metaBlock,
            int qBlock,
            short[] q8ExpandedBlock,
            int[] sums32,
            int sumBase,
            float d8) {
        for (int group = 0; group < KAIQ4K8x8RepackedMatrix.GROUPS; group++) {
            int sub0 = group << 1;
            int sub1 = sub0 + 1;
            int metaBase = metaBlock
                    + group * (KAIQ4K8x8RepackedMatrix.META_GROUP_BYTES / Float.BYTES);
            int qBase = qBlock + group * KAIQ4K8x8RepackedMatrix.Q_GROUP_BYTES;
            IntVector lowDot = IV_ZERO;
            IntVector highDot = IV_ZERO;

            for (int phase = 0; phase < 4; phase++) {
                int phaseStart = phase * 8;
                ShortVector lowShort = SV_ZERO;
                ShortVector highShort = SV_ZERO;
                for (int i = phaseStart; i < phaseStart + 8; i += 4) {
                    ByteVector packed = ByteVector.fromArray(ByteVector.SPECIES_256, qScratch,
                            qBase + i * KAIQ4K8x8RepackedMatrix.TILE_ROWS);
                    ByteVector lowBytes = packed.and((byte) 0x0f);
                    ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                    for (int part = 0; part < 2; part++) {
                        ShortVector lowQ = (ShortVector) lowBytes.convertShape(
                                VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                        ShortVector highQ = (ShortVector) highBytes.convertShape(
                                VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                        int activationOffset = i + (part << 1);
                        ShortVector lowAct = ShortVector.fromArray(ShortVector.SPECIES_256,
                                q8ExpandedBlock, (sub0 * 32 + activationOffset) * 8);
                        ShortVector highAct = ShortVector.fromArray(ShortVector.SPECIES_256,
                                q8ExpandedBlock, (sub1 * 32 + activationOffset) * 8);
                        lowShort = lowShort.add(lowQ.mul(lowAct));
                        highShort = highShort.add(highQ.mul(highAct));
                    }
                }
                lowDot = lowDot.add(shortHalfToInt(lowShort, 0)).add(shortHalfToInt(lowShort, 1));
                highDot = highDot.add(shortHalfToInt(highShort, 0)).add(shortHalfToInt(highShort, 1));
            }

            FloatVector ds0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase);
            FloatVector dm0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 8);
            FloatVector ds1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 16);
            FloatVector dm1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 24);
            FloatVector lowF = intToFloat(lowDot);
            FloatVector highF = intToFloat(highDot);
            FloatVector weighted0 = ds0.mul(lowF).sub(dm0.mul((float) sums32[sumBase + sub0]));
            FloatVector weighted1 = ds1.mul(highF).sub(dm1.mul((float) sums32[sumBase + sub1]));
            acc = acc.add(weighted0.add(weighted1).mul(d8));
        }
        return acc;
    }

    private static void expandQ8Block(byte[] q8, int actBase, short[] expanded) {
        for (int i = 0; i < KAIQ4_KCodec.BLOCK_ELEMENTS; i++) {
            short v = (short) q8[actBase + i];
            int base = i << 3;
            expanded[base] = v;
            expanded[base + 1] = v;
            expanded[base + 2] = v;
            expanded[base + 3] = v;
            expanded[base + 4] = v;
            expanded[base + 5] = v;
            expanded[base + 6] = v;
            expanded[base + 7] = v;
        }
    }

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
            float[] result,
            long[] phases) {
        int metaFloats = repacked.metaStripeFloats();
        int qBytes = repacked.qStripeBytes();

        long t = phases != null ? System.nanoTime() : 0L;
        floatView.get(repacked.tileMetaOffset(tile) >>> 2, metaScratch, 0, metaFloats);
        if (phases != null) phases[0] += System.nanoTime() - t;

        t = phases != null ? System.nanoTime() : 0L;
        data.get(repacked.tileQOffset(tile), qScratch, 0, qBytes);
        if (phases != null) phases[1] += System.nanoTime() - t;

        long computeStart = phases != null ? System.nanoTime() : 0L;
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
                int metaBase = metaBlock + group * (KAIQ4K8x8RepackedMatrix.META_GROUP_BYTES / Float.BYTES);
                FloatVector ds0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase);
                FloatVector dm0 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 8);
                FloatVector ds1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 16);
                FloatVector dm1 = FloatVector.fromArray(FloatVector.SPECIES_256, metaScratch, metaBase + 24);

                int qBase = qBlock + group * KAIQ4K8x8RepackedMatrix.Q_GROUP_BYTES;
                int a0 = actBase + sub0 * 32;
                int a1 = actBase + sub1 * 32;
                IntVector lowDot = IV_ZERO;
                IntVector highDot = IV_ZERO;

                for (int phase = 0; phase < 4; phase++) {
                    int phaseStart = phase * 8;
                    ShortVector lowShort = SV_ZERO;
                    ShortVector highShort = SV_ZERO;
                    for (int i = phaseStart; i < phaseStart + 8; i += 4) {
                        ByteVector packed = ByteVector.fromArray(ByteVector.SPECIES_256, qScratch,
                                qBase + i * KAIQ4K8x8RepackedMatrix.TILE_ROWS);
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
        if (phases != null) phases[2] += System.nanoTime() - computeStart;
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

    static void resetStats() {
        WORKER_CALLS.reset();
        WORKER_NANOS.reset();
        TILE_CALLS.reset();
        FUSED_TILE_PAIRS.reset();
        SINGLE_TILES.reset();
        Q8_PAIR_BUILDS.reset();
        Q8_BLOCK_EXPANSIONS.reset();
        ROWS.reset();
        COMPUTED_TILE_ROWS.reset();
        Q_VECTOR_LOADS.reset();
        META_VECTOR_LOADS.reset();
        Q_BULK_COPIES.reset();
        Q_BULK_BYTES.reset();
        META_BULK_COPIES.reset();
        META_BULK_BYTES.reset();
        Q_BULK_NANOS.reset();
        META_BULK_NANOS.reset();
        DOT_SCALE_NANOS.reset();
        OUTPUT_STORE_NANOS.reset();
        Q8_PREP_CALLS.reset();
        Q8_PREP_NANOS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long workerCalls() { return WORKER_CALLS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
    static long tileCalls() { return TILE_CALLS.sum(); }
    static long fusedTilePairs() { return FUSED_TILE_PAIRS.sum(); }
    static long singleTiles() { return SINGLE_TILES.sum(); }
    static long q8PairBuilds() { return Q8_PAIR_BUILDS.sum(); }
    static long q8BlockExpansions() { return Q8_BLOCK_EXPANSIONS.sum(); }
    static int q8SharedBlockBytes() { return KAIQ4_KCodec.BLOCK_ELEMENTS * 8 * Short.BYTES; }
    static long rows() { return ROWS.sum(); }
    static long computedTileRows() { return COMPUTED_TILE_ROWS.sum(); }
    static long qVectorLoads() { return Q_VECTOR_LOADS.sum(); }
    static long metaVectorLoads() { return META_VECTOR_LOADS.sum(); }
    static int qVectorBits() { return 256; }
    static long qBulkCopies() { return Q_BULK_COPIES.sum(); }
    static long qBulkBytes() { return Q_BULK_BYTES.sum(); }
    static long metaBulkCopies() { return META_BULK_COPIES.sum(); }
    static long metaBulkBytes() { return META_BULK_BYTES.sum(); }
    static long qBulkNanos() { return Q_BULK_NANOS.sum(); }
    static long metaBulkNanos() { return META_BULK_NANOS.sum(); }
    static long dotScaleNanos() { return DOT_SCALE_NANOS.sum(); }
    static long outputStoreNanos() { return OUTPUT_STORE_NANOS.sum(); }
    static long q8PrepCalls() { return Q8_PREP_CALLS.sum(); }
    static long q8PrepNanos() { return Q8_PREP_NANOS.sum(); }
    static long qLongLoads() { return 0L; }
    static long metaScalarLoads() { return 0L; }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
    static boolean phaseProfileEnabled() { return PHASE_PROFILE; }

    private static final class Scratch {
        private float[] meta = new float[0];
        private byte[] q = new byte[0];
        private short[] q8Expanded = new short[KAIQ4_KCodec.BLOCK_ELEMENTS * 8];

        float[] meta(int required) {
            if (meta.length < required) meta = new float[required];
            return meta;
        }

        byte[] q(int required) {
            if (q.length < required) q = new byte[required];
            return q;
        }

        short[] q8Expanded() { return q8Expanded; }
    }
}
