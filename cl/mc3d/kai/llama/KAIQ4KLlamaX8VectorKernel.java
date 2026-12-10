package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.AtomicLong;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 eight-output Q4_Kx8 x Q8_K GEMV following llama.cpp b8873's
 * ggml_gemv_q4_K_8x8_q8_K AVX2 execution topology.
 *
 * The 256-bit vector lanes represent eight output rows, not eight input values.
 * Four adjacent Q4 positions are fetched as one direct 256-bit ByteVector
 * from the repacked MemorySegment, split into low/high nibbles, and
 * accumulated against Q8_K activation scalars.  One Q8_K activation is shared
 * by all eight outputs.
 */
final class KAIQ4KLlamaX8VectorKernel {
    private static final int LANES = 8;
    private static final ThreadLocal<float[]> OUTPUT_SCRATCH =
            ThreadLocal.withInitial(() -> new float[LANES]);

    private static final AtomicLong TILE_CALLS = new AtomicLong();
    private static final AtomicLong ROWS = new AtomicLong();
    private static final AtomicLong Q_LONG_LOADS = new AtomicLong();
    private static final AtomicLong Q_VECTOR_LOADS = new AtomicLong();
    private static final AtomicLong INTEGER_PRODUCTS = new AtomicLong();
    private static final AtomicLong OUTPUT_VECTOR_ACCUMULATIONS = new AtomicLong();
    private static final AtomicLong WORKER_CALLS = new AtomicLong();
    private static final AtomicLong WORKER_NANOS = new AtomicLong();

    private KAIQ4KLlamaX8VectorKernel() { }

    static boolean available() { return KAIQ4KLlamaX8RepackedMatrix.globallyEligible(); }

    static KAIQ8_KActivation quantizeActivation(float[] vector) {
        return KAIQ4_KCodec.quantizeActivation(vector);
    }

    static void dotRows(
            KAIQ4KLlamaX8RepackedMatrix matrix,
            int fromRow, int toRow,
            KAIQ8_KActivation q8,
            float[] output) {
        if (matrix == null || q8 == null || output == null) {
            throw new NullPointerException("llama Q4_Kx8 arguments");
        }
        if (fromRow < 0 || toRow < fromRow || toRow > matrix.rows()
                || output.length < matrix.rows() || q8.elements() != matrix.cols()) {
            throw new IllegalArgumentException("invalid llama Q4_Kx8 row range/shape");
        }
        if (fromRow == toRow) return;
        long start = System.nanoTime();
        int firstTile = fromRow / LANES;
        int lastTile = (toRow - 1) / LANES;
        int tileCount = 0;
        long rowsStored = 0L;
        MemorySegment qData = matrix.quantsSegment();
        for (int tile = firstTile; tile <= lastTile; tile++) {
            int tileRow = tile * LANES;
            int from = Math.max(fromRow, tileRow);
            int to = Math.min(toRow, tileRow + matrix.validRowsInTile(tile));
            dotTile(matrix, tile, q8, output, from, to, qData);
            tileCount++;
            rowsStored += Math.max(0, to - from);
        }
        recordWork(matrix.blocks(), tileCount, rowsStored, System.nanoTime() - start);
    }

    static void dotTiles(
            KAIQ4KLlamaX8RepackedMatrix matrix,
            int fromTile, int toTile,
            KAIQ8_KActivation q8,
            float[] output) {
        if (fromTile < 0 || toTile < fromTile || toTile > matrix.tiles()) {
            throw new IllegalArgumentException("invalid llama Q4_Kx8 tile range");
        }
        if (fromTile == toTile) return;
        long start = System.nanoTime();
        MemorySegment qData = matrix.quantsSegment();
        long rowsStored = 0L;
        for (int tile = fromTile; tile < toTile; tile++) {
            int from = tile * LANES;
            int to = Math.min(matrix.rows(), (tile + 1) * LANES);
            dotTile(matrix, tile, q8, output, from, to, qData);
            rowsStored += to - from;
        }
        recordWork(matrix.blocks(), toTile - fromTile, rowsStored, System.nanoTime() - start);
    }

    private static void recordWork(int blocks, int tiles, long rows, long nanos) {
        if (tiles <= 0) return;
        long tileBlocks = Math.multiplyExact((long) tiles, blocks);
        TILE_CALLS.addAndGet(tiles);
        ROWS.addAndGet(rows);
        Q_LONG_LOADS.addAndGet(0L);                     // V6.32.0: staging eliminated
        Q_VECTOR_LOADS.addAndGet(tileBlocks * 32L);     // 4 groups * 8 direct 256-bit loads
        INTEGER_PRODUCTS.addAndGet(tileBlocks * 2048L); // 256 inputs * 8 outputs
        OUTPUT_VECTOR_ACCUMULATIONS.addAndGet(tileBlocks * 16L);
        WORKER_CALLS.incrementAndGet();
        WORKER_NANOS.addAndGet(nanos);
    }

    private static void dotTile(
            KAIQ4KLlamaX8RepackedMatrix matrix,
            int tile,
            KAIQ8_KActivation q8,
            float[] output,
            int storeFrom,
            int storeTo,
            MemorySegment qData) {
        FloatVector total = FloatVector.zero(FloatVector.SPECIES_256);
        float[] ds = matrix.d();
        float[] dm = matrix.dmin();
        byte[] scales = matrix.scales();
        byte[] mins = matrix.mins();
        byte[] aq = q8.quants();

        for (int block = 0; block < matrix.blocks(); block++) {
            int tb = matrix.tileBlock(tile, block);
            int laneBase = matrix.laneMetadataBase(tb);
            FloatVector d = FloatVector.fromArray(FloatVector.SPECIES_256, ds, laneBase);
            FloatVector dmin = FloatVector.fromArray(FloatVector.SPECIES_256, dm, laneBase);
            float q8d = q8.scale(block);
            int activationBlock = block * KAIQ4_KCodec.BLOCK_ELEMENTS;
            int qBlock = matrix.qBlockBase(tb);
            FloatVector rowD = d.mul(q8d);
            FloatVector rowDmin = dmin.mul(q8d);

            for (int group = 0; group < KAIQ4KLlamaX8RepackedMatrix.GROUPS; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                IntVector dot0 = IntVector.zero(IntVector.SPECIES_256);
                IntVector dot1 = IntVector.zero(IntVector.SPECIES_256);
                int qGroup = qBlock + group * 32 * LANES;
                int a0 = activationBlock + sub0 * 32;
                int a1 = activationBlock + sub1 * 32;

                for (int pos = 0; pos < 32; pos += 4) {
                    long qPos = (long) qGroup + (long) pos * LANES;
                    // V6.32.0: exactly one 32-byte load for four positions x
                    // eight output lanes. No scalar getLongs, scratch array, or
                    // LongVector assembly remains in the hot loop.
                    ByteVector packed = ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_256, qData, qPos, ByteOrder.nativeOrder());
                    for (int part = 0; part < 4; part++) {
                        IntVector packedInts = (IntVector) packed.convertShape(
                                VectorOperators.B2I, IntVector.SPECIES_256, part);
                        packedInts = packedInts.and(0xff);
                        IntVector low = packedInts.and(0x0f);
                        IntVector high = packedInts.lanewise(VectorOperators.LSHR, 4);
                        dot0 = dot0.add(low.mul((int) aq[a0 + pos + part]));
                        dot1 = dot1.add(high.mul((int) aq[a1 + pos + part]));
                    }
                }

                IntVector s0i = unsigned8Vector(scales,
                        matrix.subMetadataBase(tb, sub0));
                IntVector s1i = unsigned8Vector(scales,
                        matrix.subMetadataBase(tb, sub1));
                IntVector m0i = unsigned8Vector(mins,
                        matrix.subMetadataBase(tb, sub0));
                IntVector m1i = unsigned8Vector(mins,
                        matrix.subMetadataBase(tb, sub1));
                FloatVector s0 = intToFloat(s0i);
                FloatVector s1 = intToFloat(s1i);
                FloatVector m0 = intToFloat(m0i);
                FloatVector m1 = intToFloat(m1i);
                total = total.add(intToFloat(dot0).mul(s0).mul(rowD));
                total = total.add(intToFloat(dot1).mul(s1).mul(rowD));
                total = total.sub(m0.mul(rowDmin).mul(q8.sum32(block, sub0)));
                total = total.sub(m1.mul(rowDmin).mul(q8.sum32(block, sub1)));
            }
        }

        float[] tmp = OUTPUT_SCRATCH.get();
        total.intoArray(tmp, 0);
        int tileRow = tile * LANES;
        int from = Math.max(storeFrom, tileRow);
        int to = Math.min(storeTo, tileRow + matrix.validRowsInTile(tile));
        for (int row = from; row < to; row++) output[row] = tmp[row - tileRow];
    }

    private static IntVector unsigned8Vector(byte[] source, int offset) {
        ByteVector bytes = ByteVector.fromArray(ByteVector.SPECIES_64, source, offset);
        return ((IntVector) bytes.convertShape(
                VectorOperators.B2I, IntVector.SPECIES_256, 0)).and(0xff);
    }

    private static FloatVector intToFloat(IntVector ints) {
        return (FloatVector) ints.convertShape(
                VectorOperators.I2F, FloatVector.SPECIES_256, 0);
    }

    static void resetStats() {
        TILE_CALLS.set(0L); ROWS.set(0L); Q_LONG_LOADS.set(0L);
        Q_VECTOR_LOADS.set(0L); INTEGER_PRODUCTS.set(0L);
        OUTPUT_VECTOR_ACCUMULATIONS.set(0L); WORKER_CALLS.set(0L);
        WORKER_NANOS.set(0L);
    }
    static long tileCalls() { return TILE_CALLS.get(); }
    static long rows() { return ROWS.get(); }
    static long qLongLoads() { return Q_LONG_LOADS.get(); }
    static long qVectorLoads() { return Q_VECTOR_LOADS.get(); }
    static long integerProducts() { return INTEGER_PRODUCTS.get(); }
    static long outputVectorAccumulations() { return OUTPUT_VECTOR_ACCUMULATIONS.get(); }
    static long workerCalls() { return WORKER_CALLS.get(); }
    static long workerNanos() { return WORKER_NANOS.get(); }
}
