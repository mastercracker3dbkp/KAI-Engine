package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 recovery clone of the exact V6.32.0 Q6_K decode kernel using the Java-friendly F32 activation path.
 * Packed ql/qh bytes are loaded directly from the GGUF MemorySegment, rebuilt
 * as signed six-bit lanes, cast to FloatVector and accumulated with FMA across
 * the complete row. No Q8 activation, Unsafe, JNI/JNA or native Linker.
 */
final class KAIQ6KMemorySegmentF32RowV6213Kernel {
    private static final int BITS = 256;
    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_256;
    private static final VectorSpecies<Byte> B128 = ByteVector.SPECIES_128;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LE_LONG =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder PACKED_VECTOR_LOADS = new LongAdder();
    private static final LongAdder F32_VECTOR_LOADS = new LongAdder();
    private static final LongAdder FMA_CHAINS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ6KMemorySegmentF32RowV6213Kernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() == BITS;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() != BITS) {
            return "REQUIRES_256_BIT_VECTOR_GOT_" + KAIQ4KVectorApiKernel.vectorBits();
        }
        return "READY_JAVA25_MEMORYSEGMENT_Q6K_F32_ROW_FLOATVECTOR";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) throw new IllegalStateException("Q6_K MS/F32 row unavailable: " + status());
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q6_K MS/F32 row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (source == null || vector == null || vector.length != cols
                || cols <= 0 || cols % KAIQ6_KCodec.BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q6_K MS/F32 row shape mismatch");
        }
        int rowBytes = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rowBytes);
        FloatVector acc0 = FloatVector.zero(F32);
        FloatVector acc1 = FloatVector.zero(F32);
        int blocks = cols / KAIQ6_KCodec.BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            long off = rowBase + (long) blk * KAIQ6_KCodec.BLOCK_BYTES;
            long ql = off;
            long qh = off + 128L;
            long scales0 = source.get(LE_LONG, off + 192L);
            long scales1 = source.get(LE_LONG, off + 200L);
            float d = Float.float16ToFloat(source.get(LE_SHORT, off + 208L));
            int vectorBase = blk * KAIQ6_KCodec.BLOCK_ELEMENTS;

            for (int half = 0; half < 2; half++) {
                long qlBase = ql + (long) half * 64L;
                long qhBase = qh + (long) half * 32L;
                int base = vectorBase + half * 128;

                for (int chunk = 0; chunk < 2; chunk++) {
                    ByteVector qlA = ByteVector.fromMemorySegment(
                            B128, source, qlBase + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector qlB = ByteVector.fromMemorySegment(
                            B128, source, qlBase + 32L + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector qhV = ByteVector.fromMemorySegment(
                            B128, source, qhBase + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);

                    ByteVector q0 = qlA.and((byte) 0x0f)
                            .or(qhV.and((byte) 0x03).lanewise(VectorOperators.LSHL, 4))
                            .sub((byte) 32);
                    ByteVector q1 = qlB.and((byte) 0x0f)
                            .or(qhV.lanewise(VectorOperators.LSHR, 2).and((byte) 0x03)
                                    .lanewise(VectorOperators.LSHL, 4))
                            .sub((byte) 32);
                    ByteVector q2 = qlA.lanewise(VectorOperators.LSHR, 4)
                            .or(qhV.lanewise(VectorOperators.LSHR, 4).and((byte) 0x03)
                                    .lanewise(VectorOperators.LSHL, 4))
                            .sub((byte) 32);
                    ByteVector q3 = qlB.lanewise(VectorOperators.LSHR, 4)
                            .or(qhV.lanewise(VectorOperators.LSHR, 6).and((byte) 0x03)
                                    .lanewise(VectorOperators.LSHL, 4))
                            .sub((byte) 32);

                    long scaleWord = half == 0 ? scales0 : scales1;
                    float ds0 = d * signedScaleByte(scaleWord, chunk);
                    float ds1 = d * signedScaleByte(scaleWord, 2 + chunk);
                    float ds2 = d * signedScaleByte(scaleWord, 4 + chunk);
                    float ds3 = d * signedScaleByte(scaleWord, 6 + chunk);
                    FloatVector d0 = FloatVector.broadcast(F32, ds0);
                    FloatVector d1 = FloatVector.broadcast(F32, ds1);
                    FloatVector d2 = FloatVector.broadcast(F32, ds2);
                    FloatVector d3 = FloatVector.broadcast(F32, ds3);

                    int idx0 = base + chunk * 16;
                    int idx1 = base + 32 + chunk * 16;
                    int idx2 = base + 64 + chunk * 16;
                    int idx3 = base + 96 + chunk * 16;

                    for (int part = 0; part < 2; part++) {
                        int laneOff = part * F32.length();
                        FloatVector q0f = q0.castShape(F32, part).reinterpretAsFloats();
                        FloatVector q1f = q1.castShape(F32, part).reinterpretAsFloats();
                        FloatVector q2f = q2.castShape(F32, part).reinterpretAsFloats();
                        FloatVector q3f = q3.castShape(F32, part).reinterpretAsFloats();
                        acc0 = q0f.mul(d0).fma(FloatVector.fromArray(F32, vector, idx0 + laneOff), acc0);
                        acc1 = q1f.mul(d1).fma(FloatVector.fromArray(F32, vector, idx1 + laneOff), acc1);
                        acc0 = q2f.mul(d2).fma(FloatVector.fromArray(F32, vector, idx2 + laneOff), acc0);
                        acc1 = q3f.mul(d3).fma(FloatVector.fromArray(F32, vector, idx3 + laneOff), acc1);
                    }
                }
            }
        }

        PACKED_VECTOR_LOADS.add(blocks * 12L);
        F32_VECTOR_LOADS.add(blocks * 16L);
        FMA_CHAINS.add(blocks * 16L);
        HORIZONTAL_REDUCTIONS.increment();
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    private static byte signedScaleByte(long packed, int index) {
        return (byte) (packed >>> (index << 3));
    }

    static void resetStats() {
        ROW_CALLS.reset(); PACKED_VECTOR_LOADS.reset(); F32_VECTOR_LOADS.reset();
        FMA_CHAINS.reset(); HORIZONTAL_REDUCTIONS.reset();
    }
    static long rowCalls() { return ROW_CALLS.sum(); }
    static long packedVectorLoads() { return PACKED_VECTOR_LOADS.sum(); }
    static long f32VectorLoads() { return F32_VECTOR_LOADS.sum(); }
    static long fmaChains() { return FMA_CHAINS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
}
