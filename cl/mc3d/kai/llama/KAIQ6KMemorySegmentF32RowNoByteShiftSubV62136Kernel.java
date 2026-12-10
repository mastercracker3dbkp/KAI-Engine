package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 diagnostic-only Q6_K reconstruction variant.
 *
 * <p>The production Q6 kernel remains untouched.  This class keeps the exact
 * three ByteVector.fromMemorySegment loads used by production, but moves the
 * six-bit reconstruction shifts out of ByteVector into 64-bit lanes and
 * replaces the ByteVector subtraction by an exact six-bit sign-extension bit
 * transform.  The purpose is to isolate the allocation cost attributed by JFR
 * to ByteVector lanewiseShift/sub intermediates without changing Q6_K math.</p>
 */
final class KAIQ6KMemorySegmentF32RowNoByteShiftSubV62136Kernel {
    private static final int BITS = 256;
    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_256;
    private static final VectorSpecies<Byte> B128 = ByteVector.SPECIES_128;

    // Two 64-bit lanes exactly cover one B128 vector.  Bitwise operations use
    // repeated per-byte masks so shifts never mix useful bits between bytes.
    private static final long BYTE_NIBBLE_MASK = 0x0f0f0f0f0f0f0f0fL;
    private static final long BYTE_TWO_BIT_MASK = 0x0303030303030303L;
    private static final long BYTE_CENTER_BIT = 0x2020202020202020L;

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LE_LONG =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private KAIQ6KMemorySegmentF32RowNoByteShiftSubV62136Kernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() == BITS;
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q6_K V6.32.0 diagnostic variant unavailable");
        }
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow
                || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q6_K V6.32.0 row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (source == null || vector == null || vector.length != cols
                || cols <= 0 || cols % KAIQ6_KCodec.BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q6_K V6.32.0 row shape mismatch");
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
                    // Preserve the same three direct B128 MemorySegment loads as
                    // the production control.  Only reconstruction differs.
                    ByteVector qlA = ByteVector.fromMemorySegment(
                            B128, source, qlBase + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector qlB = ByteVector.fromMemorySegment(
                            B128, source, qlBase + 32L + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector qhV = ByteVector.fromMemorySegment(
                            B128, source, qhBase + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);

                    LongVector a = qlA.reinterpretAsLongs();
                    LongVector b = qlB.reinterpretAsLongs();
                    LongVector h = qhV.reinterpretAsLongs();

                    LongVector h0 = h.and(BYTE_TWO_BIT_MASK).lanewise(VectorOperators.LSHL, 4);
                    LongVector h1 = h.lanewise(VectorOperators.LSHR, 2)
                            .and(BYTE_TWO_BIT_MASK).lanewise(VectorOperators.LSHL, 4);
                    LongVector h2 = h.lanewise(VectorOperators.LSHR, 4)
                            .and(BYTE_TWO_BIT_MASK).lanewise(VectorOperators.LSHL, 4);
                    LongVector h3 = h.lanewise(VectorOperators.LSHR, 6)
                            .and(BYTE_TWO_BIT_MASK).lanewise(VectorOperators.LSHL, 4);

                    LongVector u0 = a.and(BYTE_NIBBLE_MASK).or(h0);
                    LongVector u1 = b.and(BYTE_NIBBLE_MASK).or(h1);
                    LongVector u2 = a.lanewise(VectorOperators.LSHR, 4)
                            .and(BYTE_NIBBLE_MASK).or(h2);
                    LongVector u3 = b.lanewise(VectorOperators.LSHR, 4)
                            .and(BYTE_NIBBLE_MASK).or(h3);

                    // Exact q-32 mapping without ByteVector.sub: toggle six-bit
                    // sign bit, then replicate it into byte bits 6 and 7.
                    ByteVector q0 = signExtendCentered6(u0).reinterpretAsBytes();
                    ByteVector q1 = signExtendCentered6(u1).reinterpretAsBytes();
                    ByteVector q2 = signExtendCentered6(u2).reinterpretAsBytes();
                    ByteVector q3 = signExtendCentered6(u3).reinterpretAsBytes();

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

        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    private static LongVector signExtendCentered6(LongVector unsigned6) {
        LongVector toggled = unsigned6.lanewise(VectorOperators.XOR, BYTE_CENTER_BIT);
        LongVector sign = toggled.and(BYTE_CENTER_BIT);
        return toggled.or(sign.lanewise(VectorOperators.LSHL, 1))
                .or(sign.lanewise(VectorOperators.LSHL, 2));
    }

    private static byte signedScaleByte(long packed, int index) {
        return (byte) (packed >>> (index << 3));
    }
}
