package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 diagnostic-only Q6_K A/B challenger.
 *
 * <p>Mathematics and GGUF layout are identical to
 * {@link KAIQ6KMemorySegmentF32RowKernel}. The deliberate IR-shape change is
 * limited to the suspected Vector API allocation sites: signed Q6 bytes use
 * B2F convertShape instead of castShape+reinterpretAsFloats, and the four
 * explicit FloatVector scale broadcasts are replaced by scalar mul overloads.
 * The production selector never references this class.</p>
 */
final class KAIQ6KMemorySegmentF32RowB2FV62119Kernel {
    private static final int BITS = 256;
    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_256;
    private static final VectorSpecies<Byte> B128 = ByteVector.SPECIES_128;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LE_LONG =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private KAIQ6KMemorySegmentF32RowB2FV62119Kernel() { }

    static boolean available() {
        return KAIQ6KMemorySegmentF32RowKernel.available();
    }

    static String status() {
        return available()
                ? "READY_JAVA25_MEMORYSEGMENT_Q6K_F32_ROW_B2F_SCALAR_SCALE_V62119"
                : KAIQ6KMemorySegmentF32RowKernel.status();
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q6_K V62119 B2F diagnostic unavailable: " + status());
        }
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q6_K V62119 B2F range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (source == null || vector == null || vector.length != cols
                || cols <= 0 || cols % KAIQ6_KCodec.BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q6_K V62119 B2F row shape mismatch");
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

                    int idx0 = base + chunk * 16;
                    int idx1 = base + 32 + chunk * 16;
                    int idx2 = base + 64 + chunk * 16;
                    int idx3 = base + 96 + chunk * 16;

                    for (int part = 0; part < 2; part++) {
                        int laneOff = part * F32.length();
                        acc0 = ((FloatVector) q0.convertShape(VectorOperators.B2F, F32, part))
                                .mul(ds0)
                                .fma(FloatVector.fromArray(F32, vector, idx0 + laneOff), acc0);
                        acc1 = ((FloatVector) q1.convertShape(VectorOperators.B2F, F32, part))
                                .mul(ds1)
                                .fma(FloatVector.fromArray(F32, vector, idx1 + laneOff), acc1);
                        acc0 = ((FloatVector) q2.convertShape(VectorOperators.B2F, F32, part))
                                .mul(ds2)
                                .fma(FloatVector.fromArray(F32, vector, idx2 + laneOff), acc0);
                        acc1 = ((FloatVector) q3.convertShape(VectorOperators.B2F, F32, part))
                                .mul(ds3)
                                .fma(FloatVector.fromArray(F32, vector, idx3 + laneOff), acc1);
                    }
                }
            }
        }
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    private static byte signedScaleByte(long packed, int index) {
        return (byte) (packed >>> (index << 3));
    }
}
