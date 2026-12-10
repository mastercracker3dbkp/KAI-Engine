package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Java-25 MemorySegment Q6_K x Q8_K one-reduction candidate.
 *
 * This preserves the certified V6.32.0 Q6_K/Q8_K integer-dot mathematics but
 * removes ByteBuffer.getLong()+LongVector.withLane()+reinterpretAsBytes from
 * the hot path. The original GGUF Q6_K bytes and the shared Q8_K activation
 * are consumed directly by ByteVector.fromMemorySegment().
 *
 * Pure Java only: no Linker, JNI, JNA, native library or external backend.
 */
final class KAIQ6KMemorySegmentQ8OneReduceKernel {
    private static final int BITS = 256;
    private static final int GROUPS = 8;
    private static final int SHORT_PARTS = 2;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder Q6_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q8_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder INTEGER_PRODUCTS = new LongAdder();
    private static final LongAdder SCALED_VECTOR_ACCUMULATIONS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ6KMemorySegmentQ8OneReduceKernel() { }

    static boolean available() {
        return KAIQ6KVectorQ8OneReduceKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ6KVectorQ8OneReduceKernel.available()) {
            return "BASE_Q6_Q8_1RED_UNAVAILABLE:" + KAIQ6KVectorQ8OneReduceKernel.status();
        }
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_MEMORYSEGMENT_Q6K_Q8K_AVX2_1RED";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        KAIQ8_KActivation activation, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q6_K MemorySegment Q8 1RED unavailable: " + status());
        }
        if (source == null || fromRow < 0 || toRow < fromRow
                || output == null || output.length < toRow
                || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("invalid MemorySegment Q6_K/Q8_K 1RED row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, activation);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(MemorySegment source, int row, int cols, KAIQ8_KActivation activation) {
        if (source == null || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q6_K MemorySegment/Q8_K activation shape mismatch");
        }
        MemorySegment q8 = activation.quantsSegment();
        float[] d8s = activation.scales();
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rb);
        float total = 0.0f;

        for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
            long off = rowBase + (long) blk * KAIQ6_KCodec.BLOCK_BYTES;
            long ql = off;
            long qh = off + 128L;
            long scales = off + 192L;
            float d6 = Float.float16ToFloat(source.get(LE_SHORT, off + 208L));
            float d8 = d8s[blk];
            long actBase = (long) blk * KAIQ6_KCodec.BLOCK_ELEMENTS;
            IntVector scaledBlockDot = IntVector.zero(IntVector.SPECIES_256);

            for (int g = 0; g < GROUPS; g++) {
                long qlBase = ql + (long) (g >>> 2) * 64L + (long) (g & 1) * 32L;
                long qhBase = qh + (long) (g >>> 2) * 32L;
                int lowShift = (g & 3) >= 2 ? 4 : 0;
                int highShift = (g & 3) << 1;
                long act = actBase + ((long) g << 5);

                ByteVector qlBytes = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, source, qlBase, ByteOrder.LITTLE_ENDIAN);
                ByteVector qhBytes = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, source, qhBase, ByteOrder.LITTLE_ENDIAN);
                ByteVector low = lowShift == 0
                        ? qlBytes.and((byte) 0x0f)
                        : qlBytes.lanewise(VectorOperators.LSHR, lowShift).and((byte) 0x0f);
                ByteVector high = qhBytes.lanewise(VectorOperators.LSHR, highShift)
                        .and((byte) 0x03)
                        .lanewise(VectorOperators.LSHL, 4);
                ByteVector q6 = low.or(high).sub((byte) 32);
                ByteVector actBytes = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, q8, act, ByteOrder.LITTLE_ENDIAN);

                for (int part = 0; part < SHORT_PARTS; part++) {
                    ShortVector q6s = (ShortVector) q6.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector acts = (ShortVector) actBytes.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector product = q6s.mul(acts);
                    int scale = source.get(BYTE, scales + (long) (g << 1) + part);
                    scaledBlockDot = scaledBlockDot
                            .add(((IntVector) product.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 0)).mul(scale))
                            .add(((IntVector) product.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 1)).mul(scale));
                }
            }

            int scaledDot = scaledBlockDot.reduceLanes(VectorOperators.ADD);
            total += (d6 * d8) * scaledDot;
        }

        long blocks = cols / KAIQ6_KCodec.BLOCK_ELEMENTS;
        Q6_SEGMENT_VECTOR_LOADS.add(blocks * 16L);
        Q8_SEGMENT_VECTOR_LOADS.add(blocks * 8L);
        INTEGER_PRODUCTS.add(blocks * 16L);
        SCALED_VECTOR_ACCUMULATIONS.add(blocks * 32L);
        HORIZONTAL_REDUCTIONS.add(blocks);
        return total;
    }

    static void resetStats() {
        ROW_CALLS.reset();
        Q6_SEGMENT_VECTOR_LOADS.reset();
        Q8_SEGMENT_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset();
        SCALED_VECTOR_ACCUMULATIONS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long rowCalls() { return ROW_CALLS.sum(); }
    static long q6SegmentVectorLoads() { return Q6_SEGMENT_VECTOR_LOADS.sum(); }
    static long q8SegmentVectorLoads() { return Q8_SEGMENT_VECTOR_LOADS.sum(); }
    static long integerProducts() { return INTEGER_PRODUCTS.sum(); }
    static long scaledVectorAccumulations() { return SCALED_VECTOR_ACCUMULATIONS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
}
