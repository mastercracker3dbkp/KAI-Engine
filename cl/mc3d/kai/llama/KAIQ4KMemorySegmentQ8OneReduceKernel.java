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
 * V6.32.0 Java-25 MemorySegment Q4_K x Q8_K one-reduction candidate.
 *
 * This keeps the certified V6.32.0 integer-dot mathematics but removes the
 * scalar ByteBuffer.getLong()+LongVector.withLane()+reinterpretAsBytes weight
 * load sequence from the hot loop. Q4_K packed bytes are loaded directly from
 * the model-backed MemorySegment with ByteVector.fromMemorySegment().
 *
 * The Q8_K activation is also exposed as a heap MemorySegment so both packed
 * operands enter Vector API without JNI/JNA/Linker/native code. Metadata is
 * read with standard java.lang.foreign ValueLayout accessors.
 */
final class KAIQ4KMemorySegmentQ8OneReduceKernel {
    private static final int BITS = 256;
    private static final int BYTE_LANES = ByteVector.SPECIES_256.length();
    private static final int SHORT_PARTS = 2;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder Q4_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q8_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder INTEGER_PRODUCTS = new LongAdder();
    private static final LongAdder SCALED_VECTOR_ACCUMULATIONS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4KMemorySegmentQ8OneReduceKernel() { }

    static boolean available() {
        return KAIQ4KVectorQ8OneReduceKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorQ8OneReduceKernel.available()) {
            return "BASE_Q4_Q8_1RED_UNAVAILABLE:" + KAIQ4KVectorQ8OneReduceKernel.status();
        }
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_MEMORYSEGMENT_Q4K_Q8K_AVX2_1RED";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        KAIQ8_KActivation activation, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K MemorySegment Q8 1RED unavailable: " + status());
        }
        if (source == null || fromRow < 0 || toRow < fromRow
                || output == null || output.length < toRow
                || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("invalid MemorySegment Q4_K/Q8_K 1RED row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, activation);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(MemorySegment source, int row, int cols, KAIQ8_KActivation activation) {
        if (source == null || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q4_K MemorySegment/Q8_K activation shape mismatch");
        }
        MemorySegment q8 = activation.quantsSegment();
        float[] d8s = activation.scales();
        int[] sums32 = activation.sums32();
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rb);
        float total = 0.0f;

        for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
            long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
            float d = Float.float16ToFloat(source.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2));
            float d8 = d8s[blk];
            long scales = off + 4;
            long qs = off + 16;
            int actBase = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;
            int sumBase = blk * 8;

            IntVector scaledBlockDot = IntVector.zero(IntVector.SPECIES_256);
            int minCorrection = 0;

            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                long qbase = qs + (long) group * BYTE_LANES;
                long a0 = actBase + (long) sub0 * 32L;
                long a1 = actBase + (long) sub1 * 32L;

                // One 32-byte vector load replaces four scalar getLong loads,
                // four withLane updates and the LongVector->ByteVector reinterpret.
                ByteVector packed = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, source, qbase, ByteOrder.LITTLE_ENDIAN);
                ByteVector lowBytes = packed.and((byte) 0x0f);
                ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                ByteVector lowActBytes = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, q8, a0, ByteOrder.LITTLE_ENDIAN);
                ByteVector highActBytes = ByteVector.fromMemorySegment(
                        ByteVector.SPECIES_256, q8, a1, ByteOrder.LITTLE_ENDIAN);

                IntVector lowDot = IntVector.zero(IntVector.SPECIES_256);
                IntVector highDot = IntVector.zero(IntVector.SPECIES_256);
                for (int part = 0; part < SHORT_PARTS; part++) {
                    ShortVector lowQ = (ShortVector) lowBytes.convertShape(
                            VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                    ShortVector highQ = (ShortVector) highBytes.convertShape(
                            VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                    ShortVector lowAct = (ShortVector) lowActBytes.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector highAct = (ShortVector) highActBytes.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector lowProduct = lowQ.mul(lowAct);
                    ShortVector highProduct = highQ.mul(highAct);
                    lowDot = lowDot
                            .add((IntVector) lowProduct.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 0))
                            .add((IntVector) lowProduct.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 1));
                    highDot = highDot
                            .add((IntVector) highProduct.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 0))
                            .add((IntVector) highProduct.convertShape(
                                    VectorOperators.S2I, IntVector.SPECIES_256, 1));
                }

                int sc0 = scale(source, scales, sub0);
                int mn0 = min(source, scales, sub0);
                int sc1 = scale(source, scales, sub1);
                int mn1 = min(source, scales, sub1);

                scaledBlockDot = scaledBlockDot
                        .add(lowDot.mul(sc0))
                        .add(highDot.mul(sc1));
                minCorrection += mn0 * sums32[sumBase + sub0]
                        + mn1 * sums32[sumBase + sub1];
            }

            int scaledDot = scaledBlockDot.reduceLanes(VectorOperators.ADD);
            total += d8 * (d * scaledDot - dmin * minCorrection);
        }

        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        Q4_SEGMENT_VECTOR_LOADS.add(blocks * 4L);
        Q8_SEGMENT_VECTOR_LOADS.add(blocks * 8L);
        INTEGER_PRODUCTS.add(blocks * 16L);
        SCALED_VECTOR_ACCUMULATIONS.add(blocks * 8L);
        HORIZONTAL_REDUCTIONS.add(blocks);
        return total;
    }

    private static int scale(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(BYTE, s + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(BYTE, s + 8L + j) & 0xff;
        int lo = source.get(BYTE, s + j) & 0xff;
        return (md & 0x0f) | ((lo >> 2) & 0x30);
    }

    private static int min(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(BYTE, s + 4L + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(BYTE, s + 8L + j) & 0xff;
        int m = source.get(BYTE, s + 4L + j) & 0xff;
        return ((md >> 4) & 0x0f) | ((m >> 2) & 0x30);
    }

    static void resetStats() {
        ROW_CALLS.reset();
        Q4_SEGMENT_VECTOR_LOADS.reset();
        Q8_SEGMENT_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset();
        SCALED_VECTOR_ACCUMULATIONS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long rowCalls() { return ROW_CALLS.sum(); }
    static long q4SegmentVectorLoads() { return Q4_SEGMENT_VECTOR_LOADS.sum(); }
    static long q8SegmentVectorLoads() { return Q8_SEGMENT_VECTOR_LOADS.sum(); }
    static long integerProducts() { return INTEGER_PRODUCTS.sum(); }
    static long scaledVectorAccumulations() { return SCALED_VECTOR_ACCUMULATIONS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
}
