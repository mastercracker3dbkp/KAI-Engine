package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K decode challenger adapted for the operations Java Vector API
 * expresses efficiently: GGUF MemorySegment -> packed nibble ByteVector ->
 * FloatVector weights -> FMA against the original F32 activation.
 *
 * Unlike the Q8_K integer incumbent, no activation quantization or B2S/S2I
 * product tree is used. Two row-wide FloatVector accumulators are reduced once
 * after the complete row. No Unsafe/JDK internals/native code are used.
 */
final class KAIQ4KMemorySegmentF32RowKernel {
    private static final int BITS = 256;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LE_LONG =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt LE_INT =
            ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final jdk.incubator.vector.VectorSpecies<Float> F32 = FloatVector.SPECIES_256;
    private static final jdk.incubator.vector.VectorSpecies<Byte> B128 = ByteVector.SPECIES_128;

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder PACKED_VECTOR_LOADS = new LongAdder();
    private static final LongAdder F32_VECTOR_LOADS = new LongAdder();
    private static final LongAdder FMA_CHAINS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4KMemorySegmentF32RowKernel() { }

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
        return "READY_JAVA25_MEMORYSEGMENT_Q4K_F32_ROW_FLOATVECTOR";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) throw new IllegalStateException("Q4_K MS/F32 row unavailable: " + status());
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q4_K MS/F32 row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (source == null || vector == null || vector.length != cols
                || cols <= 0 || cols % KAIQ4_KCodec.BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q4_K MS/F32 row shape mismatch");
        }
        int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rowBytes);
        FloatVector acc0 = FloatVector.zero(F32);
        FloatVector acc1 = FloatVector.zero(F32);
        int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
            float d = Float.float16ToFloat(source.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
            // llama3.java uses Unsafe byte reads for this metadata. KAI keeps
            // the public-API rule and amortizes MemorySegment access instead:
            // 12 packed scale/min bytes are fetched once as 8+4 bytes.
            long scaleLo = source.get(LE_LONG, off + 4L);
            int scaleHi = source.get(LE_INT, off + 12L);
            long qs = off + 16L;
            int vectorBase = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;

            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                float ds0 = d * scale(scaleLo, scaleHi, sub0);
                float negMin0 = -(dmin * min(scaleLo, scaleHi, sub0));
                float ds1 = d * scale(scaleLo, scaleHi, sub1);
                float negMin1 = -(dmin * min(scaleLo, scaleHi, sub1));
                FloatVector ds0v = FloatVector.broadcast(F32, ds0);
                FloatVector mn0v = FloatVector.broadcast(F32, negMin0);
                FloatVector ds1v = FloatVector.broadcast(F32, ds1);
                FloatVector mn1v = FloatVector.broadcast(F32, negMin1);
                int lowBase = vectorBase + group * 64;
                int highBase = lowBase + 32;
                long groupQs = qs + (long) group * 32L;

                for (int chunk = 0; chunk < 2; chunk++) {
                    ByteVector packed = ByteVector.fromMemorySegment(
                            B128, source, groupQs + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector low = packed.and((byte) 0x0f);
                    ByteVector high = packed.lanewise(VectorOperators.LSHR, 4);
                    int lowIdx = lowBase + chunk * 16;
                    int highIdx = highBase + chunk * 16;

                    FloatVector l0 = low.castShape(F32, 0).reinterpretAsFloats();
                    FloatVector l1 = low.castShape(F32, 1).reinterpretAsFloats();
                    FloatVector h0 = high.castShape(F32, 0).reinterpretAsFloats();
                    FloatVector h1 = high.castShape(F32, 1).reinterpretAsFloats();

                    FloatVector lw0 = l0.fma(ds0v, mn0v);
                    FloatVector lw1 = l1.fma(ds0v, mn0v);
                    FloatVector hw0 = h0.fma(ds1v, mn1v);
                    FloatVector hw1 = h1.fma(ds1v, mn1v);

                    acc0 = lw0.fma(FloatVector.fromArray(F32, vector, lowIdx), acc0);
                    acc1 = lw1.fma(FloatVector.fromArray(F32, vector, lowIdx + F32.length()), acc1);
                    acc0 = hw0.fma(FloatVector.fromArray(F32, vector, highIdx), acc0);
                    acc1 = hw1.fma(FloatVector.fromArray(F32, vector, highIdx + F32.length()), acc1);
                }
            }
        }

        PACKED_VECTOR_LOADS.add(blocks * 8L);
        F32_VECTOR_LOADS.add(blocks * 32L);
        FMA_CHAINS.add(blocks * 32L);
        HORIZONTAL_REDUCTIONS.increment();
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    private static int scale(long lo, int hi, int sub) {
        if (sub < 4) return scaleByte(lo, hi, sub) & 0x3f;
        int j = sub - 4;
        int md = scaleByte(lo, hi, 8 + j);
        int low = scaleByte(lo, hi, j);
        return (md & 0x0f) | ((low >> 2) & 0x30);
    }

    private static int min(long lo, int hi, int sub) {
        if (sub < 4) return scaleByte(lo, hi, 4 + sub) & 0x3f;
        int j = sub - 4;
        int md = scaleByte(lo, hi, 8 + j);
        int low = scaleByte(lo, hi, 4 + j);
        return ((md >> 4) & 0x0f) | ((low >> 2) & 0x30);
    }

    private static int scaleByte(long lo, int hi, int index) {
        return index < 8
                ? (int) ((lo >>> (index << 3)) & 0xffL)
                : (hi >>> ((index - 8) << 3)) & 0xff;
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
