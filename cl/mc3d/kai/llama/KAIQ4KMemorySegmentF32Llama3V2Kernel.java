package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K Java-friendly llama3.java-style V2 challenger.
 *
 * <p>The hot row is intentionally flat and monomorphic for HotSpot C2:
 * MemorySegment packed-byte loads, explicit B2F conversion, scalar FMA for
 * dequantization, F32 activation loads, two row accumulators and one final
 * horizontal reduction.  Q8 activation quantization, shared-Q8 state,
 * scale/min helper calls and per-row diagnostic atomics are absent.</p>
 *
 * <p>This is a pure-Java Vector API candidate.  It deliberately does not use
 * llama.cpp-specific x8 repacks or integer madd micro-kernels.</p>
 */
final class KAIQ4KMemorySegmentF32Llama3V2Kernel {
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

    private KAIQ4KMemorySegmentF32Llama3V2Kernel() { }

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
        return "READY_JAVA25_MEMORYSEGMENT_Q4K_LLAMA3_F32_ROW_V2";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (!available()) throw new IllegalStateException("Q4_K llama3 V2 unavailable: " + status());
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q4_K llama3 V2 range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }

        // Projection/range-level accounting only: dotRow itself stays free of
        // diagnostic atomics so C2 sees only the mathematical hot path.
        long rows = toRow - fromRow;
        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        ROW_CALLS.add(rows);
        PACKED_VECTOR_LOADS.add(rows * blocks * 8L);
        F32_VECTOR_LOADS.add(rows * blocks * 32L);
        FMA_CHAINS.add(rows * blocks * 32L);
        HORIZONTAL_REDUCTIONS.add(rows);
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rowBytes);
        FloatVector acc0 = FloatVector.zero(F32);
        FloatVector acc1 = FloatVector.zero(F32);
        int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
            float d = Float.float16ToFloat(source.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
            long lo = source.get(LE_LONG, off + 4L);
            int hi = source.get(LE_INT, off + 12L);

            int b0 = (int) (lo       ) & 0xff;
            int b1 = (int) (lo >>>  8) & 0xff;
            int b2 = (int) (lo >>> 16) & 0xff;
            int b3 = (int) (lo >>> 24) & 0xff;
            int b4 = (int) (lo >>> 32) & 0xff;
            int b5 = (int) (lo >>> 40) & 0xff;
            int b6 = (int) (lo >>> 48) & 0xff;
            int b7 = (int) (lo >>> 56) & 0xff;
            int b8 =  hi         & 0xff;
            int b9 = (hi >>>  8) & 0xff;
            int b10 = (hi >>> 16) & 0xff;
            int b11 = (hi >>> 24) & 0xff;

            int s0 = b0 & 0x3f;
            int s1 = b1 & 0x3f;
            int s2 = b2 & 0x3f;
            int s3 = b3 & 0x3f;
            int s4 = (b8  & 0x0f) | ((b0 >>> 2) & 0x30);
            int s5 = (b9  & 0x0f) | ((b1 >>> 2) & 0x30);
            int s6 = (b10 & 0x0f) | ((b2 >>> 2) & 0x30);
            int s7 = (b11 & 0x0f) | ((b3 >>> 2) & 0x30);
            int m0 = b4 & 0x3f;
            int m1 = b5 & 0x3f;
            int m2 = b6 & 0x3f;
            int m3 = b7 & 0x3f;
            int m4 = ((b8  >>> 4) & 0x0f) | ((b4 >>> 2) & 0x30);
            int m5 = ((b9  >>> 4) & 0x0f) | ((b5 >>> 2) & 0x30);
            int m6 = ((b10 >>> 4) & 0x0f) | ((b6 >>> 2) & 0x30);
            int m7 = ((b11 >>> 4) & 0x0f) | ((b7 >>> 2) & 0x30);

            float ds0 = d * s0, nm0 = -(dmin * m0);
            float ds1 = d * s1, nm1 = -(dmin * m1);
            float ds2 = d * s2, nm2 = -(dmin * m2);
            float ds3 = d * s3, nm3 = -(dmin * m3);
            float ds4 = d * s4, nm4 = -(dmin * m4);
            float ds5 = d * s5, nm5 = -(dmin * m5);
            float ds6 = d * s6, nm6 = -(dmin * m6);
            float ds7 = d * s7, nm7 = -(dmin * m7);

            long qs = off + 16L;
            int vb = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;

            // group 0: sub-blocks 0/1, bytes 0..31
            for (int chunk = 0; chunk < 2; chunk++) {
                ByteVector packed = ByteVector.fromMemorySegment(B128, source,
                        qs + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                ByteVector low = packed.and((byte) 0x0f);
                ByteVector high = packed.lanewise(VectorOperators.LSHR, 4);
                int li = vb + chunk * 16;
                int hii = vb + 32 + chunk * 16;
                acc0 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds0, nm0).fma(FloatVector.fromArray(F32, vector, li), acc0);
                acc1 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds0, nm0).fma(FloatVector.fromArray(F32, vector, li + 8), acc1);
                acc0 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds1, nm1).fma(FloatVector.fromArray(F32, vector, hii), acc0);
                acc1 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds1, nm1).fma(FloatVector.fromArray(F32, vector, hii + 8), acc1);
            }

            // group 1: sub-blocks 2/3, bytes 32..63
            for (int chunk = 0; chunk < 2; chunk++) {
                ByteVector packed = ByteVector.fromMemorySegment(B128, source,
                        qs + 32L + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                ByteVector low = packed.and((byte) 0x0f);
                ByteVector high = packed.lanewise(VectorOperators.LSHR, 4);
                int li = vb + 64 + chunk * 16;
                int hii = vb + 96 + chunk * 16;
                acc0 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds2, nm2).fma(FloatVector.fromArray(F32, vector, li), acc0);
                acc1 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds2, nm2).fma(FloatVector.fromArray(F32, vector, li + 8), acc1);
                acc0 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds3, nm3).fma(FloatVector.fromArray(F32, vector, hii), acc0);
                acc1 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds3, nm3).fma(FloatVector.fromArray(F32, vector, hii + 8), acc1);
            }

            // group 2: sub-blocks 4/5, bytes 64..95
            for (int chunk = 0; chunk < 2; chunk++) {
                ByteVector packed = ByteVector.fromMemorySegment(B128, source,
                        qs + 64L + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                ByteVector low = packed.and((byte) 0x0f);
                ByteVector high = packed.lanewise(VectorOperators.LSHR, 4);
                int li = vb + 128 + chunk * 16;
                int hii = vb + 160 + chunk * 16;
                acc0 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds4, nm4).fma(FloatVector.fromArray(F32, vector, li), acc0);
                acc1 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds4, nm4).fma(FloatVector.fromArray(F32, vector, li + 8), acc1);
                acc0 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds5, nm5).fma(FloatVector.fromArray(F32, vector, hii), acc0);
                acc1 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds5, nm5).fma(FloatVector.fromArray(F32, vector, hii + 8), acc1);
            }

            // group 3: sub-blocks 6/7, bytes 96..127
            for (int chunk = 0; chunk < 2; chunk++) {
                ByteVector packed = ByteVector.fromMemorySegment(B128, source,
                        qs + 96L + (long) chunk * 16L, ByteOrder.LITTLE_ENDIAN);
                ByteVector low = packed.and((byte) 0x0f);
                ByteVector high = packed.lanewise(VectorOperators.LSHR, 4);
                int li = vb + 192 + chunk * 16;
                int hii = vb + 224 + chunk * 16;
                acc0 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds6, nm6).fma(FloatVector.fromArray(F32, vector, li), acc0);
                acc1 = ((FloatVector) low.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds6, nm6).fma(FloatVector.fromArray(F32, vector, li + 8), acc1);
                acc0 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 0))
                        .fma(ds7, nm7).fma(FloatVector.fromArray(F32, vector, hii), acc0);
                acc1 = ((FloatVector) high.convertShape(VectorOperators.B2F, F32, 1))
                        .fma(ds7, nm7).fma(FloatVector.fromArray(F32, vector, hii + 8), acc1);
            }
        }
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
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
