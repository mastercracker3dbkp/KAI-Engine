package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K llama3.java-faithful Vector API challenger.
 *
 * <p>Compared with V6.32.0 V2, this variant deliberately mirrors the 256-bit
 * Q4_K vector topology used by llama3.java: group-local broadcast vectors,
 * ByteVector castShape to the F32 species followed by reinterpretAsFloats,
 * separate low/high dependency chains, and a single row reduction.  Scale/min
 * metadata decoding remains flattened in Java to avoid helper polymorphism.</p>
 *
 * <p>No Q8 activation, native code, Unsafe, repack, JNI/JNA or llama.cpp
 * integer-dot micro-kernel is used.</p>
 */
final class KAIQ4KMemorySegmentF32Llama3V3Kernel {
    /** V6.32.0: manual-warmup-selected isolated C2 recovery body. */
    private static volatile boolean RECOVERY_ACTIVE = false;

    static void setRecoveryActive(boolean active) { RECOVERY_ACTIVE = active; }
    static boolean recoveryActive() { return RECOVERY_ACTIVE; }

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
    private static final LongAdder BROADCAST_VECTORS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4KMemorySegmentF32Llama3V3Kernel() { }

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
        return "READY_JAVA25_MEMORYSEGMENT_Q4K_LLAMA3_F32_ROW_V3_CASTSHAPE_BROADCAST";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        if (RECOVERY_ACTIVE) {
            KAIQ4KMemorySegmentF32Llama3V3RecoveryKernel.dotRows(
                    source, fromRow, toRow, cols, vector, output);
            return;
        }
        if (!available()) throw new IllegalStateException("Q4_K llama3 V3 unavailable: " + status());
        if (source == null || vector == null || vector.length != cols
                || output == null || fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q4_K llama3 V3 range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }

        // Range-level diagnostics only; the mathematical row remains free from atomics.
        long rows = toRow - fromRow;
        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        ROW_CALLS.add(rows);
        PACKED_VECTOR_LOADS.add(rows * blocks * 8L);
        F32_VECTOR_LOADS.add(rows * blocks * 32L);
        FMA_CHAINS.add(rows * blocks * 32L);
        BROADCAST_VECTORS.add(rows * blocks * 16L); // four vectors x four 64-value groups
        HORIZONTAL_REDUCTIONS.add(rows);
    }

    static float dotRow(MemorySegment source, int row, int cols, float[] vector) {
        if (RECOVERY_ACTIVE) {
            return KAIQ4KMemorySegmentF32Llama3V3RecoveryKernel.dotRow(
                    source, row, cols, vector);
        }
        int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        long rowBase = Math.multiplyExact((long) row, rowBytes);
        FloatVector val = FloatVector.zero(F32);
        FloatVector val2 = FloatVector.zero(F32);
        int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
            float d = Float.float16ToFloat(source.get(LE_SHORT, off));
            float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
            long lo = source.get(LE_LONG, off + 4L);
            int hi = source.get(LE_INT, off + 12L);

            int b0 = (int) lo & 0xff;
            int b1 = (int) (lo >>> 8) & 0xff;
            int b2 = (int) (lo >>> 16) & 0xff;
            int b3 = (int) (lo >>> 24) & 0xff;
            int b4 = (int) (lo >>> 32) & 0xff;
            int b5 = (int) (lo >>> 40) & 0xff;
            int b6 = (int) (lo >>> 48) & 0xff;
            int b7 = (int) (lo >>> 56) & 0xff;
            int b8 = hi & 0xff;
            int b9 = (hi >>> 8) & 0xff;
            int b10 = (hi >>> 16) & 0xff;
            int b11 = (hi >>> 24) & 0xff;

            int s0 = b0 & 0x3f;
            int s1 = b1 & 0x3f;
            int s2 = b2 & 0x3f;
            int s3 = b3 & 0x3f;
            int s4 = (b8 & 0x0f) | ((b0 >>> 2) & 0x30);
            int s5 = (b9 & 0x0f) | ((b1 >>> 2) & 0x30);
            int s6 = (b10 & 0x0f) | ((b2 >>> 2) & 0x30);
            int s7 = (b11 & 0x0f) | ((b3 >>> 2) & 0x30);
            int m0 = b4 & 0x3f;
            int m1 = b5 & 0x3f;
            int m2 = b6 & 0x3f;
            int m3 = b7 & 0x3f;
            int m4 = ((b8 >>> 4) & 0x0f) | ((b4 >>> 2) & 0x30);
            int m5 = ((b9 >>> 4) & 0x0f) | ((b5 >>> 2) & 0x30);
            int m6 = ((b10 >>> 4) & 0x0f) | ((b6 >>> 2) & 0x30);
            int m7 = ((b11 >>> 4) & 0x0f) | ((b7 >>> 2) & 0x30);

            long qs = off + 16L;
            int vb = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;

            // Four 64-value groups. Each group has one low-nibble scale/min
            // and one high-nibble scale/min, exactly as the llama3.java Q4_K path.
            for (int g = 0; g < 4; g++) {
                float d1;
                float negM1;
                float d2;
                float negM2;
                switch (g) {
                    case 0 -> { d1 = d * s0; negM1 = -(dmin * m0); d2 = d * s1; negM2 = -(dmin * m1); }
                    case 1 -> { d1 = d * s2; negM1 = -(dmin * m2); d2 = d * s3; negM2 = -(dmin * m3); }
                    case 2 -> { d1 = d * s4; negM1 = -(dmin * m4); d2 = d * s5; negM2 = -(dmin * m5); }
                    default -> { d1 = d * s6; negM1 = -(dmin * m6); d2 = d * s7; negM2 = -(dmin * m7); }
                }

                // Explicit once-per-group broadcast, rather than scalar fma overloads
                // on every 8-lane fragment. C2 can keep these as reusable vector values.
                FloatVector d1Vec = FloatVector.broadcast(F32, d1);
                FloatVector negM1Vec = FloatVector.broadcast(F32, negM1);
                FloatVector d2Vec = FloatVector.broadcast(F32, d2);
                FloatVector negM2Vec = FloatVector.broadcast(F32, negM2);

                int loBase = vb + g * 64;
                int hiBase = loBase + 32;
                long groupQs = qs + (long) g * 32L;

                for (int c = 0; c < 2; c++) {
                    ByteVector wBytes = ByteVector.fromMemorySegment(
                            B128, source, groupQs + (long) c * 16L, ByteOrder.LITTLE_ENDIAN);
                    ByteVector loBytes = wBytes.and((byte) 0x0f);
                    ByteVector hiBytes = wBytes.lanewise(VectorOperators.LSHR, 4);
                    int loIdx = loBase + c * 16;
                    int hiIdx = hiBase + c * 16;

                    FloatVector loQ0 = loBytes.castShape(F32, 0).reinterpretAsFloats();
                    FloatVector loQ1 = loBytes.castShape(F32, 1).reinterpretAsFloats();
                    FloatVector hiQ0 = hiBytes.castShape(F32, 0).reinterpretAsFloats();
                    FloatVector hiQ1 = hiBytes.castShape(F32, 1).reinterpretAsFloats();

                    val = loQ0.fma(d1Vec, negM1Vec)
                            .fma(FloatVector.fromArray(F32, vector, loIdx), val);
                    val = loQ1.fma(d1Vec, negM1Vec)
                            .fma(FloatVector.fromArray(F32, vector, loIdx + 8), val);
                    val2 = hiQ0.fma(d2Vec, negM2Vec)
                            .fma(FloatVector.fromArray(F32, vector, hiIdx), val2);
                    val2 = hiQ1.fma(d2Vec, negM2Vec)
                            .fma(FloatVector.fromArray(F32, vector, hiIdx + 8), val2);
                }
            }
        }
        return val.add(val2).reduceLanes(VectorOperators.ADD);
    }

    static void resetStats() {
        ROW_CALLS.reset(); PACKED_VECTOR_LOADS.reset(); F32_VECTOR_LOADS.reset();
        FMA_CHAINS.reset(); BROADCAST_VECTORS.reset(); HORIZONTAL_REDUCTIONS.reset();
    }
    static long rowCalls() { return ROW_CALLS.sum(); }
    static long packedVectorLoads() { return PACKED_VECTOR_LOADS.sum(); }
    static long f32VectorLoads() { return F32_VECTOR_LOADS.sum(); }
    static long fmaChains() { return FMA_CHAINS.sum(); }
    static long broadcastVectors() { return BROADCAST_VECTORS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
}
