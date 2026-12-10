package cl.mc3d.kai.llama;

import com.sun.management.HotSpotDiagnosticMXBean;
import com.sun.management.VMOption;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Haswell/AVX2-oriented packed-native Q4_K x Q8_K candidate.
 *
 * Model weights stay in their original GGUF Q4_K representation.  One Q8_K
 * activation is shared across the whole projection (and across grouped Q/K/V
 * or Gate/Up projections).  The hot loop loads each 32-byte Q4 group directly
 * from the mapped ByteBuffer using four native-order 64-bit lanes, splits the
 * nibbles with ByteVector, sign/zero-extends Q8/Q4 to short lanes, performs the
 * integer products, widens to int and applies scale/min only after the integer
 * dot.  No repacked matrix, dequant scratch, Q/meta stripe copy or FFM/native
 * binding is used.
 *
 * This candidate is deliberately gated to an x86 HotSpot configuration with
 * AVX2 enabled and a 32-byte MaxVectorSize.  Other CPUs keep the portable
 * VECTOR/FMA2 paths; AVX2 is an optimization, never a runtime requirement.
 */
final class KAIQ4KVectorQ8NativeKernel {
    private static final int BITS = 256;
    private static final int BYTE_LANES = ByteVector.SPECIES_256.length();
    private static final int LONG_LANES = LongVector.SPECIES_256.length();
    private static final int SHORT_PARTS = 2;

    private static final Capability CAPABILITY = Capability.detect();

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder Q4_LONG_LOADS = new LongAdder();
    private static final LongAdder Q4_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q8_VECTOR_LOADS = new LongAdder();
    private static final LongAdder INTEGER_PRODUCTS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4KVectorQ8NativeKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS
                && CAPABILITY.avx2;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return CAPABILITY.avx2 ? "READY_PACKED_NATIVE_Q4K_Q8K_AVX2" : CAPABILITY.status;
    }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        KAIQ8_KActivation activation, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K packed-native Q8 AVX2 unavailable: " + status());
        }
        if (fromRow < 0 || toRow < fromRow || output == null || output.length < toRow
                || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("invalid packed-native Q4_K/Q8_K row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, activation);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(ByteBuffer source, int row, int cols, KAIQ8_KActivation activation) {
        if (activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q4_K/Q8_K activation shape mismatch");
        }
        byte[] q8 = activation.quants();
        float[] d8s = activation.scales();
        int[] sums32 = activation.sums32();
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        boolean reverseLongBytes = source.order() != ByteOrder.nativeOrder();
        float total = 0.0f;

        for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
            int off = rowBase + blk * KAIQ4_KCodec.BLOCK_BYTES;
            float d = Float.float16ToFloat(source.getShort(off));
            float dmin = Float.float16ToFloat(source.getShort(off + 2));
            float d8 = d8s[blk];
            int scales = off + 4;
            int qs = off + 16;
            int actBase = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;
            int sumBase = blk * 8;
            float blockTotal = 0.0f;

            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                int qbase = qs + group * BYTE_LANES;
                int a0 = actBase + sub0 * 32;
                int a1 = actBase + sub1 * 32;

                LongVector rawLongs = LongVector.zero(LongVector.SPECIES_256);
                for (int lane = 0; lane < LONG_LANES; lane++) {
                    long word = source.getLong(qbase + (lane << 3));
                    if (reverseLongBytes) word = Long.reverseBytes(word);
                    rawLongs = rawLongs.withLane(lane, word);
                }
                ByteVector packed = rawLongs.reinterpretAsBytes();
                ByteVector lowBytes = packed.and((byte) 0x0f);
                ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                ByteVector lowActBytes = ByteVector.fromArray(ByteVector.SPECIES_256, q8, a0);
                ByteVector highActBytes = ByteVector.fromArray(ByteVector.SPECIES_256, q8, a1);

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

                int dot0 = lowDot.reduceLanes(VectorOperators.ADD);
                int dot1 = highDot.reduceLanes(VectorOperators.ADD);
                int sc0 = KAIQ4_KCodec.scaleForVector(source, scales, sub0);
                int mn0 = KAIQ4_KCodec.minForVector(source, scales, sub0);
                int sc1 = KAIQ4_KCodec.scaleForVector(source, scales, sub1);
                int mn1 = KAIQ4_KCodec.minForVector(source, scales, sub1);
                blockTotal += d * sc0 * dot0 - dmin * mn0 * sums32[sumBase + sub0];
                blockTotal += d * sc1 * dot1 - dmin * mn1 * sums32[sumBase + sub1];
            }
            total += d8 * blockTotal;
        }

        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        Q4_LONG_LOADS.add(blocks * 16L);
        Q4_VECTOR_LOADS.add(blocks * 4L);
        Q8_VECTOR_LOADS.add(blocks * 8L);
        INTEGER_PRODUCTS.add(blocks * 16L);
        HORIZONTAL_REDUCTIONS.add(blocks * 8L);
        return total;
    }

    static void resetStats() {
        ROW_CALLS.reset();
        Q4_LONG_LOADS.reset();
        Q4_VECTOR_LOADS.reset();
        Q8_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long rowCalls() { return ROW_CALLS.sum(); }
    static long q4LongLoads() { return Q4_LONG_LOADS.sum(); }
    static long q4VectorLoads() { return Q4_VECTOR_LOADS.sum(); }
    static long q8VectorLoads() { return Q8_VECTOR_LOADS.sum(); }
    static long integerProducts() { return INTEGER_PRODUCTS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
    static int vectorBits() { return BITS; }

    private static final class Capability {
        final boolean avx2;
        final String status;
        private Capability(boolean avx2, String status) {
            this.avx2 = avx2;
            this.status = status;
        }
        static Capability detect() {
            String arch = System.getProperty("os.arch", "").toLowerCase(java.util.Locale.ROOT);
            boolean x86 = arch.contains("amd64") || arch.contains("x86_64") || arch.equals("x86");
            if (!x86) return new Capability(false, "NON_X86_ARCH");
            int useAvx = intOption("UseAVX", -1);
            int maxVector = intOption("MaxVectorSize", -1);
            if (useAvx < 2) return new Capability(false, "HOTSPOT_AVX2_DISABLED");
            if (maxVector >= 0 && maxVector < 32) return new Capability(false, "HOTSPOT_MAX_VECTOR_BELOW_256");
            return new Capability(true, "HOTSPOT_AVX2_ENABLED");
        }
        private static int intOption(String name, int fallback) {
            try {
                HotSpotDiagnosticMXBean bean = ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean.class);
                if (bean == null) return fallback;
                VMOption option = bean.getVMOption(name);
                return option == null ? fallback : Integer.parseInt(option.getValue());
            } catch (RuntimeException | LinkageError ex) {
                return fallback;
            }
        }
    }
}
