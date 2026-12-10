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
 * V6.32.0 Haswell/AVX2 packed-native Q6_K x Q8_K one-reduction candidate.
 *
 * The original GGUF Q6_K layout is consumed directly: 128 ql bytes, 64 qh
 * bytes, 16 signed scale bytes and one fp16 block scale.  Each 32-weight group
 * is reconstructed as a signed 6-bit ByteVector, multiplied by the matching
 * Q8_K activation, widened to IntVector and scaled in int32 lanes.  All 16
 * half-group contributions are accumulated lane-wise and the whole 256-value
 * block performs one horizontal reduction.
 *
 * No model repack, dequant scratch, JNI/JNA, FFM/Panama or native binding is
 * used. AVX2 is an optional acceleration gate and never a runtime requirement.
 */
final class KAIQ6KVectorQ8OneReduceKernel {
    private static final int BITS = 256;
    private static final int GROUPS = 8;
    private static final int SHORT_PARTS = 2;
    private static final int LONG_LANES = LongVector.SPECIES_256.length();
    private static final Capability CAPABILITY = Capability.detect();

    private static final LongAdder ROW_CALLS = new LongAdder();
    private static final LongAdder Q6_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q8_VECTOR_LOADS = new LongAdder();
    private static final LongAdder INTEGER_PRODUCTS = new LongAdder();
    private static final LongAdder SCALED_VECTOR_ACCUMULATIONS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ6KVectorQ8OneReduceKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS
                && CAPABILITY.avx2;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return CAPABILITY.avx2 ? "READY_PACKED_NATIVE_Q6K_Q8K_AVX2_1RED" : CAPABILITY.status;
    }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        KAIQ8_KActivation activation, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q6_K packed-native Q8 AVX2 1RED unavailable: " + status());
        }
        if (fromRow < 0 || toRow < fromRow || output == null || output.length < toRow
                || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("invalid packed-native Q6_K/Q8_K 1RED row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, activation);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(ByteBuffer source, int row, int cols, KAIQ8_KActivation activation) {
        if (activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q6_K/Q8_K 1RED activation shape mismatch");
        }
        byte[] q8 = activation.quants();
        float[] d8s = activation.scales();
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        float total = 0.0f;

        for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
            int off = rowBase + blk * KAIQ6_KCodec.BLOCK_BYTES;
            int ql = off;
            int qh = off + 128;
            int scales = off + 192;
            float d6 = Float.float16ToFloat(source.getShort(off + 208));
            float d8 = d8s[blk];
            int actBase = blk * KAIQ6_KCodec.BLOCK_ELEMENTS;
            IntVector scaledBlockDot = IntVector.zero(IntVector.SPECIES_256);

            for (int g = 0; g < GROUPS; g++) {
                int qlBase = ql + (g >>> 2) * 64 + (g & 1) * 32;
                int qhBase = qh + (g >>> 2) * 32;
                int lowShift = (g & 3) >= 2 ? 4 : 0;
                int highShift = (g & 3) << 1;
                int act = actBase + (g << 5);

                boolean reverseLongBytes = source.order() != ByteOrder.nativeOrder();
                ByteVector qlBytes = load32(source, qlBase, reverseLongBytes);
                ByteVector qhBytes = load32(source, qhBase, reverseLongBytes);
                ByteVector low = lowShift == 0
                        ? qlBytes.and((byte) 0x0f)
                        : qlBytes.lanewise(VectorOperators.LSHR, lowShift).and((byte) 0x0f);
                ByteVector high = qhBytes.lanewise(VectorOperators.LSHR, highShift)
                        .and((byte) 0x03)
                        .lanewise(VectorOperators.LSHL, 4);
                ByteVector q6 = low.or(high).sub((byte) 32);
                ByteVector actBytes = ByteVector.fromArray(ByteVector.SPECIES_256, q8, act);

                for (int part = 0; part < SHORT_PARTS; part++) {
                    ShortVector q6s = (ShortVector) q6.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector acts = (ShortVector) actBytes.convertShape(
                            VectorOperators.B2S, ShortVector.SPECIES_256, part);
                    ShortVector product = q6s.mul(acts);
                    int scale = source.get(scales + (g << 1) + part);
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
        Q6_VECTOR_LOADS.add(blocks * 16L); // ql + qh for eight groups
        Q8_VECTOR_LOADS.add(blocks * 8L);
        INTEGER_PRODUCTS.add(blocks * 16L); // two ShortVector muls per group
        SCALED_VECTOR_ACCUMULATIONS.add(blocks * 32L); // two IntVector halves per ShortVector
        HORIZONTAL_REDUCTIONS.add(blocks);
        return total;
    }


    private static ByteVector load32(ByteBuffer source, int offset, boolean reverseLongBytes) {
        LongVector raw = LongVector.zero(LongVector.SPECIES_256);
        for (int lane = 0; lane < LONG_LANES; lane++) {
            long word = source.getLong(offset + (lane << 3));
            if (reverseLongBytes) word = Long.reverseBytes(word);
            raw = raw.withLane(lane, word);
        }
        return raw.reinterpretAsBytes();
    }

    static void resetStats() {
        ROW_CALLS.reset();
        Q6_VECTOR_LOADS.reset();
        Q8_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset();
        SCALED_VECTOR_ACCUMULATIONS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long rowCalls() { return ROW_CALLS.sum(); }
    static long q6VectorLoads() { return Q6_VECTOR_LOADS.sum(); }
    static long q8VectorLoads() { return Q8_VECTOR_LOADS.sum(); }
    static long integerProducts() { return INTEGER_PRODUCTS.sum(); }
    static long scaledVectorAccumulations() { return SCALED_VECTOR_ACCUMULATIONS.sum(); }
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
