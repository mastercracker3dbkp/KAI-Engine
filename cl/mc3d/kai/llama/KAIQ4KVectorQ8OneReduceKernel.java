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
 * V6.32.0 Haswell/AVX2 packed-native Q4_K x Q8_K one-reduction candidate.
 *
 * This is the V6.32.0 packed-native Q8 kernel with the horizontal reduction
 * moved out of the eight Q4_K sub-block dot products.  Each sub-block dot is
 * kept lane-wise as IntVector, multiplied by its 6-bit Q4_K scale and added to
 * a block accumulator.  The complete 256-element Q4_K block is reduced only
 * once, after all eight scaled dots have been accumulated.  The dmin/min/sum32
 * correction remains scalar and is applied once per block.
 *
 * No model repack, dequant scratch, FFM/Panama, JNI/JNA or native binding is
 * used.  AVX2 is an optional optimization gate, never a runtime requirement.
 */
final class KAIQ4KVectorQ8OneReduceKernel {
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
    private static final LongAdder SCALED_VECTOR_ACCUMULATIONS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();

    private KAIQ4KVectorQ8OneReduceKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS
                && CAPABILITY.avx2;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return CAPABILITY.avx2 ? "READY_PACKED_NATIVE_Q4K_Q8K_AVX2_1RED" : CAPABILITY.status;
    }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        KAIQ8_KActivation activation, float[] output) {
        if (!available()) {
            throw new IllegalStateException("Q4_K packed-native Q8 AVX2 1RED unavailable: " + status());
        }
        if (fromRow < 0 || toRow < fromRow || output == null || output.length < toRow
                || activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("invalid packed-native Q4_K/Q8_K 1RED row range/shape");
        }
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, activation);
        }
        ROW_CALLS.add(toRow - fromRow);
    }

    static float dotRow(ByteBuffer source, int row, int cols, KAIQ8_KActivation activation) {
        if (activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q4_K/Q8_K 1RED activation shape mismatch");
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

            IntVector scaledBlockDot = IntVector.zero(IntVector.SPECIES_256);
            int minCorrection = 0;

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

                int sc0 = KAIQ4_KCodec.scaleForVector(source, scales, sub0);
                int mn0 = KAIQ4_KCodec.minForVector(source, scales, sub0);
                int sc1 = KAIQ4_KCodec.scaleForVector(source, scales, sub1);
                int mn1 = KAIQ4_KCodec.minForVector(source, scales, sub1);

                // Q4_K scale is 6-bit.  Worst-case scaled sum for all eight
                // sub-blocks is far below int32, so the lane-wise accumulation
                // is exact before the single horizontal reduction.
                scaledBlockDot = scaledBlockDot
                        .add(lowDot.mul(sc0))
                        .add(highDot.mul(sc1));
                minCorrection += mn0 * sums32[sumBase + sub0]
                        + mn1 * sums32[sumBase + sub1];
            }

            int scaledDot = scaledBlockDot.reduceLanes(VectorOperators.ADD);
            float blockTotal = d * scaledDot - dmin * minCorrection;
            total += d8 * blockTotal;
        }

        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        Q4_LONG_LOADS.add(blocks * 16L);
        Q4_VECTOR_LOADS.add(blocks * 4L);
        Q8_VECTOR_LOADS.add(blocks * 8L);
        INTEGER_PRODUCTS.add(blocks * 16L);
        SCALED_VECTOR_ACCUMULATIONS.add(blocks * 8L);
        HORIZONTAL_REDUCTIONS.add(blocks);
        return total;
    }

    static void resetStats() {
        ROW_CALLS.reset();
        Q4_LONG_LOADS.reset();
        Q4_VECTOR_LOADS.reset();
        Q8_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset();
        SCALED_VECTOR_ACCUMULATIONS.reset();
        HORIZONTAL_REDUCTIONS.reset();
    }

    static long rowCalls() { return ROW_CALLS.sum(); }
    static long q4LongLoads() { return Q4_LONG_LOADS.sum(); }
    static long q4VectorLoads() { return Q4_VECTOR_LOADS.sum(); }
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
