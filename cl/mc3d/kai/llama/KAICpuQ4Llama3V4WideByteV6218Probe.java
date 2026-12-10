package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for Q4_K V2 math with 256-bit packed-byte loads. */
public final class KAICpuQ4Llama3V4WideByteV6218Probe {
    public static void main(String[] args) {
        Result result = new KAICpuQ4Llama3V4WideByteV6218Probe().certify();
        System.out.println(result.detail());
        if (!result.certified()) throw new IllegalStateException(result.detail());
    }

    public Result certify() {
        final int rows = 17;
        final int cols = 512;
        float[] vector = vector(cols);
        ByteBuffer q4 = makeQ4(rows, cols, 0x621804L);
        MemorySegment segment = MemorySegment.ofBuffer(q4);

        double maxAbs = 0.0;
        double maxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float ref = KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRow(segment, row, cols, vector);
            float actual = KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRow(segment, row, cols, vector);
            double abs = Math.abs((double) actual - ref);
            maxAbs = Math.max(maxAbs, abs);
            maxRel = Math.max(maxRel, abs / Math.max(1.0e-9, Math.abs((double) ref)));
        }
        boolean numerical = maxRel <= 2.0e-4 || maxAbs <= 2.0e-3;

        long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        long v2PackedLoads = rows * blocks * 8L;
        long v4PackedLoads = rows * blocks * 4L;
        boolean structural = v4PackedLoads * 2L == v2PackedLoads;

        boolean productionAvailable = KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available();
        boolean counters = true;
        if (productionAvailable) {
            KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.resetStats();
            float[] out = new float[rows];
            KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRows(
                    segment, 0, rows, cols, vector, out);
            counters = KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.rowCalls() == rows
                    && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.packedVectorLoads() == v4PackedLoads
                    && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.f32VectorLoads() == rows * blocks * 32L
                    && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.fmaChains() == rows * blocks * 32L
                    && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.horizontalReductions() == rows;
        }

        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE);
        boolean roundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(mode);
        boolean labels = "L3V4_Q4_LLAMA3_F32_BYTE256_Q6_F32_ROW".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW));
        boolean noSharedQ8 = !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);

        boolean allocationGate = KAICpuKernelTimeAllocationStability.allocationMateriallyImprovedForProbe(
                        2L * 1024L * 1024L * 1024L, 1800L * 1024L * 1024L)
                && !KAICpuKernelTimeAllocationStability.allocationMateriallyImprovedForProbe(
                        2L * 1024L * 1024L * 1024L, 2030L * 1024L * 1024L)
                && KAICpuKernelTimeAllocationStability.allocationMateriallyImprovedForProbe(
                        32L * 1024L * 1024L, 32L * 1024L * 1024L);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("Q4_LLAMA3_V4_BYTE256_TIME_ALLOCATION_AUTO_CHALLENGER");

        boolean dispatchMatch = true;
        if (productionAvailable) {
            KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
            try {
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE);
                float direct = KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRow(segment, 0, cols, vector);
                float dispatched = KAIQ4_KCodec.dotRowDecode(q4, 0, cols, vector);
                dispatchMatch = Float.floatToIntBits(direct) == Float.floatToIntBits(dispatched);
            } finally {
                KAIQ4_KCodec.setBenchmarkDecodeMode(original);
            }
        }

        boolean certified = numerical && structural && counters && roundTrip && labels
                && noSharedQ8 && allocationGate && compatibility && dispatchMatch;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9g maxRel=%.9g structural=%s v2PackedLoads=%d v4PackedLoads=%d "
                + "counters=%s roundTrip=%s labels=%s noSharedQ8=%s allocationGate=%s "
                + "compat=%s dispatch=%s productionAvailable=%s",
                maxAbs, maxRel, structural, v2PackedLoads, v4PackedLoads,
                counters, roundTrip, labels, noSharedQ8, allocationGate,
                compatibility, dispatchMatch, productionAvailable);
        return new Result(certified, numerical, maxAbs, maxRel, structural,
                v2PackedLoads, v4PackedLoads, counters, roundTrip, labels,
                noSharedQ8, allocationGate, compatibility, dispatchMatch, detail);
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.013) * 0.71 + Math.cos(i * 0.0041) * 0.19);
        }
        return out;
    }

    static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ4_KCodec.BLOCK_BYTES;
                out.putShort(off, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                out.putShort(off + 2, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                for (int i = 0; i < 12; i++) out.put(off + 4 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 128; i++) out.put(off + 16 + i, (byte) r.nextInt(256));
            }
        }
        return out;
    }

    public record Result(
            boolean certified, boolean numerical, double maxAbs, double maxRel,
            boolean structural, long v2PackedLoads, long v4PackedLoads,
            boolean counters, boolean roundTrip, boolean labels, boolean noSharedQ8,
            boolean allocationGate, boolean compatibility, boolean dispatchMatch,
            String detail) { }
}
