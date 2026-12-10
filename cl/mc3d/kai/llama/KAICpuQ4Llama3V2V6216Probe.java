package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for the flattened llama3.java-style Q4_K challenger. */
public final class KAICpuQ4Llama3V2V6216Probe {
    public static void main(String[] args) {
        Result result = new KAICpuQ4Llama3V2V6216Probe().certify();
        System.out.println(result.detail());
        if (!result.certified()) throw new IllegalStateException(result.detail());
    }

    public Result certify() {
        final int rows = 17;
        final int cols = 512;
        float[] vector = vector(cols);
        ByteBuffer q4 = makeQ4(rows, cols, 0x621604L);
        MemorySegment segment = MemorySegment.ofBuffer(q4);

        double maxAbs = 0.0;
        double maxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float ref = KAIQ4_KCodec.dotRowDecodeFma2(q4, row, cols, vector);
            float actual = KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRow(segment, row, cols, vector);
            double abs = Math.abs((double) actual - ref);
            maxAbs = Math.max(maxAbs, abs);
            maxRel = Math.max(maxRel, abs / Math.max(1.0e-9, Math.abs((double) ref)));
        }
        boolean numerical = maxRel <= 2.0e-4 || maxAbs <= 2.0e-3;

        boolean productionAvailable = KAIQ4KMemorySegmentF32Llama3V2Kernel.available();
        boolean counters = true;
        if (productionAvailable) {
            KAIQ4KMemorySegmentF32Llama3V2Kernel.resetStats();
            float[] out = new float[rows];
            KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRows(segment, 0, rows, cols, vector, out);
            long blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
            counters = KAIQ4KMemorySegmentF32Llama3V2Kernel.rowCalls() == rows
                    && KAIQ4KMemorySegmentF32Llama3V2Kernel.packedVectorLoads() == rows * blocks * 8L
                    && KAIQ4KMemorySegmentF32Llama3V2Kernel.f32VectorLoads() == rows * blocks * 32L
                    && KAIQ4KMemorySegmentF32Llama3V2Kernel.horizontalReductions() == rows;
        }

        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2);
        boolean roundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(mode);
        boolean labels = "L3V2_Q4_LLAMA3_F32_ROW_Q6_F32_ROW".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW));
        boolean noSharedQ8 = !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2,
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);

        // The production rule must reject a faster challenger if allocation is
        // materially worse, and accept it when allocation is equal/better.
        boolean allocationGate = !KAICpuKernelTimeAllocationStability.challengerEligibleForProbe(
                true, 64L * 1024L * 1024L, 256L * 1024L * 1024L)
                && KAICpuKernelTimeAllocationStability.challengerEligibleForProbe(
                        true, 64L * 1024L * 1024L, 63L * 1024L * 1024L)
                && !KAICpuKernelTimeAllocationStability.challengerEligibleForProbe(
                        false, 64L * 1024L * 1024L, 1L);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("Q4_LLAMA3_V2_TIME_ALLOCATION_AUTO_CHALLENGER");

        boolean dispatchMatch = true;
        if (KAIQ4KMemorySegmentF32Llama3V2Kernel.available()) {
            KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
            try {
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2);
                float direct = KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRow(segment, 0, cols, vector);
                float dispatched = KAIQ4_KCodec.dotRowDecode(q4, 0, cols, vector);
                dispatchMatch = Float.floatToIntBits(direct) == Float.floatToIntBits(dispatched);
            } finally {
                KAIQ4_KCodec.setBenchmarkDecodeMode(original);
            }
        }

        boolean certified = numerical && counters && roundTrip && labels && noSharedQ8
                && allocationGate && compatibility && dispatchMatch;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9g maxRel=%.9g counters=%s roundTrip=%s labels=%s noSharedQ8=%s "
                + "allocationGate=%s compat=%s dispatch=%s productionAvailable=%s",
                maxAbs, maxRel, counters, roundTrip, labels, noSharedQ8,
                allocationGate, compatibility, dispatchMatch,
                productionAvailable);
        return new Result(certified, numerical, maxAbs, maxRel, counters,
                roundTrip, labels, noSharedQ8, allocationGate, compatibility,
                dispatchMatch, detail);
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.013) * 0.71 + Math.cos(i * 0.0041) * 0.19);
        }
        return out;
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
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
            boolean counters, boolean roundTrip, boolean labels, boolean noSharedQ8,
            boolean allocationGate, boolean compatibility, boolean dispatchMatch,
            String detail) { }
}
