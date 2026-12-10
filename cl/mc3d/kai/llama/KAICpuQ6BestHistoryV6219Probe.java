package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 certification for the best-of-history Q6 recovery lane.
 *
 * The candidate is an isolated class-identity copy of the exact V6.32.0
 * MemorySegment/F32 Q6 row kernel.  Its purpose is not to change arithmetic;
 * it gives HotSpot a fresh compilation identity and restores the historical
 * 1x128 decode micro-warmup before a real-model time/allocation A/B.
 */
public final class KAICpuQ6BestHistoryV6219Probe {
    public static void main(String[] args) {
        Result result = new KAICpuQ6BestHistoryV6219Probe().certify();
        System.out.println(result.detail());
        if (!result.certified()) throw new IllegalStateException(result.detail());
    }

    public Result certify() {
        boolean productionAvailable = KAIQ6KMemorySegmentF32RowKernel.available()
                && KAIQ6KMemorySegmentF32RowV6213Kernel.available();
        boolean numerical = true;
        boolean dispatch = true;
        double maxAbs = 0.0;
        double maxRel = 0.0;

        if (productionAvailable) {
            final int rows = 17;
            final int cols = 512;
            float[] vector = vector(cols);
            ByteBuffer q6 = makeQ6(rows, cols, 0x621913L);
            MemorySegment segment = MemorySegment.ofBuffer(q6);
            for (int row = 0; row < rows; row++) {
                float incumbent = KAIQ6KMemorySegmentF32RowKernel.dotRow(segment, row, cols, vector);
                float recovered = KAIQ6KMemorySegmentF32RowV6213Kernel.dotRow(segment, row, cols, vector);
                double abs = Math.abs((double) recovered - incumbent);
                maxAbs = Math.max(maxAbs, abs);
                maxRel = Math.max(maxRel, abs / Math.max(1.0e-9, Math.abs((double) incumbent)));
            }
            numerical = maxAbs == 0.0 && maxRel == 0.0;

            KAIQ6_KCodec.DecodeMode original = KAIQ6_KCodec.activeDecodeMode();
            try {
                KAIQ6_KCodec.setBenchmarkDecodeMode(
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);
                float direct = KAIQ6KMemorySegmentF32RowV6213Kernel.dotRow(segment, 0, cols, vector);
                float routed = KAIQ6_KCodec.dotRowDecode(q6, 0, cols, vector);
                dispatch = Float.floatToIntBits(direct) == Float.floatToIntBits(routed);
            } finally {
                KAIQ6_KCodec.setBenchmarkDecodeMode(original);
            }
        }

        String mode = KAIQ6_KCodec.modeName(
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);
        boolean roundTrip = mode.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(mode);
        boolean label = "L3V4_Q4_LLAMA3_F32_BYTE256_Q6_V6213_RECOVERY".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY));
        boolean noSharedQ8 = !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);
        boolean policy = KAICpuThreadAutotuner.q4Llama3V4ProvenBaselineEnabled()
                && KAICpuThreadAutotuner.q6V6213RecoveryAutoChallengerEnabled()
                && KAICpuThreadAutotuner.q6V6213RecoveryWarmupPasses() == 1
                && KAICpuThreadAutotuner.q6V6213RecoveryWarmupRows() == 128;
        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("Q6_V6213_RECOVERY_ISOLATED_CLASS_TIME_ALLOCATION_AUTO_CHALLENGER")
                && compat.contains("Q4_LLAMA3_V4_BYTE256_TIME_ALLOCATION_AUTO_CHALLENGER")
                && compat.contains("Q4_LLAMA3_V4_PROVEN_BASELINE_RETAINED");

        boolean certified = numerical && dispatch && roundTrip && label
                && noSharedQ8 && policy && compatibility;
        String detail = String.format(Locale.ROOT,
                "productionAvailable=%s numerical=%s maxAbs=%.9g maxRel=%.9g dispatch=%s "
                + "roundTrip=%s label=%s noSharedQ8=%s policy1x128=%s compat=%s mode=%s",
                productionAvailable, numerical, maxAbs, maxRel, dispatch,
                roundTrip, label, noSharedQ8, policy, compatibility, mode);
        return new Result(certified, productionAvailable, numerical, maxAbs, maxRel,
                dispatch, roundTrip, label, noSharedQ8, policy, compatibility, detail);
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.011) * 0.73 + Math.cos(i * 0.0037) * 0.21);
        }
        return out;
    }

    private static ByteBuffer makeQ6(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) r.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (r.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    public record Result(
            boolean certified, boolean productionAvailable, boolean numerical,
            double maxAbs, double maxRel, boolean dispatch, boolean roundTrip,
            boolean label, boolean noSharedQ8, boolean policy,
            boolean compatibility, String detail) { }
}
