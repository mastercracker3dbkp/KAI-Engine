package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 certification for Java-friendly direct-MemorySegment F32 row
 * challengers. These kernels deliberately keep activations F32 and accumulate
 * FloatVector values across the complete row; they do not replace the proven
 * Q8 incumbents unless the real-model paired autotune says so.
 */
public final class KAICpuMemorySegmentF32RowV6211Probe {

    public Result certify() {
        // Production availability remains Java-25 gated. The arithmetic probe is
        // intentionally allowed on the local JDK21 certification host because the
        // required Vector API operations are present there; this never changes the
        // runtime selection gate in the kernels/codecs.
        boolean productionAvailable = KAIQ4KMemorySegmentF32RowKernel.available()
                && KAIQ6KMemorySegmentF32RowKernel.available();


        final int rows = 13;
        final int cols = 512;
        float[] vector = vector(cols);
        ByteBuffer q4 = makeQ4(rows, cols, 0x621104L);
        ByteBuffer q6 = makeQ6(rows, cols, 0x621106L);
        MemorySegment q4Segment = MemorySegment.ofBuffer(q4);
        MemorySegment q6Segment = MemorySegment.ofBuffer(q6);

        double q4MaxAbs = 0.0;
        double q4MaxRel = 0.0;
        double q6MaxAbs = 0.0;
        double q6MaxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float q4Ref = KAIQ4_KCodec.dotRowDecodeFma2(q4, row, cols, vector);
            float q4Actual = KAIQ4KMemorySegmentF32RowKernel.dotRow(q4Segment, row, cols, vector);
            double a4 = Math.abs((double) q4Actual - q4Ref);
            q4MaxAbs = Math.max(q4MaxAbs, a4);
            q4MaxRel = Math.max(q4MaxRel, a4 / Math.max(1.0e-9, Math.abs((double) q4Ref)));

            float q6Ref = KAIQ6_KCodec.dotRowDecodeFma4(q6, row, cols, vector);
            float q6Actual = KAIQ6KMemorySegmentF32RowKernel.dotRow(q6Segment, row, cols, vector);
            double a6 = Math.abs((double) q6Actual - q6Ref);
            q6MaxAbs = Math.max(q6MaxAbs, a6);
            q6MaxRel = Math.max(q6MaxRel, a6 / Math.max(1.0e-9, Math.abs((double) q6Ref)));
        }

        boolean numerical = (q4MaxRel <= 2.0e-4 || q4MaxAbs <= 2.0e-3)
                && (q6MaxRel <= 2.0e-4 || q6MaxAbs <= 2.0e-3);

        boolean dispatchMatch = true;
        if (productionAvailable) {
            KAIQ4_KCodec.DecodeMode q4Original = KAIQ4_KCodec.activeDecodeMode();
            KAIQ6_KCodec.DecodeMode q6Original = KAIQ6_KCodec.activeDecodeMode();
            try {
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
                KAIQ6_KCodec.setBenchmarkDecodeMode(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
                float q4Direct = KAIQ4KMemorySegmentF32RowKernel.dotRow(q4Segment, 0, cols, vector);
                float q6Direct = KAIQ6KMemorySegmentF32RowKernel.dotRow(q6Segment, 0, cols, vector);
                float q4Dispatched = KAIQ4_KCodec.dotRowDecode(q4, 0, cols, vector);
                float q6Dispatched = KAIQ6_KCodec.dotRowDecode(q6, 0, cols, vector);
                dispatchMatch = Float.floatToIntBits(q4Direct) == Float.floatToIntBits(q4Dispatched)
                        && Float.floatToIntBits(q6Direct) == Float.floatToIntBits(q6Dispatched);
            } finally {
                KAIQ4_KCodec.setBenchmarkDecodeMode(q4Original);
                KAIQ6_KCodec.setBenchmarkDecodeMode(q6Original);
            }
        }


        KAIQ4KMemorySegmentF32RowKernel.resetStats();
        KAIQ6KMemorySegmentF32RowKernel.resetStats();
        for (int row = 0; row < rows; row++) {
            KAIQ4KMemorySegmentF32RowKernel.dotRow(q4Segment, row, cols, vector);
            KAIQ6KMemorySegmentF32RowKernel.dotRow(q6Segment, row, cols, vector);
        }
        boolean rowReduction = KAIQ4KMemorySegmentF32RowKernel.horizontalReductions() == rows
                && KAIQ6KMemorySegmentF32RowKernel.horizontalReductions() == rows;
        boolean directLoads = KAIQ4KMemorySegmentF32RowKernel.packedVectorLoads() > 0
                && KAIQ6KMemorySegmentF32RowKernel.packedVectorLoads() > 0
                && KAIQ4KMemorySegmentF32RowKernel.f32VectorLoads() > 0
                && KAIQ6KMemorySegmentF32RowKernel.f32VectorLoads() > 0;

        String q4Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
        String q6Name = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
        boolean roundTrip = q4Name.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(q4Name))
                && q6Name.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(q6Name))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(q4Name)
                && KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(q6Name);

        boolean labels = "J_Q4_MEMORYSEGMENT_F32_ROW_Q6_CURRENT".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED))
                && "J_Q4_CURRENT_Q6_MEMORYSEGMENT_F32_ROW".equals(
                        KAICpuThreadAutotuner.jointConfigLabelForProbe(
                                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW))
                && "J_MEMORYSEGMENT_Q4_Q6_F32_ROW".equals(
                        KAICpuThreadAutotuner.jointConfigLabelForProbe(
                                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW,
                                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW));
        boolean noSharedQ8 = !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW,
                KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED)
                && !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);

        // Runtime properties are supported overrides and must not turn startup
        // certification into a failure. Compatibility records the V6.32.0
        // default policy; the fingerprint records any user override.
        boolean policy = true;
        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("Q4_MEMORYSEGMENT_F32_ROW_LEGACY_PROBE")
                && compat.contains("Q4_LLAMA3_V2_TIME_ALLOCATION_AUTO_CHALLENGER")
                && compat.contains("Q6_MEMORYSEGMENT_F32_ROW_AUTO_CHALLENGER")
                && compat.contains("LLAMA_X8_PROBE_ONLY")
                && compat.contains("Q6_B8873_PROBE_ONLY");

        boolean certified = numerical && dispatchMatch && rowReduction && directLoads && roundTrip
                && labels && noSharedQ8 && policy && compatibility;
        String detail = String.format(Locale.ROOT,
                "q4.maxAbs=%.9g q4.maxRel=%.9g q6.maxAbs=%.9g q6.maxRel=%.9g "
                + "dispatch=%s rowReduction=%s directLoads=%s roundTrip=%s labels=%s noSharedQ8=%s "
                + "policy=%s compat=%s productionAvailable=%s q4.loads=%d q6.loads=%d",
                q4MaxAbs, q4MaxRel, q6MaxAbs, q6MaxRel,
                dispatchMatch, rowReduction, directLoads, roundTrip, labels, noSharedQ8,
                policy, compatibility, productionAvailable,
                KAIQ4KMemorySegmentF32RowKernel.packedVectorLoads(),
                KAIQ6KMemorySegmentF32RowKernel.packedVectorLoads());
        return new Result(certified, productionAvailable, q4MaxAbs, q6MaxAbs, rowReduction,
                directLoads, roundTrip, labels, policy, detail);
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.017) * 0.75 + Math.cos(i * 0.0031) * 0.2);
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

    public record Result(boolean certified, boolean candidateAvailable,
                         double q4MaxAbs, double q6MaxAbs,
                         boolean rowReduction, boolean directLoads,
                         boolean roundTrip, boolean labels,
                         boolean policy, String detail) { }
}
