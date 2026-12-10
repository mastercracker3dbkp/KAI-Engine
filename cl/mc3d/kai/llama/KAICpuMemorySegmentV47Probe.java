package cl.mc3d.kai.llama;

import java.util.List;

/** V6.32.0 structural certification for Java-25 MemorySegment production AUTO. */
public final class KAICpuMemorySegmentV47Probe {

    public Result certify() {
        List<String> auto = KAICpuThreadAutotuner.jointAutoConfigLabelsV47ForProbe();
        boolean productionSet = auto.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED"));
        boolean memorySegmentInAuto = auto.contains("P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4");
        boolean experimentalExcluded = !auto.contains("E_LLAMA_Q4_KX8_Q8K_FMA4")
                && !auto.contains("R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED");

        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED);
        boolean uniqueMode = mode.contains("MEMORYSEGMENT")
                && mode.contains("Q8_K_INT_DOT_AVX2_1RED")
                && !mode.equals(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED));
        boolean roundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode))
                && KAICpuAutotuneProfileStore.acceptsQ4ModeForProbe(mode)
                && "MEMORYSEGMENT_Q8_AVX2_1RED".equals(KAICpuThreadAutotuner.q4ShortModeForProbe(mode));
        boolean configRoundTrip = "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.FMA4))
                && !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.FMA4);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("JAVA25_TARGET")
                && compat.contains("PRODUCTION_AUTO_DABPMC")
                && compat.contains("Q4_MEMORYSEGMENT_Q8_1RED_AUTO")
                && compat.contains("MODEL_TENSOR_MEMORYSEGMENT_PRIMARY")
                && compat.contains("MEMORYSEGMENT_Q8_HEAP_VIEW");

        boolean certified = productionSet && memorySegmentInAuto && experimentalExcluded
                && uniqueMode && roundTrip && configRoundTrip && compatibility;
        String detail = "auto=" + auto
                + " memorySegmentInAuto=" + memorySegmentInAuto
                + " experimentalExcluded=" + experimentalExcluded
                + " mode=" + mode
                + " roundTrip=" + roundTrip
                + " configRoundTrip=" + configRoundTrip
                + " compat=" + compatibility;
        return new Result(certified, productionSet, memorySegmentInAuto,
                experimentalExcluded, uniqueMode, roundTrip, configRoundTrip, compatibility, detail);
    }

    public record Result(
            boolean certified,
            boolean productionSet,
            boolean memorySegmentInAuto,
            boolean experimentalExcluded,
            boolean uniqueMode,
            boolean roundTrip,
            boolean configRoundTrip,
            boolean compatibility,
            String detail) { }
}
