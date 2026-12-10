package cl.mc3d.kai.llama;

import java.util.List;

/** V6.32.0 structural certification for Java-25 Q4_K/Q6_K MemorySegment AUTO. */
public final class KAICpuMemorySegmentV48Probe {
    public Result certify() {
        List<String> auto = KAICpuThreadAutotuner.jointAutoConfigLabelsV48ForProbe();
        boolean productionSet = auto.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4",
                "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED"));
        boolean q6MemoryInAuto = auto.contains("M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
        boolean experimentalExcluded = !auto.contains("E_LLAMA_Q4_KX8_Q8K_FMA4")
                && !auto.contains("R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED");

        String q6Mode = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED);
        boolean q6RoundTrip = q6Mode.equals(KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(q6Mode))
                && KAICpuAutotuneProfileStore.acceptsQ6ModeForProbe(q6Mode);
        boolean configRoundTrip = "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED))
                && KAICpuThreadAutotuner.jointConfigSharedForProbe(
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("JAVA25_TARGET")
                && compat.contains("PRODUCTION_AUTO_DABPMC")
                && compat.contains("Q4_MEMORYSEGMENT_Q8_1RED_AUTO")
                && compat.contains("Q6_MEMORYSEGMENT_Q8_1RED_AUTO")
                && compat.contains("MODEL_TENSOR_MEMORYSEGMENT_PRIMARY")
                && compat.contains("Q6_MEMORYSEGMENT_FIXED_Q4_AB");

        boolean certified = productionSet && q6MemoryInAuto && experimentalExcluded
                && q6RoundTrip && configRoundTrip && compatibility;
        String detail = "auto=" + auto
                + " q6MemoryInAuto=" + q6MemoryInAuto
                + " experimentalExcluded=" + experimentalExcluded
                + " q6Mode=" + q6Mode
                + " q6RoundTrip=" + q6RoundTrip
                + " configRoundTrip=" + configRoundTrip
                + " compat=" + compatibility;
        return new Result(certified, productionSet, q6MemoryInAuto, experimentalExcluded,
                q6RoundTrip, configRoundTrip, compatibility, detail);
    }

    public record Result(boolean certified, boolean productionSet, boolean q6MemoryInAuto,
                         boolean experimentalExcluded, boolean q6RoundTrip,
                         boolean configRoundTrip, boolean compatibility, String detail) { }
}
