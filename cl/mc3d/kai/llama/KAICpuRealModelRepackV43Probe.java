package cl.mc3d.kai.llama;

import java.util.List;

/**
 * V6.32.0 CPU-only certification for the production-real Q4_K 8x8 repack
 * challenger. This probe certifies selection/persistence semantics; numerical
 * arithmetic remains covered by KAIQ4K8x8RepackProbe and the real model A/B is
 * performed by KAICpuThreadAutotuner during model load.
 */
public final class KAICpuRealModelRepackV43Probe {

    public Result certify() {
        List<String> labels = KAICpuThreadAutotuner.jointConfigLabelsV43ForProbe();
        boolean labelsOk = labels.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                "R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED"));

        String repackQ4 = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG);
        String q6Q8 = KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);
        boolean labelRoundTrip = "R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG,
                        KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED));
        boolean shared = KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG,
                KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);
        boolean modePersistence = KAIQ4_KCodec.modeName(
                KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG).equals(
                        KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(repackQ4))
                && KAIQ6_KCodec.modeName(KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED).equals(
                        KAICpuThreadAutotuner.q6ModeNameRoundTripForProbe(q6Q8));
        boolean compatibility = KAICpuAutotuneProfileStore.COMPATIBILITY
                .startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("REAL_MODEL_Q4_REPACK8X8_LOWREG_AB_PROBE_ONLY")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("GROUP_SHARED_Q8_Q4_Q6");
        boolean enabledByDefault = KAICpuThreadAutotuner.realModelRepackCandidateEnabled();
        // The system property is a supported diagnostic kill-switch; turning
        // it off must not make startup certification fail. The probe reports
        // its state but certifies the implementation/round-trip semantics.
        boolean certified = labelsOk && labelRoundTrip && shared
                && modePersistence && compatibility;
        String detail = String.format(java.util.Locale.ROOT,
                "configs=%s label=%s shared=%s modeRoundTrip=%s compat=%s enabled=%s",
                labels, labelRoundTrip, shared, modePersistence, compatibility, enabledByDefault);
        return new Result(certified, labelsOk, labelRoundTrip, shared,
                modePersistence, compatibility, enabledByDefault, detail);
    }

    public record Result(
            boolean certified,
            boolean labels,
            boolean labelRoundTrip,
            boolean sharedQ8,
            boolean modePersistence,
            boolean compatibility,
            boolean enabledByDefault,
            String detail) { }
}
