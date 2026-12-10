package cl.mc3d.kai.llama;

import java.util.List;

/** V6.32.0 certification for joint Q4+Q6 full-decode configuration tuning. */
public final class KAICpuJointConfigV42Probe {

    public Result certify() {
        List<String> labels = KAICpuThreadAutotuner.jointConfigLabelsForProbe();
        boolean labelsOk = labels.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED"));
        boolean sharedLabel = "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED));
        boolean persistentLabels = "D_FMA2_FMA4".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.FMA2, KAIQ6_KCodec.DecodeMode.FMA4))
                && "A_VECTOR_F32_FMA4".equals(
                        KAICpuThreadAutotuner.jointConfigLabelForProbe(
                                KAIQ4_KCodec.DecodeMode.VECTOR, KAIQ6_KCodec.DecodeMode.FMA4))
                && "B_Q4_Q8_1RED_FMA4".equals(
                        KAICpuThreadAutotuner.jointConfigLabelForProbe(
                                KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED,
                                KAIQ6_KCodec.DecodeMode.FMA4))
                && sharedLabel;
        boolean shared = KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED,
                KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);
        boolean nonShared = !KAICpuThreadAutotuner.jointConfigSharedForProbe(
                KAIQ4_KCodec.DecodeMode.VECTOR,
                KAIQ6_KCodec.DecodeMode.FMA4);

        KAICpuKernelPairedStability.Evaluation sharedWinner =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 101, 100, 102, 99},
                        new double[]{88, 89, 90, 89, 88}, 0.03);
        KAICpuKernelPairedStability.Evaluation noisy =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 100, 100, 100, 100},
                        new double[]{80, 120, 80, 120, 80}, 0.03);
        boolean policy = sharedWinner.stableChallenger()
                && sharedWinner.challengerWins() == 5
                && sharedWinner.medianRatio() > 1.03
                && !noisy.stableChallenger();
        boolean compatibility = KAICpuAutotuneProfileStore.COMPATIBILITY
                .startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("JOINT_Q4_Q6_CONFIG_TOURNAMENT")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("FULL_DECODE_PAIRED_STABILITY")
                && KAICpuAutotuneProfileStore.COMPATIBILITY
                        .contains("GROUP_SHARED_Q8_Q4_Q6");
        boolean certified = labelsOk && persistentLabels && shared && nonShared
                && policy && compatibility;
        String detail = String.format(java.util.Locale.ROOT,
                "configs=%s shared=%s sharedWins=%d/%d ratio=%.4f noisyStable=%s compat=%s",
                labels, shared, sharedWinner.challengerWins(), sharedWinner.totalPairs(),
                sharedWinner.medianRatio(), noisy.stableChallenger(), compatibility);
        return new Result(certified, labelsOk, shared, policy, compatibility, detail);
    }

    public record Result(boolean certified, boolean labels, boolean sharedQ8,
                         boolean policy, boolean compatibility, String detail) { }
}
