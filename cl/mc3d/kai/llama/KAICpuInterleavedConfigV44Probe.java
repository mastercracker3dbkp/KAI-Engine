package cl.mc3d.kai.llama;

import java.util.List;

/** V6.32.0 certification for path-independent interleaved decode ranking. */
public final class KAICpuInterleavedConfigV44Probe {

    public Result certify() {
        List<String> autoLabels = KAICpuThreadAutotuner.jointAutoConfigLabelsV44ForProbe();
        boolean autoSet = autoLabels.equals(List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED"))
                && !autoLabels.contains("R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED");

        String[] labelsA = {"D", "A", "B", "C"};
        double[][] samplesA = {
            {101, 100, 99, 100, 100},
            {96, 97, 98, 97, 96},
            {104, 103, 102, 103, 104},
            {90, 91, 89, 90, 90}
        };
        List<String> rankA = KAICpuThreadAutotuner.rankConfigLabelsForProbe(labelsA, samplesA);

        String[] labelsB = {"C", "B", "D", "A"};
        double[][] samplesB = {
            samplesA[3], samplesA[2], samplesA[0], samplesA[1]
        };
        List<String> rankB = KAICpuThreadAutotuner.rankConfigLabelsForProbe(labelsB, samplesB);
        boolean pathIndependent = rankA.equals(List.of("C", "A", "D", "B"))
                && rankB.equals(rankA);

        KAICpuKernelPairedStability.Evaluation top2Confirmation =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 100, 100, 100, 100},
                        new double[]{95, 94, 95, 94, 95}, 0.03);
        boolean pairedPolicy = top2Confirmation.stableChallenger()
                && top2Confirmation.challengerWins() == 5
                && top2Confirmation.medianRatio() > 1.03;

        boolean config = KAICpuThreadAutotuner.decodeConfigRankSamples() >= 5
                && KAICpuThreadAutotuner.decodeConfigRankWarmups() >= 1
                && !KAICpuThreadAutotuner.realModelRepackCandidateEnabled();
        boolean compatibility = KAICpuAutotuneProfileStore.COMPATIBILITY.startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains(
                        "JOINT_Q4_Q6_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("RANK5_ROTATING_ORDER")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains(
                        "REAL_MODEL_Q4_REPACK8X8_LOWREG_AB_PROBE_ONLY");
        boolean certified = autoSet && pathIndependent && pairedPolicy && config && compatibility;
        String detail = String.format(java.util.Locale.ROOT,
                "auto=%s rankA=%s rankB=%s samples=%d warmups=%d pairedWins=%d/%d ratio=%.4f repackAuto=%s repackProbe=%s compat=%s",
                autoLabels, rankA, rankB,
                KAICpuThreadAutotuner.decodeConfigRankSamples(),
                KAICpuThreadAutotuner.decodeConfigRankWarmups(),
                top2Confirmation.challengerWins(), top2Confirmation.totalPairs(),
                top2Confirmation.medianRatio(),
                KAICpuThreadAutotuner.realModelRepackCandidateEnabled(),
                KAICpuThreadAutotuner.realModelRepackProbeEnabled(), compatibility);
        return new Result(certified, autoSet, pathIndependent, pairedPolicy,
                config, compatibility, detail);
    }

    public record Result(
            boolean certified,
            boolean autoSet,
            boolean pathIndependent,
            boolean pairedPolicy,
            boolean configuration,
            boolean compatibility,
            String detail) { }
}
