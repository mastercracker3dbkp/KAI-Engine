package cl.mc3d.kai.llama;

/** V6.32.0 certification for production-real paired Q4/Q6 kernel stability policy. */
public final class KAICpuKernelStabilityV41Probe {

    public Result certify() {
        KAICpuKernelPairedStability.Evaluation clearChallenger =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 101, 99, 100, 102},
                        new double[]{88, 90, 89, 91, 90}, 0.03);
        KAICpuKernelPairedStability.Evaluation nearTie =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 100, 100, 100, 100},
                        new double[]{98.5, 99.0, 98.8, 99.2, 98.9}, 0.03);
        KAICpuKernelPairedStability.Evaluation inconsistent =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 100, 100, 100, 100},
                        new double[]{80, 120, 80, 120, 80}, 0.03);
        KAICpuKernelPairedStability.Evaluation highDispersion =
                KAICpuKernelPairedStability.evaluateForProbe(
                        new double[]{100, 100, 100, 100, 100},
                        new double[]{90, 99, 70, 140, 85}, 0.03);

        java.util.concurrent.atomic.AtomicBoolean challengerMode =
                new java.util.concurrent.atomic.AtomicBoolean(false);
        java.util.concurrent.atomic.AtomicInteger incIndex = new java.util.concurrent.atomic.AtomicInteger();
        java.util.concurrent.atomic.AtomicInteger chalIndex = new java.util.concurrent.atomic.AtomicInteger();
        long[] incNs = {100,100,100,100,100,100,100,100,100,100,100,100};
        long[] chalNs = {90,90,90,90,80,120,80,120,80,80,80,80,80,80};
        KAICpuKernelPairedStability.Result confirmed = KAICpuKernelPairedStability.compare(
                "INC", "CHAL",
                () -> challengerMode.set(false),
                () -> challengerMode.set(true),
                () -> challengerMode.get()
                        ? chalNs[Math.min(chalIndex.getAndIncrement(), chalNs.length - 1)] * 1_000_000L
                        : incNs[Math.min(incIndex.getAndIncrement(), incNs.length - 1)] * 1_000_000L,
                0.03);

        boolean policy = clearChallenger.stableChallenger()
                && clearChallenger.challengerWins() == 5
                && nearTie.nearTie()
                && !nearTie.stableChallenger()
                && inconsistent.challengerWins() == 3
                && !inconsistent.stableChallenger()
                && highDispersion.challengerWins() == 4
                && highDispersion.madFraction() > KAICpuKernelPairedStability.MAX_MAD_FRACTION
                && !highDispersion.stableChallenger()
                && confirmed.confirmationRan()
                && confirmed.challengerSelected()
                && confirmed.totalPairs() == KAICpuKernelPairedStability.PAIRS
                        + KAICpuKernelPairedStability.CONFIRM_PAIRS
                && confirmed.challengerWins() >= 6;
        boolean topology = "FULL_DECODE_TOPOLOGY".equals(KAICpuThreadAutotuner.q4StabilityScope())
                && "FULL_DECODE_TOPOLOGY_WITH_SELECTED_Q4".equals(KAICpuThreadAutotuner.q6StabilityScope());
        boolean configuration = KAICpuThreadAutotuner.kernelStabilityWarmups() >= 2
                && KAICpuThreadAutotuner.kernelStabilityPairs() >= 5
                && KAICpuThreadAutotuner.kernelStabilityConfirmPairs() >= 3
                && KAICpuThreadAutotuner.kernelStabilityMinWinPercent() >= 75.0
                && KAICpuThreadAutotuner.kernelStabilityMaxMadPercent() > 0.0;
        boolean compatibility = KAICpuAutotuneProfileStore.COMPATIBILITY.startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("FULL_DECODE_PAIRED_STABILITY")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("PAIR_5_CONFIRM3_MAD");
        boolean certified = policy && topology && configuration && compatibility;
        String detail = String.format(java.util.Locale.ROOT,
                "pairs=%d confirm=%d warmups=%d minWins=%.1f%% maxMad=%.1f%% clearWins=%d clearRatio=%.4f nearTie=%s inconsistentWins=%d highMad=%.3f%% confirmRan=%s confirmWins=%d/%d topology=%s/%s",
                KAICpuThreadAutotuner.kernelStabilityPairs(),
                KAICpuThreadAutotuner.kernelStabilityConfirmPairs(),
                KAICpuThreadAutotuner.kernelStabilityWarmups(),
                KAICpuThreadAutotuner.kernelStabilityMinWinPercent(),
                KAICpuThreadAutotuner.kernelStabilityMaxMadPercent(),
                clearChallenger.challengerWins(), clearChallenger.medianRatio(),
                nearTie.nearTie(), inconsistent.challengerWins(),
                highDispersion.madFraction() * 100.0,
                confirmed.confirmationRan(), confirmed.challengerWins(), confirmed.totalPairs(),
                KAICpuThreadAutotuner.q4StabilityScope(),
                KAICpuThreadAutotuner.q6StabilityScope());
        return new Result(certified, policy, topology, configuration, compatibility, detail);
    }

    public record Result(boolean certified, boolean policy, boolean topology,
                         boolean configuration, boolean compatibility, String detail) { }
}
