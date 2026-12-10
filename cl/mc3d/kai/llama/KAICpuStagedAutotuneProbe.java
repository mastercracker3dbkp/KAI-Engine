package cl.mc3d.kai.llama;

import java.util.List;

/** V6.32.0 certification for staged tuning, near-tie, and Q4 confirmation policy. */
public final class KAICpuStagedAutotuneProbe {

    public Result certify() {
        int[] candidates = {14, 15, 16};

        int decodeNearTie = KAICpuThreadAutotuner.decodeTieCandidateForProbe(
                16,
                candidates,
                new double[][] {
                    {103.0, 104.0, 105.0},
                    {101.0, 101.5, 102.0},
                    {100.0, 100.5, 101.0}
                },
                0.03);

        int decodeClearWin = KAICpuThreadAutotuner.decodeTieCandidateForProbe(
                16,
                candidates,
                new double[][] {
                    {108.0, 109.0, 110.0},
                    {105.0, 106.0, 107.0},
                    {100.0, 100.5, 101.0}
                },
                0.03);

        int prefillNearTie = KAICpuThreadAutotuner.prefillTieCandidateForProbe(
                16,
                candidates,
                new double[][] {
                    {104.0, 105.0, 106.0},
                    {100.0, 100.5, 101.0},
                    {101.0, 101.5, 102.0}
                },
                0.03);

        List<Integer> staged = KAICpuThreadAutotuner.candidateThreadsForProbe(16);
        boolean q4Confirm38Pct = KAICpuThreadAutotuner.q4ConfirmationNeededForProbe(1197.642, 1243.311);
        boolean q4Skip6Pct = !KAICpuThreadAutotuner.q4ConfirmationNeededForProbe(1000.0, 1060.0);
        boolean certified = decodeNearTie == 15
                && decodeClearWin == 16
                && prefillNearTie == 16
                && !staged.isEmpty()
                && staged.stream().allMatch(v -> v >= 2 && v <= 16)
                && KAICpuThreadAutotuner.nearTieFraction() >= 0.0
                && KAICpuThreadAutotuner.nearTieFraction() <= 0.20
                && q4Confirm38Pct
                && q4Skip6Pct
                && KAICpuThreadAutotuner.q4ConfirmSamples() >= 3
                && KAICpuThreadAutotuner.q4ConfirmWarmups() >= 1;

        return new Result(
                certified,
                decodeNearTie,
                decodeClearWin,
                prefillNearTie,
                staged.toString(),
                KAICpuThreadAutotuner.nearTiePercent(),
                certified ? "staged candidates + N-1/N near-tie + Q4 fastest-challenger confirmation policy certified"
                        : "staged autotune policy mismatch");
    }

    public record Result(
            boolean certified,
            int decodeNearTieWinner,
            int decodeClearWinner,
            int prefillNearTieWinner,
            String candidateThreads,
            double nearTiePercent,
            String detail) { }
}
