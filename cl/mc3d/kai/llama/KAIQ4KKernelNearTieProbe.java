package cl.mc3d.kai.llama;

import java.util.Locale;

/**
 * V6.32.0 certification for Q4_K kernel near-tie selection.
 *
 * The stable FMA2 incumbent must win when FMA4 is only marginally faster,
 * while a clear FMA4 improvement beyond the configured tie window must still
 * be allowed to replace it.
 */
public final class KAIQ4KKernelNearTieProbe {

    public Result certify() {
        final double tie = 0.03;

        String marginal = KAICpuThreadAutotuner.q4TieCandidateForProbe(
                1135.940, 1128.137, tie);
        boolean marginalNearTie = KAICpuThreadAutotuner.q4NearTieForProbe(
                1135.940, 1128.137, tie);
        double marginalDelta = KAICpuThreadAutotuner.q4DeltaPercentForProbe(
                1135.940, 1128.137);

        String clearFma4 = KAICpuThreadAutotuner.q4TieCandidateForProbe(
                100.0, 95.0, tie);
        boolean clearFma4NearTie = KAICpuThreadAutotuner.q4NearTieForProbe(
                100.0, 95.0, tie);

        String thresholdFma4 = KAICpuThreadAutotuner.q4TieCandidateForProbe(
                103.0, 100.0, tie);
        boolean thresholdNearTie = KAICpuThreadAutotuner.q4NearTieForProbe(
                103.0, 100.0, tie);

        String fma2Fastest = KAICpuThreadAutotuner.q4TieCandidateForProbe(
                99.0, 100.0, tie);
        boolean fma2NearTie = KAICpuThreadAutotuner.q4NearTieForProbe(
                99.0, 100.0, tie);

        String fma2Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2);
        String fma4Name = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA4);

        boolean certified = marginal.equals(fma2Name)
                && marginalNearTie
                && marginalDelta > 0.60 && marginalDelta < 0.80
                && clearFma4.equals(fma4Name)
                && !clearFma4NearTie
                && thresholdFma4.equals(fma4Name)
                && !thresholdNearTie
                && fma2Fastest.equals(fma2Name)
                && fma2NearTie;

        String detail = String.format(Locale.ROOT,
                "marginal=%s nearTie=%s delta=%.3f%% clearFma4=%s clearNearTie=%s "
                        + "thresholdFma4=%s thresholdNearTie=%s fma2Fastest=%s fma2NearTie=%s",
                marginal, marginalNearTie, marginalDelta,
                clearFma4, clearFma4NearTie, thresholdFma4, thresholdNearTie,
                fma2Fastest, fma2NearTie);

        return new Result(certified, marginal, marginalNearTie, marginalDelta,
                clearFma4, clearFma4NearTie, thresholdFma4, thresholdNearTie,
                fma2Fastest, fma2NearTie, tie * 100.0, detail);
    }

    public record Result(
            boolean certified,
            String marginalWinner,
            boolean marginalNearTie,
            double marginalDeltaPercent,
            String clearFma4Winner,
            boolean clearFma4NearTie,
            String thresholdFma4Winner,
            boolean thresholdNearTie,
            String fma2FastestWinner,
            boolean fma2FastestNearTie,
            double nearTiePercent,
            String detail) { }
}
