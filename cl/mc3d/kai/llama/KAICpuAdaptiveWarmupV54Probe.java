package cl.mc3d.kai.llama;

/**
 * V6.32.0 structural certification for adaptive profile-hit warm-up and
 * symmetric prefill-candidate warm-up. Real-model timing remains the Java-25
 * runtime benchmark's responsibility; this probe validates bounded defaults,
 * deterministic stop logic, and profile compatibility markers.
 */
public final class KAICpuAdaptiveWarmupV54Probe {

    public Result certify() {
        int minPasses = KAICpuThreadAutotuner.profileHitWarmupPrefillMinPasses();
        int maxPasses = KAICpuThreadAutotuner.profileHitWarmupPrefillMaxPasses();
        int stablePasses = KAICpuThreadAutotuner.profileHitWarmupStablePasses();
        double stablePct = KAICpuThreadAutotuner.profileHitWarmupStablePercent();
        int decodePasses = KAICpuThreadAutotuner.profileHitWarmupDecodePasses();
        int candidatePasses = KAICpuThreadAutotuner.prefillCandidateWarmupPasses();

        boolean bounds = minPasses >= 0 && minPasses <= 8
                && maxPasses >= minPasses && maxPasses <= 12
                && stablePasses >= 1 && stablePasses <= 4
                && stablePct >= 0.0 && stablePct <= 100.0
                && decodePasses >= 0 && decodePasses <= 2
                && candidatePasses >= 1 && candidatePasses <= 6;

        // Two consecutive stable deltas appear at passes 4->5 and 5->6.
        double[] converging = {100.0, 76.0, 58.0, 51.0, 49.5, 49.0, 48.8, 48.7};
        int convergingStop = KAICpuThreadAutotuner.adaptiveWarmupStopPassForProbe(
                converging, 3, 8, 0.05, 2);
        boolean adaptiveStops = convergingStop == 6;

        double[] noisy = {100.0, 70.0, 91.0, 62.0, 88.0, 61.0, 85.0, 60.0};
        int noisyStop = KAICpuThreadAutotuner.adaptiveWarmupStopPassForProbe(
                noisy, 3, 8, 0.05, 2);
        boolean maxFallback = noisyStop == 8;

        boolean gating = KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(true)
                == (KAICpuThreadAutotuner.profileHitWarmupEnabled()
                    && (maxPasses > 0 || decodePasses > 0))
                && !KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(false);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("PROFILE_HIT_ADAPTIVE_PREFILL_STOP")
                && compat.contains("PREFILL_CANDIDATE_SYMMETRIC_WARMUP")
                && compat.contains("PREFILL_Q4_N16_VECTOR_UNPACK_REUSE_AUTO");

        boolean certified = bounds && adaptiveStops && maxFallback && gating && compatibility;
        String detail = "min=" + minPasses
                + " max=" + maxPasses
                + " stablePct=" + stablePct
                + " stablePasses=" + stablePasses
                + " decodePasses=" + decodePasses
                + " candidatePasses=" + candidatePasses
                + " convergingStop=" + convergingStop
                + " noisyStop=" + noisyStop
                + " gating=" + gating
                + " compatibility=" + compatibility;
        return new Result(certified, bounds, adaptiveStops, maxFallback,
                gating, compatibility, detail);
    }

    public record Result(boolean certified, boolean bounds,
                         boolean adaptiveStops, boolean maxFallback,
                         boolean gating, boolean compatibility,
                         String detail) { }
}
