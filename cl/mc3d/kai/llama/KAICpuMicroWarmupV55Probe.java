package cl.mc3d.kai.llama;

/**
 * V6.32.0 structural certification for profile-hit real-tensor micro JIT
 * warm-up plus short adaptive representative validation and bounded decode
 * micro warm-up. Real-model timing remains the Java-25 runtime benchmark's
 * responsibility.
 */
public final class KAICpuMicroWarmupV55Probe {

    public Result certify() {
        int prefillMicroRows = KAICpuThreadAutotuner.profileHitWarmupPrefillMicroRows();
        int prefillMicroRepetitions =
                KAICpuThreadAutotuner.profileHitWarmupPrefillMicroRepetitions();
        int minPasses = KAICpuThreadAutotuner.profileHitWarmupPrefillMinPasses();
        int maxPasses = KAICpuThreadAutotuner.profileHitWarmupPrefillMaxPasses();
        int stablePasses = KAICpuThreadAutotuner.profileHitWarmupStablePasses();
        double stablePct = KAICpuThreadAutotuner.profileHitWarmupStablePercent();
        int decodeMicroPasses = KAICpuThreadAutotuner.profileHitWarmupDecodeMicroPasses();
        int decodeMicroRows = KAICpuThreadAutotuner.profileHitWarmupDecodeMicroRows();

        boolean bounds = prefillMicroRows >= 16 && prefillMicroRows <= 512
                && prefillMicroRepetitions >= 1 && prefillMicroRepetitions <= 12
                && minPasses >= 0 && minPasses <= 4
                && maxPasses >= minPasses && maxPasses <= 8
                && stablePasses >= 1 && stablePasses <= 3
                && stablePct >= 0.0 && stablePct <= 100.0
                && decodeMicroPasses >= 0 && decodeMicroPasses <= 2
                && decodeMicroRows >= 16 && decodeMicroRows <= 512;

        // With a successful micro JIT trigger, two hot representative passes
        // are enough to establish one <=5% stable transition.
        int hotStop = KAICpuThreadAutotuner.adaptiveWarmupStopPassForProbe(
                new double[] {205.0, 198.0, 199.0, 198.5}, 2, 4, 0.05, 1);
        boolean hotStopsAtTwo = hotStop == 2;

        // If the micro trigger was insufficient, a remaining cold first pass is
        // rejected and the validator continues until the following hot pair.
        int coldLeakStop = KAICpuThreadAutotuner.adaptiveWarmupStopPassForProbe(
                new double[] {1800.0, 205.0, 198.0, 199.0}, 2, 4, 0.05, 1);
        boolean coldLeakProtected = coldLeakStop == 3;

        boolean gating = KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(true)
                == (KAICpuThreadAutotuner.profileHitWarmupEnabled()
                    && (maxPasses > 0 || decodeMicroPasses > 0))
                && !KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(false);

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("PROFILE_HIT_MICRO_JIT_REAL_TENSOR_PREFIX")
                && compat.contains("PROFILE_HIT_ADAPTIVE_PREFILL_VALIDATION")
                && compat.contains("PROFILE_HIT_DECODE_MICRO_PASS")
                && compat.contains("PREFILL_CANDIDATE_SYMMETRIC_WARMUP")
                && compat.contains("PREFILL_Q4_N16_VECTOR_UNPACK_REUSE_AUTO");

        boolean certified = bounds && hotStopsAtTwo && coldLeakProtected
                && gating && compatibility;
        String detail = "prefillMicroRows=" + prefillMicroRows
                + " prefillMicroRepetitions=" + prefillMicroRepetitions
                + " min=" + minPasses
                + " max=" + maxPasses
                + " stablePct=" + stablePct
                + " stablePasses=" + stablePasses
                + " decodeMicroPasses=" + decodeMicroPasses
                + " decodeMicroRows=" + decodeMicroRows
                + " hotStop=" + hotStop
                + " coldLeakStop=" + coldLeakStop
                + " gating=" + gating
                + " compatibility=" + compatibility;
        return new Result(certified, bounds, hotStopsAtTwo, coldLeakProtected,
                gating, compatibility, detail);
    }

    public record Result(boolean certified, boolean bounds,
                         boolean hotStopsAtTwo, boolean coldLeakProtected,
                         boolean gating, boolean compatibility,
                         String detail) { }
}
