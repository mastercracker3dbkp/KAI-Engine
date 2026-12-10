package cl.mc3d.kai.llama;

/**
 * V6.32.0 structural certification for persistent-profile selected-kernel
 * warm-up. The real-model timing is intentionally left to the user's Java-25
 * run; this probe verifies gating, bounded pass configuration, profile
 * compatibility, and that prefill diagnostics can be reset before production.
 */
public final class KAICpuPersistentProfileWarmupV53Probe {

    public Result certify() {
        boolean enabled = KAICpuThreadAutotuner.profileHitWarmupEnabled();
        int prefillPasses = KAICpuThreadAutotuner.profileHitWarmupPrefillPasses();
        int decodePasses = KAICpuThreadAutotuner.profileHitWarmupDecodePasses();
        boolean bounds = prefillPasses >= 0 && prefillPasses <= 24
                && decodePasses >= 0 && decodePasses <= 16;
        boolean expectedHit = enabled && (prefillPasses > 0 || decodePasses > 0);
        boolean gating = KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(true) == expectedHit
                && !KAICpuThreadAutotuner.profileHitWarmupPolicyForProbe(false);

        KAIQ4KBatchMatmulVectorKernel.resetStats();
        KAIQ4KBatchVectorUnpackReuseKernel.resetStats();
        KAIQ4KBatchFeatureVectorKernel.resetStats();
        boolean countersZero = KAIQ4KBatchMatmulVectorKernel.invocations() == 0L
                && KAIQ4KBatchVectorUnpackReuseKernel.invocations() == 0L
                && KAIQ4KBatchFeatureVectorKernel.invocations() == 0L;

        String compat = KAICpuAutotuneProfileStore.COMPATIBILITY;
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("PROFILE_HIT_SELECTED_KERNEL_JIT_WARMUP")
                && compat.contains("PREFILL_Q4_N16_VECTOR_UNPACK_REUSE_AUTO");

        boolean certified = bounds && gating && countersZero && compatibility;
        String detail = "enabled=" + enabled
                + " prefillPasses=" + prefillPasses
                + " decodePasses=" + decodePasses
                + " gating=" + gating
                + " countersZero=" + countersZero
                + " compatibility=" + compatibility;
        return new Result(certified, enabled, prefillPasses, decodePasses,
                gating, countersZero, compatibility, detail);
    }

    public record Result(boolean certified, boolean enabled, int prefillPasses,
                         int decodePasses, boolean gating, boolean countersZero,
                         boolean compatibility, String detail) { }
}
