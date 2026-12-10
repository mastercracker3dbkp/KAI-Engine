package cl.mc3d.kai.llama;

/** V6.32.0 contract: real-topology-first Q6 regular -> recovery failover. */
public final class KAICpuPhysicalQ6FailoverV62114Probe {
    public Result certify() {
        String q4 = "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
        String q6 = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
        String q6Recovery = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY";
        boolean regularPolicy = KAICpuThreadAutotuner.profileHitPhysicalQ6FailoverPolicyForProbe(q4, q6);
        boolean recoveryNotSource = !KAICpuThreadAutotuner.profileHitPhysicalQ6FailoverPolicyForProbe(q4, q6Recovery);
        boolean fullTopology = KAICpuThreadAutotuner.profileHitBestHistoryFullDecodeEnabled();
        boolean targetedMicroOff = !KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2Enabled();
        boolean forcedPromotionOff = !KAIQ6_KCodec.bestHistoryV6213ProductionPromotionEnabled();
        boolean gate = KAICpuThreadAutotuner.profileHitPhysicalQ6FailoverAllocationBytesPerRow() <= 1.0;
        boolean rejectsKnownBadRecovery = !KAICpuThreadAutotuner.physicalQ6RecoveryWinsForProbe(3697.495, 11092.333);
        boolean acceptsGateRecovery = KAICpuThreadAutotuner.physicalQ6RecoveryWinsForProbe(3697.495, 0.076);
        boolean acceptsMaterialImprovement = KAICpuThreadAutotuner.physicalQ6RecoveryWinsForProbe(11092.333, 7336.909);
        double minPct = KAICpuThreadAutotuner.profileHitPhysicalQ6FailoverMinImprovementPercent();
        boolean boundedImprovement = minPct >= 0.0 && minPct <= 50.0;
        boolean profileReused = KAICpuThreadAutotuner.persistentProfileCompatibility().startsWith("V6.32.0-P1|");
        boolean modeTagged = KAICpuThreadAutotuner.MODE.contains("PHYSICAL_Q6_FAILOVER_V62114");
        boolean certified = regularPolicy && recoveryNotSource && fullTopology
                && targetedMicroOff && forcedPromotionOff && gate
                && rejectsKnownBadRecovery && acceptsGateRecovery && acceptsMaterialImprovement
                && boundedImprovement && profileReused && modeTagged;
        String detail = "regularPolicy=" + regularPolicy
                + " recoveryNotSource=" + recoveryNotSource
                + " fullTopology=" + fullTopology
                + " targetedMicroOff=" + targetedMicroOff
                + " forcedPromotionOff=" + forcedPromotionOff
                + " gate=" + KAICpuThreadAutotuner.profileHitPhysicalQ6FailoverAllocationBytesPerRow()
                + " rejectsKnownBadRecovery=" + rejectsKnownBadRecovery
                + " acceptsGateRecovery=" + acceptsGateRecovery
                + " acceptsMaterialImprovement=" + acceptsMaterialImprovement
                + " minImprovementPct=" + minPct
                + " profileReused=" + profileReused
                + " modeTagged=" + modeTagged;
        return new Result(certified, detail);
    }

    public static void main(String[] args) {
        Result r = new KAICpuPhysicalQ6FailoverV62114Probe().certify();
        System.out.println(r.detail());
        if (!r.certified()) throw new IllegalStateException(r.detail());
    }

    public record Result(boolean certified, String detail) { }
}
