package cl.mc3d.kai.llama;

/** V6.32.0 contract probe for the protected Q4-V4 + physical Q6 recovery C2 gate. */
public final class KAICpuTargetedC2AllocationGateV62113Probe {
    public Result certify() {
        String q4 = "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
        String q6 = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
        String q6Recovery = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY";
        boolean historicalPersistedPolicy =
                KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6);
        boolean historicalRecoveryStillExcluded =
                !KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6Recovery);
        boolean activeRegularProtected =
                KAICpuThreadAutotuner.profileHitBestHistoryActiveC2PolicyForProbe(q4, q6);
        boolean activeRecoveryProtected =
                KAICpuThreadAutotuner.profileHitBestHistoryActiveC2PolicyForProbe(q4, q6Recovery);
        boolean gateEnabled = KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2Enabled();
        boolean rowsRaised = KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2MicroRows() >= 512;
        boolean bounded = KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2MaxPasses() >= 1
                && KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2MaxPasses() <= 8;
        boolean allocationGate = KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2AllocationBytesPerRow() <= 1.0;
        boolean profileReused = KAICpuThreadAutotuner.persistentProfileCompatibility().startsWith("V6.32.0-P1|");
        boolean modeTagged = KAICpuThreadAutotuner.MODE.contains("TARGETED_C2_ALLOCATION_GATE_V62113");
        boolean certified = historicalPersistedPolicy && historicalRecoveryStillExcluded
                && activeRegularProtected && activeRecoveryProtected && gateEnabled
                && rowsRaised && bounded && allocationGate && profileReused && modeTagged;
        String detail = "historicalPersistedPolicy=" + historicalPersistedPolicy
                + " historicalRecoveryStillExcluded=" + historicalRecoveryStillExcluded
                + " activeRegularProtected=" + activeRegularProtected
                + " activeRecoveryProtected=" + activeRecoveryProtected
                + " gateEnabled=" + gateEnabled
                + " rows=" + KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2MicroRows()
                + " maxPasses=" + KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2MaxPasses()
                + " allocationGate=" + KAICpuThreadAutotuner.profileHitBestHistoryTargetedC2AllocationBytesPerRow()
                + " profileReused=" + profileReused
                + " modeTagged=" + modeTagged;
        return new Result(certified, detail);
    }

    public record Result(boolean certified, String detail) { }
}
