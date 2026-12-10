package cl.mc3d.kai.llama;

/** V6.32.0 certification for one sacrificial all-physical-layer decode warm-up on PROFILE HIT. */
public final class KAICpuBestHistoryFullDecodeWarmupV62111Probe {
    public Result certify() {
        String q4 = "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
        String q6 = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
        String q6Recovery = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY";
        String compat = KAICpuThreadAutotuner.persistentProfileCompatibility();
        String mode = KAICpuThreadAutotuner.MODE;
        boolean pairProtected = KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6);
        boolean recoveryExcluded = !KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6Recovery);
        boolean fullDecode = KAICpuThreadAutotuner.profileHitBestHistoryFullDecodeEnabled();
        boolean microSeedReplaced = KAICpuThreadAutotuner.profileHitBestHistoryDecodeMicroPasses() == 0;
        boolean allocationGuard = KAICpuThreadAutotuner.profileHitBestHistoryFullDecodeAllocationCeilingBytes() == 256L * 1024L * 1024L;
        boolean profileReused = compat.startsWith("V6.32.0-P1|");
        boolean modeTagged = mode.contains("PROFILE_HIT_V62111_SINGLE_FULL_PHYSICAL_DECODE_WARMUP");
        boolean certified = pairProtected && recoveryExcluded && fullDecode
                && microSeedReplaced && allocationGuard && profileReused && modeTagged;
        String detail = "pairProtected=" + pairProtected
                + " recoveryExcluded=" + recoveryExcluded
                + " fullDecode=" + fullDecode
                + " microSeedReplaced=" + microSeedReplaced
                + " allocationGuard=" + allocationGuard
                + " profileReused=" + profileReused
                + " modeTagged=" + modeTagged;
        return new Result(certified, detail);
    }

    public record Result(boolean certified, String detail) { }
}
