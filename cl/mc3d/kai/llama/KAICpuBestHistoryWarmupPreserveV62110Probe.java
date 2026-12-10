package cl.mc3d.kai.llama;

/** Historical V6.32.0 contract: the proven Q4-V4 + Q6-F32 pair remains protected on PROFILE HIT. */
public final class KAICpuBestHistoryWarmupPreserveV62110Probe {
    public Result certify() {
        String q4 = "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
        String q6 = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
        String q6Recovery = "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY";
        String compat = KAICpuThreadAutotuner.persistentProfileCompatibility();
        boolean preserve = KAICpuThreadAutotuner.profileHitBestHistoryC2PreserveEnabled();
        int passes = KAICpuThreadAutotuner.profileHitBestHistoryDecodeMicroPasses();
        int rows = KAICpuThreadAutotuner.profileHitBestHistoryDecodeMicroRows();
        boolean pairProtected = KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6);
        boolean recoveryNotAliased = !KAICpuThreadAutotuner.profileHitBestHistoryC2PreservePolicyForProbe(q4, q6Recovery);
        boolean compatibility = compat.startsWith("V6.32.0-P1|")
                && compat.contains("PROFILE_HIT_BEST_HISTORY_Q4V4_Q6F32_MINIMAL_DECODE_SEED_NO_STABILIZE");
        boolean certified = preserve && passes >= 0 && passes <= 1 && rows == 128
                && pairProtected && recoveryNotAliased && compatibility;
        String detail = "preserve=" + preserve
                + " seed=" + passes + "x" + rows
                + " pairProtected=" + pairProtected
                + " recoveryNotAliased=" + recoveryNotAliased
                + " compatibility=" + compatibility;
        return new Result(certified, detail);
    }

    public record Result(boolean certified, String detail) { }
}
