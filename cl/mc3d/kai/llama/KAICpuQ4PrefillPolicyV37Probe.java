package cl.mc3d.kai.llama;

/** V6.32.0 certification for Q4 fastest-challenger confirmation and prefill kernel A/B policy. */
public final class KAICpuQ4PrefillPolicyV37Probe {
    public Result certify() {
        String challenger = KAICpuThreadAutotuner.q4FastestChallengerForProbe(
                1242.202, 1351.882, 1297.656);
        String expectedQ8 = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8);
        String f32Short = KAICpuThreadAutotuner.q4ShortModeForProbe(
                KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR));
        String q8Short = KAICpuThreadAutotuner.q4ShortModeForProbe(expectedQ8);
        boolean confirm = KAICpuThreadAutotuner.q4ConfirmationNeededForProbe(1242.202, 1297.656);
        String matmulClear = KAICpuThreadAutotuner.prefillKernelCandidateForProbe(100.0, 90.0, 0.03);
        String matmulTie = KAICpuThreadAutotuner.prefillKernelCandidateForProbe(100.0, 98.0, 0.03);
        String scalarClear = KAICpuThreadAutotuner.prefillKernelCandidateForProbe(90.0, 100.0, 0.03);
        boolean certified = expectedQ8.equals(challenger)
                && "VECTOR_F32".equals(f32Short)
                && "VECTOR_Q8_AVX2".equals(q8Short)
                && confirm
                && "Q4_K_PREFILL_AVX2_MATMUL_N16".equals(matmulClear)
                && "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(matmulTie)
                && "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(scalarClear);
        return new Result(certified, challenger, f32Short, q8Short, confirm,
                matmulClear, matmulTie, scalarClear,
                certified ? "fastest challenger + distinct labels + prefill near-tie policy certified"
                        : "V6.32.0 policy mismatch");
    }

    public record Result(
            boolean certified,
            String challenger,
            String vectorF32Label,
            String vectorQ8Label,
            boolean confirmationNeeded,
            String clearMatmulSelection,
            String nearTieSelection,
            String scalarSelection,
            String detail) { }
}
