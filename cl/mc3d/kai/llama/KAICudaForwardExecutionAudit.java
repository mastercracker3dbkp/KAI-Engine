package cl.mc3d.kai.llama;

/**
 * v6.41.0 prompt-local CUDA forward audit.
 *
 * This class classifies observed productive Q4_K/Q6_K execution deltas. It is
 * deliberately independent from attention counters: a successful audit proves
 * that the quantized forward path itself executed on the productive CUDA
 * runtime during the measured prompt scope.
 */
public final class KAICudaForwardExecutionAudit {
    private KAICudaForwardExecutionAudit() { }

    public record Assessment(
            String result,
            String executionAuthority,
            boolean q4Expected,
            boolean q6Expected,
            boolean q4Active,
            boolean q6Active,
            boolean quantizedActive) { }

    public static Assessment assess(boolean gpuPlacement, boolean productionEnabled,
            long expectedQ4Tensors, long expectedQ6Tensors,
            long calls, long q4Executions, long q6Executions) {
        if (!gpuPlacement) {
            return new Assessment("CPU", "CPU", false, false, false, false, false);
        }
        boolean q4Expected = expectedQ4Tensors > 0L;
        boolean q6Expected = expectedQ6Tensors > 0L;
        if (!q4Expected && !q6Expected) {
            return new Assessment("NO_Q4Q6_TENSORS", "CUDA_NOT_APPLICABLE",
                    false, false, false, false, false);
        }
        boolean q4Active = !q4Expected || q4Executions > 0L;
        boolean q6Active = !q6Expected || q6Executions > 0L;
        boolean quantizedActive = calls > 0L && q4Active && q6Active;
        if (productionEnabled && quantizedActive) {
            return new Assessment("CERTIFIED", "CUDA_MIXED_QSTAR_RESIDENT",
                    q4Expected, q6Expected, q4Active, q6Active, true);
        }
        return new Assessment("INACTIVE", "CUDA_NOT_PROVEN",
                q4Expected, q6Expected, q4Active, q6Active, false);
    }
}
