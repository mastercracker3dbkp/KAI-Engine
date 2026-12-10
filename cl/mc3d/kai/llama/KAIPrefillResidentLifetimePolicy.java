package cl.mc3d.kai.llama;

/**
 * Pure host-boundary guards for a CUDA prefill resident activation.
 * This class has no CUDA dependencies and can be certified on a CPU-only JVM.
 */
final class KAIPrefillResidentLifetimePolicy {
    private KAIPrefillResidentLifetimePolicy() { }

    static void requireOutputRows(float[][] rows, int batch, int hidden) {
        if (batch <= 0 || hidden <= 0 || rows == null || rows.length != batch)
            throw new IllegalArgumentException("PREFILL_RECOVERY_OUTPUT_SHAPE_MISMATCH");
        for (int row = 0; row < batch; row++) {
            if (rows[row] == null || rows[row].length != hidden)
                throw new IllegalArgumentException("PREFILL_RECOVERY_OUTPUT_ROW_MISMATCH row=" + row);
        }
    }

    /** A live activation must outlive the workspace output that owns it. */
    static boolean wouldRecycleLiveOutput(boolean activationValid, boolean activationAliasesOutput) {
        return activationValid && activationAliasesOutput;
    }
}
