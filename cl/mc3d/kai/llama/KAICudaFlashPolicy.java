package cl.mc3d.kai.llama;

/**
 * Deliberately conservative opt-in policy for the isolated FP16 Flash warp.
 * Caller must additionally pass actual numerical and GPU A/B certification.
 */
public final class KAICudaFlashPolicy {
    private KAICudaFlashPolicy() { }

    public static boolean eligible(boolean enabled, boolean disabled,
            int qHeads, int kvHeads, int headDim) {
        return enabled && !disabled && qHeads > 0 && kvHeads > 0
                && qHeads % kvHeads == 0 && headDim == 128;
    }

    /** Maximum median Flash/matrix GPU-wall ratio for promotion. */
    public static double maxRatio() {
        String raw = System.getProperty("kai.cuda.flash.maxRatio", "0.95");
        try {
            double value = Double.parseDouble(raw);
            return Double.isFinite(value) && value >= 0.10 && value <= 1.00 ? value : 0.95;
        } catch (NumberFormatException ignored) { return 0.95; }
    }

    /** Scores and probabilities avoided when Flash owns a microbatch workspace. */
    public static long savedScoreWorkspaceBytes(int batch, int heads, int capacity) {
        if (batch <= 0 || heads <= 0 || capacity <= 0)
            throw new IllegalArgumentException("Flash workspace geometry");
        return Math.multiplyExact(Math.multiplyExact(Math.multiplyExact((long)batch, heads), capacity),
                2L * Float.BYTES);
    }
}
