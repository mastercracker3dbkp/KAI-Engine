package cl.mc3d.kai.llama;

/**
 * v6.54.46: portable gate for a reconstructible visual CUDA cache handoff.
 * This does not alter precision, model placement, attention or KV ownership.
 */
final class KAICudaVisionPrefillBoundaryPolicy {
    private KAICudaVisionPrefillBoundaryPolicy() { }

    static boolean shouldRelease(boolean gpuPrimary, boolean hasMropePositions,
            int positions, int layers) {
        if (!Boolean.parseBoolean(System.getProperty(
                "kai.cuda.prefill.visionCacheRelease.enabled", "true"))) return false;
        int minimum = Math.max(1, Math.min(8192,
                Integer.getInteger("kai.cuda.prefill.visionCacheRelease.minTokens", 256)));
        // Avoid affecting text-only prompts, CPU fallback and short work.
        return gpuPrimary && hasMropePositions && positions >= minimum && layers >= 16;
    }
}
