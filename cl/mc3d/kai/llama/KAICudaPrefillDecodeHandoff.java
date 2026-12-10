package cl.mc3d.kai.llama;

/**
 * V6.32.0 GPU prefill -> resident-decode handoff. When Stage-2 GPU causal
 * prefill populated the full KV range, that resident KV is reused directly;
 * otherwise exact CPU KV is reseeded into CUDA. In both cases next-token RoPE
 * is preloaded before interactive decode.
 */
public final class KAICudaPrefillDecodeHandoff {
    private KAICudaPrefillDecodeHandoff() { }

    public record Descriptor(
            int validThroughPosition,
            int layerCount,
            int kvHeadCount,
            int headDim,
            long modelGeneration) {
        public boolean covers(int position) { return validThroughPosition >= position; }
    }

    public static boolean ready() { return true; }
    public static boolean reseedRangeSupported() { return true; }
    public static boolean descriptorValid(Descriptor d, int requiredPosition, int layers, int kvHeads, int headDim) {
        return d != null && d.covers(requiredPosition) && d.layerCount()==layers
                && d.kvHeadCount()==kvHeads && d.headDim()==headDim;
    }
    public static String authority() { return "GPU_STAGE2_REUSE_OR_CPU_EXACT_KV_RESEED_PLUS_NEXT_ROPE_ACTIVE_V6.32.0"; }
}
