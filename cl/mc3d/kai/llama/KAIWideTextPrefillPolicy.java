package cl.mc3d.kai.llama;

/**
 * v6.54.57: Qwen3 Wide standard-text prefill is caller-independent.
 * Geometry, MoE, RoPE and Stage-2 production gates remain in the block.
 * Retain the historical property name as a backwards-compatible opt-out;
 * a previous numerical rejection always overrides it (fail closed).
 */
final class KAIWideTextPrefillPolicy {
    private KAIWideTextPrefillPolicy() { }

    static boolean enabled() {
        return Boolean.parseBoolean(System.getProperty(
                "kai.qwen3.wide.plannerCudaPrefill.enabled", "true"))
                && !Boolean.getBoolean("kai.qwen3.wide.cudaAttention.disabled");
    }
}
