package cl.mc3d.kai.llama;

import java.util.Map;
import java.util.Objects;

/**
 * V6.54.8: GGUF Mixture-of-Experts topology. This is a descriptor, not an
 * inference backend. The first validated layout is Mixtral-style llama GGUF.
 */
public final class KAIMoEConfig {
    private final String architecture;
    private final int layers;
    private final int embedding;
    private final int experts;
    private final int selectedExperts;
    private final int expertFfn;
    private final boolean mixtralLayout;
    private final float expertWeightsScale;

    private KAIMoEConfig(String architecture, int layers, int embedding,
                         int experts, int selectedExperts, int expertFfn,
                         boolean mixtralLayout, float expertWeightsScale) {
        this.architecture = architecture;
        this.layers = layers;
        this.embedding = embedding;
        this.experts = experts;
        this.selectedExperts = selectedExperts;
        this.expertFfn = expertFfn;
        this.mixtralLayout = mixtralLayout;
        this.expertWeightsScale = expertWeightsScale;
    }

    /** Returns null only for a model with no MoE metadata at all. */
    public static KAIMoEConfig fromMetadata(String architecture,
                                             Map<String, Object> metadata,
                                             int layerCount, int embeddingSize) {
        Objects.requireNonNull(architecture, "architecture");
        Objects.requireNonNull(metadata, "metadata");
        String prefix = architecture + ".";
        Object n = metadata.get(prefix + "expert_count");
        Object k = metadata.get(prefix + "expert_used_count");
        Object f = metadata.get(prefix + "expert_feed_forward_length");
        if (n == null && k == null && f == null) return null;
        int experts = exactPositive(n, prefix + "expert_count");
        int selected = exactPositive(k, prefix + "expert_used_count");
        if (selected > experts) {
            throw new IllegalArgumentException("MoE expert_used_count exceeds expert_count");
        }
        if (layerCount <= 0 || embeddingSize <= 0) {
            throw new IllegalArgumentException("Invalid MoE layer/embedding dimensions");
        }
        // Some GGUF revisions describe expert width via feed_forward_length.
        int expertFfn = f == null ? 0 : exactPositive(f, prefix + "expert_feed_forward_length");
        boolean mixtral = "llama".equalsIgnoreCase(architecture)
                || "mixtral".equalsIgnoreCase(architecture);
        boolean qwen3 = "qwen3moe".equalsIgnoreCase(architecture);
        // Only the plain, renormalized top-K softmax SwiGLU FFN is supported.
        // Other families may expose the same tensor names but differ in semantics.
        for (String unsupported : new String[] {"expert_shared_count", "expert_group_count",
                "leading_dense_block_count", "moe_every_n_layers"}) {
            Object value = metadata.get(prefix + unsupported);
            if (value instanceof Number number && number.longValue() != 0L)
                throw new UnsupportedOperationException("Unsupported MoE metadata " + prefix + unsupported);
        }
        Object gateType = metadata.get(prefix + "expert_gating_func");
        if (gateType instanceof Number number && number.intValue() != 1)
            throw new UnsupportedOperationException("MoE requires softmax gating: " + gateType);
        Object norm = metadata.get(prefix + "expert_weights_norm");
        if (norm instanceof Boolean b && !b)
            throw new UnsupportedOperationException("MoE requires Top-K expert-weight normalization");
        Object scale = metadata.get(prefix + "expert_weights_scale");
        float weightScale = scale instanceof Number number ? number.floatValue() : 1.0f;
        if (!Float.isFinite(weightScale) || weightScale <= 0f)
            throw new IllegalArgumentException("Invalid MoE expert_weights_scale");
        return new KAIMoEConfig(architecture, layerCount, embeddingSize,
                experts, selected, expertFfn, mixtral || qwen3, weightScale);
    }

    public static KAIMoEConfig fromModel(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        KAIMoEConfig config = fromMetadata(model.architecture(), model.metadata(),
                model.layerCount(), model.embeddingSize());
        if (config != null) {
            config.validateTensors(model.tensorStore());
        } else if (model.tensorStore().names().stream().anyMatch(name ->
                name.endsWith(".ffn_gate_exps.weight")
                || name.endsWith(".ffn_up_exps.weight")
                || name.endsWith(".ffn_down_exps.weight"))) {
            throw new IllegalArgumentException(
                    "MoE expert tensors found without expert_count/expert_used_count GGUF metadata");
        }
        return config;
    }

    /** Fail closed: mixed dense layers, shared experts and non-Mixtral gating are not yet implemented. */
    public void validateTensors(KAITensorStore store) {
        Objects.requireNonNull(store, "store");
        if (!mixtralLayout) {
            throw new UnsupportedOperationException("MoE architecture " + architecture
                    + " recognized, but only Mixtral/Qwen3MoE plain experts are supported");
        }
        int width = expertFfn;
        for (int layer = 0; layer < layers; layer++) {
            String p = "blk." + layer + ".";
            KAITensor router = required(store, p + "ffn_gate_inp.weight");
            require2d(router, embedding, experts);
            KAITensor gate = required(store, p + "ffn_gate_exps.weight");
            KAITensor up = required(store, p + "ffn_up_exps.weight");
            KAITensor down = required(store, p + "ffn_down_exps.weight");
            if (gate.dimensions() != 3 || up.dimensions() != 3 || down.dimensions() != 3) {
                throw new IllegalArgumentException("Expected 3D MoE expert tensors at layer " + layer);
            }
            int layerWidth = Math.toIntExact(gate.dimension(1));
            if (width == 0) width = layerWidth;
            if (width <= 0 || layerWidth != width) {
                throw new IllegalArgumentException("MoE expert FFN width mismatch at layer " + layer);
            }
            require3d(gate, embedding, width, experts);
            require3d(up, embedding, width, experts);
            require3d(down, width, embedding, experts);
            if (store.contains(p + "ffn_gate.weight")
                    || store.contains(p + "ffn_up.weight")
                    || store.contains(p + "ffn_down.weight")) {
                throw new UnsupportedOperationException("Mixed dense/experts layer " + layer
                        + " requires separate architecture rules");
            }
        }
    }

    private static KAITensor required(KAITensorStore store, String name) {
        if (!store.contains(name)) throw new IllegalArgumentException("Missing MoE tensor " + name);
        return store.tensor(name);
    }
    private static void require2d(KAITensor t, long a, long b) {
        if (t.dimensions() != 2 || t.dimension(0) != a || t.dimension(1) != b)
            throw new IllegalArgumentException("Invalid MoE router shape " + t.description());
    }
    private static void require3d(KAITensor t, long a, long b, long c) {
        if (t.dimensions() != 3 || t.dimension(0) != a || t.dimension(1) != b || t.dimension(2) != c)
            throw new IllegalArgumentException("Invalid MoE experts shape " + t.description());
    }
    private static int exactPositive(Object value, String key) {
        if (!(value instanceof Number number))
            throw new IllegalArgumentException("Missing/invalid MoE metadata " + key);
        long v = number.longValue();
        if (v <= 0 || v > Integer.MAX_VALUE || number.doubleValue() != (double) v)
            throw new IllegalArgumentException("Invalid MoE count " + key + "=" + value);
        return (int) v;
    }

    public String architecture() { return architecture; }
    public int expertCount() { return experts; }
    public int expertUsedCount() { return selectedExperts; }
    public int expertFeedForwardLength() { return expertFfn; }
    public int embeddingSize() { return embedding; }
    /** True for the shared Mixtral/Qwen3-MoE plain Top-K SwiGLU tensor layout. */
    public boolean mixtralLayout() { return mixtralLayout; }
    public boolean qwen3Moe() { return "qwen3moe".equalsIgnoreCase(architecture); }
    public float expertWeightsScale() { return expertWeightsScale; }
}
