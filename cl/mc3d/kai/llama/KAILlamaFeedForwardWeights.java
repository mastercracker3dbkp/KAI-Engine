package cl.mc3d.kai.llama;

import java.util.Objects;

/** V6.54.10: explicit dense/MoE FFN selection without changing dense kernels. */
public final class KAILlamaFeedForwardWeights {
    public enum Kind { DENSE, MOE }
    private final Kind kind;
    private final KAILlamaWeightMatrix gate;
    private final KAILlamaWeightMatrix up;
    private final KAILlamaWeightMatrix down;
    private final KAIMoEWeights moe;

    private KAILlamaFeedForwardWeights(Kind kind, KAILlamaWeightMatrix gate,
            KAILlamaWeightMatrix up, KAILlamaWeightMatrix down, KAIMoEWeights moe) {
        this.kind = kind;
        this.gate = gate;
        this.up = up;
        this.down = down;
        this.moe = moe;
    }

    public static KAILlamaFeedForwardWeights fromModel(KAILlamaModel model, int layer) {
        Objects.requireNonNull(model, "model");
        if (layer < 0 || layer >= model.layerCount()) throw new IllegalArgumentException("invalid layer");
        KAIMoEConfig config = KAIMoEConfig.fromModel(model);
        if (config != null) {
            return new KAILlamaFeedForwardWeights(Kind.MOE, null, null, null,
                    KAIMoEWeights.fromModel(model, layer, config));
        }
        String p = "blk." + layer + ".";
        return new KAILlamaFeedForwardWeights(Kind.DENSE,
                KAILlamaWeightMatrix.fromModel(model, p + "ffn_gate.weight"),
                KAILlamaWeightMatrix.fromModel(model, p + "ffn_up.weight"),
                KAILlamaWeightMatrix.fromModel(model, p + "ffn_down.weight"), null);
    }
    public Kind kind() { return kind; }
    public boolean isMoe() { return kind == Kind.MOE; }
    public KAILlamaWeightMatrix gate() { requireDense(); return gate; }
    public KAILlamaWeightMatrix up() { requireDense(); return up; }
    public KAILlamaWeightMatrix down() { requireDense(); return down; }
    public KAIMoEWeights moe() {
        if (!isMoe()) throw new IllegalStateException("Dense FFN has no experts");
        return moe;
    }
    private void requireDense() {
        if (isMoe()) throw new IllegalStateException(
                "MoE FFN uses dedicated expert execution; no dense substitution is permitted");
    }
}
