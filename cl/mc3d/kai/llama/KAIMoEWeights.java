package cl.mc3d.kai.llama;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * V6.54.10: reference to routed Mixture-of-Experts FFN parameters.
 * All expert weights remain in GGUF backing storage; per-expert 2D slices are
 * exposed only on request. Weights only; executor is KAIMoEExecutor (V6.54.12).
 */
public final class KAIMoEWeights {
    private final int layer;
    private final KAIMoEConfig config;
    private final KAILlamaWeightMatrix router;
    private final KAIExpertTensorView gateExperts;
    private final KAIExpertTensorView upExperts;
    private final KAIExpertTensorView downExperts;
    private final AtomicReferenceArray<KAILlamaWeightMatrix> gateMatrices;
    private final AtomicReferenceArray<KAILlamaWeightMatrix> upMatrices;
    private final AtomicReferenceArray<KAILlamaWeightMatrix> downMatrices;

    KAIMoEWeights(int layer, KAIMoEConfig config,
                          KAILlamaWeightMatrix router,
                          KAIExpertTensorView gate,
                          KAIExpertTensorView up,
                          KAIExpertTensorView down) {
        this.layer = layer;
        this.config = config;
        this.router = router;
        this.gateExperts = gate;
        this.upExperts = up;
        this.downExperts = down;
        this.gateMatrices = new AtomicReferenceArray<>(config.expertCount());
        this.upMatrices = new AtomicReferenceArray<>(config.expertCount());
        this.downMatrices = new AtomicReferenceArray<>(config.expertCount());
        if (router.rows() != config.expertCount() || router.cols() != config.embeddingSize()
                || gate.expertCount() != config.expertCount()
                || up.expertCount() != config.expertCount()
                || down.expertCount() != config.expertCount()) {
            throw new IllegalArgumentException("Incompatible MoE router/expert geometry");
        }
    }

    public static KAIMoEWeights fromModel(KAILlamaModel model, int layer, KAIMoEConfig config) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(config, "config");
        if (layer < 0 || layer >= model.layerCount()) throw new IllegalArgumentException("invalid MoE layer");
        String p = "blk." + layer + ".";
        return new KAIMoEWeights(layer, config,
                KAILlamaWeightMatrix.fromModel(model, p + "ffn_gate_inp.weight"),
                KAIExpertTensorView.fromModel(model, p + "ffn_gate_exps.weight"),
                KAIExpertTensorView.fromModel(model, p + "ffn_up_exps.weight"),
                KAIExpertTensorView.fromModel(model, p + "ffn_down_exps.weight"));
    }
    private static KAILlamaWeightMatrix matrix(AtomicReferenceArray<KAILlamaWeightMatrix> cache,
                                               KAIExpertTensorView view, int expert) {
        KAILlamaWeightMatrix matrix = cache.get(expert);
        if (matrix != null) return matrix;
        KAILlamaWeightMatrix candidate = KAILlamaWeightMatrix.fromExpertView(view, expert);
        if (cache.compareAndSet(expert, null, candidate)) return candidate;
        return cache.get(expert);
    }

    public KAILlamaWeightMatrix gate(int expert) {
        return matrix(gateMatrices, gateExperts, expert);
    }
    public KAILlamaWeightMatrix up(int expert) {
        return matrix(upMatrices, upExperts, expert);
    }
    public KAILlamaWeightMatrix down(int expert) {
        return matrix(downMatrices, downExperts, expert);
    }

    public int layer() { return layer; }
    public KAIMoEConfig config() { return config; }
    public KAILlamaWeightMatrix router() { return router; }
    public KAIExpertTensorView gateExperts() { return gateExperts; }
    public KAIExpertTensorView upExperts() { return upExperts; }
    public KAIExpertTensorView downExperts() { return downExperts; }
}
