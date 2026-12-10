package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAITextGenerationRuntime;
import java.util.Objects;

/**
 * Opt-in bridge to KAI's existing sampler; no duplicate BPE, SPM, or sampling
 * implementations. This adapter alone does not connect actual model logits.
 */
public final class KAILlamaGraphSamplerBridge implements KAITextGenerationRuntime.Sampler {
    private final KAILlamaSampler sampler;
    private final KAILlamaSamplingEngine engine;
    public KAILlamaGraphSamplerBridge(KAILlamaSampler sampler, KAILlamaSamplingEngine engine) {
        this.sampler = Objects.requireNonNull(sampler, "sampler");
        this.engine = Objects.requireNonNull(engine, "engine");
    }
    @Override public int select(float[] logits) {
        return engine.sample(sampler, logits);
    }
    @Override public void accept(int tokenId) {
        sampler.accept(tokenId);
    }
}
