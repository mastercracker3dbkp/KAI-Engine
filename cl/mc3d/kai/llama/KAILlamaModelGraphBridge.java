package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIModelDescriptor;
import cl.mc3d.kai.llama.runtime.KAIModelGraphRuntime;
import java.util.Objects;

/**
 * Read-only bridge from the existing GGUF loader into the opt-in graph runtime.
 * It deliberately does not change KAILlamaArchitectureConfig.fromModel(),
 * model weights, the existing decode/pre-fill path or any CUDA certification.
 */
public final class KAILlamaModelGraphBridge {
    private KAILlamaModelGraphBridge() { }
    public static KAIModelDescriptor describe(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        KAIModelDescriptor d = KAIModelDescriptor.fromGGUF(
                model.metadata(), model.tensorStore().names());
        if (!d.architecture().equalsIgnoreCase(model.architecture())
                || d.layerCount() != model.layerCount()
                || d.embeddingSize() != model.embeddingSize()) {
            throw new IllegalStateException("GGUF_GRAPH_LOADER_TOPOLOGY_MISMATCH");
        }
        return d;
    }
    public static KAIExecutionGraph compile(KAILlamaModel model) {
        return KAIModelGraphRuntime.defaults().compile(describe(model));
    }
}
