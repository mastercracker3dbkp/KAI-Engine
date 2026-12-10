package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import java.util.Objects;

/**
 * Read-only architecture gate for legacy CUDA diagnostics that assume every
 * layer is a standard Transformer block with a conventional full-model KV cache.
 * Diagnostics must never block GGUF model loading or certify incompatible math.
 * This is NOT a gate for the shared architecture-graph inference engine.
 */
public final class KAICudaLegacyAttentionDiagnosticGate {
    private KAICudaLegacyAttentionDiagnosticGate() { }

    public record Decision(boolean supported, String reason) { }

    public static Decision inspect(KAILlamaModel model) {
        if (model == null) return new Decision(false, "MODEL_UNAVAILABLE");
        try {
            return inspectGraph(KAILlamaModelGraphBridge.compile(model));
        } catch (RuntimeException unsupported) {
            // Optional probe: bad/missing metadata cannot become a model load failure.
            return new Decision(false, "ARCHITECTURE_GRAPH_UNAVAILABLE_"
                    + unsupported.getClass().getSimpleName());
        }
    }

    public static Decision inspectGraph(KAIExecutionGraph graph) {
        Objects.requireNonNull(graph, "graph");
        if (graph.nodes().isEmpty()) return new Decision(false, "EMPTY_GRAPH");
        for (KAIExecutionGraph.Node node : graph.nodes()) {
            if (node.operation() != KAIExecutionGraph.Operation.TRANSFORMER_BLOCK
                    || node.state() != KAIExecutionGraph.StateKind.KV_CACHE)
                return new Decision(false, "ARCHITECTURE_SPECIFIC_ATTENTION_AND_STATE_"
                        + node.operation().name());
        }
        return new Decision(true, "CONVENTIONAL_TRANSFORMER_KV");
    }
}
