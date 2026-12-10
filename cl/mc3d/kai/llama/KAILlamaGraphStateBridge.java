package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIExecutionSession;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Typed memory adapter for the shared graph decoder. All memories belong to
 * the calling sequence. The production KV cache remains unchanged; recurrent
 * layers are NOT inserted into its conventional all-KV topology.
 */
public final class KAILlamaGraphStateBridge {
    private KAILlamaGraphStateBridge() { }

    /** Attach the existing KV cache for a conventional-attention graph. */
    public static KAIExecutionSession conventional(KAIExecutionGraph graph,
            KAILlamaDecoderKVCache cache) {
        return hybrid(graph, cache, Map.of());
    }

    /**
     * Hybrid graph attaches only full-attention layers to KV and only Gated
     * DeltaNet layers to recurrent state; explicit map keys are layer indices.
     */
    public static KAIExecutionSession hybrid(KAIExecutionGraph graph,
            KAILlamaDecoderKVCache cache, Map<Integer, KAIQwen35DeltaLayer> recurrent) {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(recurrent, "recurrent");
        if (cache.layerCount() < requiredKvLayerCount(graph))
            throw new IllegalArgumentException("GRAPH_KV_LAYER_TOPOLOGY_MISMATCH");
        LinkedHashMap<String, KAIExecutionSession.State> states = new LinkedHashMap<>();
        int recurrentCount = 0;
        for (var node : graph.nodes()) {
            if (node.state() == KAIExecutionGraph.StateKind.KV_CACHE) {
                if (node.layer() < 0)
                    throw new IllegalArgumentException("GRAPH_KV_LAYER_INDEX_INVALID");
                KAILlamaBlockKVCache layer = cache.layer(node.layer());
                states.put(node.id(), new KAIExecutionSession.State() {
                    public KAIExecutionGraph.StateKind kind() { return KAIExecutionGraph.StateKind.KV_CACHE; }
                    public long usedTokens() { return layer.usedPositions(); }
                    public void clear() { layer.clear(); }
                });
            } else if (node.state() == KAIExecutionGraph.StateKind.RECURRENT) {
                KAIQwen35DeltaLayer layer = recurrent.get(node.layer());
                if (layer == null) throw new IllegalArgumentException("GRAPH_RECURRENT_LAYER_MISSING " + node.layer());
                if (!layer.healthy()) throw new IllegalStateException("GRAPH_RECURRENT_LAYER_UNHEALTHY");
                states.put(node.id(), new KAIExecutionSession.State() {
                    public KAIExecutionGraph.StateKind kind() { return KAIExecutionGraph.StateKind.RECURRENT; }
                    public long usedTokens() { return layer.tokensProcessed(); }
                    public void clear() { layer.reset(); }
                });
                recurrentCount++;
            }
        }
        if (recurrent.size() != recurrentCount)
            throw new IllegalArgumentException("GRAPH_UNUSED_RECURRENT_LAYER_STATE");
        return new KAIExecutionSession(graph, states);
    }

    private static int requiredKvLayerCount(KAIExecutionGraph graph) {
        int n = 0;
        for (var node : graph.nodes()) if (node.state() == KAIExecutionGraph.StateKind.KV_CACHE)
            n = Math.max(n, Math.addExact(node.layer(), 1));
        return n;
    }
}
