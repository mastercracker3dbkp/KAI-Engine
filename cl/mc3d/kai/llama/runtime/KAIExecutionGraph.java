package cl.mc3d.kai.llama.runtime;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Immutable typed execution DAG. Nodes describe semantics and dependencies,
 * not CUDA kernels. Composite blocks deliberately preserve the certified
 * Qwen3-VL block implementation; tensor-level lowering can be added later.
 */
public final class KAIExecutionGraph {
    public static final String INPUT = "$input";
    public enum Operation {
        /** Includes attention normalization, attention, both residuals and FFN. */
        TRANSFORMER_BLOCK,
        /** Qwen3.5 full-attention block with its distinct query gating. */
        GATED_ATTENTION_BLOCK,
        /** Entire Qwen3.5 recurrent block; requires a full implementation. */
        GATED_DELTA_BLOCK,
        /** General-purpose graph operators for future registered adapters. */
        IDENTITY, ADD
    }
    public enum StateKind { NONE, KV_CACHE, RECURRENT }

    public record Node(String id, Operation operation, int layer,
            StateKind state, List<String> inputs) {
        public Node {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(operation, "operation");
            Objects.requireNonNull(state, "state");
            Objects.requireNonNull(inputs, "inputs");
            if (id.isBlank() || INPUT.equals(id) || layer < -1 || inputs.isEmpty())
                throw new IllegalArgumentException("INVALID_GRAPH_NODE " + id);
            inputs = List.copyOf(inputs);
            if (inputs.stream().anyMatch(s -> s == null || s.isBlank()))
                throw new IllegalArgumentException("INVALID_GRAPH_EDGE " + id);
            if (((operation == Operation.TRANSFORMER_BLOCK
                        || operation == Operation.GATED_ATTENTION_BLOCK)
                        && state != StateKind.KV_CACHE)
                    || (operation == Operation.GATED_DELTA_BLOCK && state != StateKind.RECURRENT)
                    || ((operation == Operation.IDENTITY || operation == Operation.ADD)
                        && state != StateKind.NONE))
                throw new IllegalArgumentException("GRAPH_OPERATOR_STATE_MISMATCH " + id);
            int expected = operation == Operation.ADD ? 2 : 1;
            if (inputs.size() != expected)
                throw new IllegalArgumentException("GRAPH_OPERATOR_ARITY_MISMATCH " + id);
        }
    }

    private final int embedding;
    private final List<Node> nodes;
    private final String output;

    private KAIExecutionGraph(int embedding, List<Node> nodes, String output) {
        this.embedding = embedding;
        this.nodes = List.copyOf(nodes);
        this.output = output;
    }
    public int embeddingSize() { return embedding; }
    public List<Node> nodes() { return nodes; }
    public String output() { return output; }
    public boolean contains(Operation type) {
        return nodes.stream().anyMatch(node -> node.operation() == type);
    }
    public static Builder builder(int embeddingSize) { return new Builder(embeddingSize); }

    public static final class Builder {
        private final int embedding;
        private final Map<String, Node> nodes = new java.util.LinkedHashMap<>();
        private String output;
        private Builder(int embedding) {
            if (embedding <= 0) throw new IllegalArgumentException("GRAPH_EMBEDDING_INVALID");
            this.embedding = embedding;
        }
        public Builder add(String id, Operation operation, int layer,
                StateKind state, String... inputs) {
            Node n = new Node(id, operation, layer, state, List.of(inputs));
            if (nodes.putIfAbsent(id, n) != null)
                throw new IllegalArgumentException("GRAPH_DUPLICATE_NODE " + id);
            output = id;
            return this;
        }
        public Builder output(String id) { this.output = Objects.requireNonNull(id); return this; }
        public KAIExecutionGraph build() {
            if (nodes.isEmpty() || (output != null && !nodes.containsKey(output)))
                throw new IllegalArgumentException("GRAPH_OUTPUT_MISSING");
            ArrayList<Node> ordered = new ArrayList<>();
            Map<String, Integer> visit = new HashMap<>();
            for (String key : nodes.keySet()) dfs(key, visit, ordered);
            return new KAIExecutionGraph(embedding, ordered, output);
        }
        private void dfs(String name, Map<String,Integer> visit, List<Node> ordered) {
            int v = visit.getOrDefault(name, 0);
            if (v == 2) return;
            if (v == 1) throw new IllegalArgumentException("GRAPH_CYCLE " + name);
            Node node = nodes.get(name);
            if (node == null) throw new IllegalArgumentException("GRAPH_UNRESOLVED_EDGE " + name);
            visit.put(name, 1);
            for (String dep : node.inputs()) if (!INPUT.equals(dep)) dfs(dep, visit, ordered);
            visit.put(name, 2);
            ordered.add(node);
        }
    }
}
