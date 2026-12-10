package cl.mc3d.kai.llama.runtime;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Per-sequence state ownership and token-commit guard for a heterogeneous graph.
 * KV and recurrent memories are deliberately different implementations of State.
 * A failed token taints the session: without a certified all-layer rollback it
 * must be reset, never retried against partially advanced state.
 * This class does not change existing resident CUDA/KV production semantics.
 */
public final class KAIExecutionSession {
    public interface State {
        KAIExecutionGraph.StateKind kind();
        long usedTokens();
        void clear();
    }

    private final KAIExecutionGraph graph;
    private final Map<String, State> states;
    private int position;
    private boolean failed;
    private boolean executing;

    public KAIExecutionSession(KAIExecutionGraph graph, Map<String, ? extends State> memories) {
        this.graph = Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(memories, "memories");
        LinkedHashMap<String, State> copy = new LinkedHashMap<>();
        for (KAIExecutionGraph.Node node : graph.nodes()) {
            if (node.state() == KAIExecutionGraph.StateKind.NONE) continue;
            State memory = Objects.requireNonNull(memories.get(node.id()),
                    "Missing memory for " + node.id());
            if (memory.kind() != node.state())
                throw new IllegalArgumentException("GRAPH_STATE_KIND_MISMATCH " + node.id());
            if (memory.usedTokens() != 0)
                throw new IllegalArgumentException("GRAPH_STATE_REQUIRES_EMPTY_MEMORY " + node.id());
            if (copy.put(node.id(), memory) != null)
                throw new IllegalArgumentException("GRAPH_DUPLICATE_MEMORY " + node.id());
        }
        if (memories.size() != copy.size() || !memories.keySet().equals(copy.keySet()))
            throw new IllegalArgumentException("GRAPH_EXTRA_OR_MISSING_MEMORY");
        this.states = Map.copyOf(copy);
    }

    public KAIExecutionGraph graph() { return graph; }
    public synchronized int position() { return position; }
    public synchronized boolean failed() { return failed; }
    public State memory(String node) {
        State found = states.get(node);
        if (found == null) throw new IllegalArgumentException("GRAPH_MEMORY_NOT_FOUND " + node);
        return found;
    }

    synchronized void begin(KAIExecutionGraph proposed, int requestedPosition) {
        if (failed) throw new IllegalStateException("GRAPH_SESSION_REQUIRES_RESET");
        if (executing) throw new IllegalStateException("GRAPH_SESSION_CONCURRENT_EXECUTION");
        if (graph != proposed || position != requestedPosition)
            throw new IllegalArgumentException("GRAPH_SESSION_POSITION_OR_GRAPH_MISMATCH");
        for (Map.Entry<String,State> entry : states.entrySet()) {
            if (entry.getValue().usedTokens() != position) {
                failed = true;
                throw new IllegalStateException("GRAPH_MEMORY_DESYNCHRONIZED " + entry.getKey());
            }
        }
        executing = true;
    }

    /** Opt-in layer-major prefill: every layer advances through the same contiguous
     * physical range before the session commits it atomically.  Only kernels
     * explicitly selected by the architecture's graph may use this route. */
    synchronized void beginBatch(KAIExecutionGraph proposed, int start, int count) {
        if (count <= 0 || start < 0 || (long) start + count > Integer.MAX_VALUE)
            throw new IllegalArgumentException("GRAPH_BATCH_RANGE_INVALID");
        if (failed) throw new IllegalStateException("GRAPH_SESSION_REQUIRES_RESET");
        if (executing) throw new IllegalStateException("GRAPH_SESSION_CONCURRENT_EXECUTION");
        if (graph != proposed || position != start)
            throw new IllegalArgumentException("GRAPH_SESSION_BATCH_POSITION_OR_GRAPH_MISMATCH");
        for (Map.Entry<String,State> entry:states.entrySet()) {
            if (entry.getValue().usedTokens()!=position) {
                failed=true;
                throw new IllegalStateException("GRAPH_BATCH_MEMORY_DESYNCHRONIZED "+entry.getKey());
            }
        }
        executing=true;
    }

    synchronized void commitBatch(int count) {
        if (!executing || failed || count <= 0)
            throw new IllegalStateException("GRAPH_BATCH_NOT_EXECUTING");
        for (Map.Entry<String,State> entry:states.entrySet()) {
            if (entry.getValue().usedTokens()!=(long) position+count) {
                failed=true;
                executing=false;
                throw new IllegalStateException("GRAPH_BATCH_MEMORY_NOT_COMMITTED "+entry.getKey());
            }
        }
        position=Math.addExact(position,count);
        executing=false;
    }

    synchronized void commit() {
        if (!executing || failed) throw new IllegalStateException("GRAPH_SESSION_NOT_EXECUTING");
        for (Map.Entry<String,State> entry : states.entrySet()) {
            if (entry.getValue().usedTokens() != (long)position + 1) {
                failed = true;
                executing = false;
                throw new IllegalStateException("GRAPH_MEMORY_NOT_COMMITTED " + entry.getKey());
            }
        }
        position = Math.addExact(position, 1);
        executing = false;
    }

    synchronized void abort() {
        if (executing) {
            failed = true;
            executing = false;
        }
    }

    /** Invalidate a session if model projections or sampling fail after execution. */
    public synchronized void invalidate() {
        if (executing) throw new IllegalStateException("GRAPH_SESSION_EXECUTING");
        failed = true;
    }

    /** Reset all attached memories for a new sequence. No rollback is inferred. */
    public synchronized void clear() {
        if (executing) throw new IllegalStateException("GRAPH_SESSION_EXECUTING");
        // Failure during clear must never clear the tainted flag.
        failed = true;
        for (State state : states.values()) state.clear();
        for (State state : states.values()) if (state.usedTokens() != 0)
            throw new IllegalStateException("GRAPH_MEMORY_CLEAR_FAILED");
        position = 0;
        failed = false;
    }
}
