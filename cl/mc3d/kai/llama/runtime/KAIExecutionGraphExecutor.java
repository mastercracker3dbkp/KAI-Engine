package cl.mc3d.kai.llama.runtime;

import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Architecture-agnostic graph interpreter for token-sized float activations.
 * Kernel binding (including CPU/CUDA) is external. Unsupported operators are
 * rejected in a complete preflight BEFORE any stateful layer is invoked.
 * This is NOT yet the resident CUDA/prefill production scheduler.
 */
public final class KAIExecutionGraphExecutor {
    private KAIExecutionGraphExecutor() { }

    public interface KernelBinding {
        boolean supports(KAIExecutionGraph.Node node);
        float[] invoke(KAIExecutionGraph.Node node, float[][] inputs, int position);
    }

    /** Optional architecture kernels with exact causal, full-row batch execution. */
    public interface BatchKernelBinding extends KernelBinding {
        boolean supportsBatch(KAIExecutionGraph.Node node);
        float[][] invokeBatch(KAIExecutionGraph.Node node, float[][] inputs, int startPosition);
    }

    public static float[] execute(KAIExecutionGraph graph, float[] input,
            int position, KernelBinding kernels) {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(kernels, "kernels");
        if (position < 0 || input.length != graph.embeddingSize())
            throw new IllegalArgumentException("GRAPH_TOKEN_INPUT_INVALID");
        validateFinite(input, "input");
        // Fail closed before touching KV or recurrent states: no partial execution
        // for a hybrid graph missing a recurrent block implementation.
        for (KAIExecutionGraph.Node node : graph.nodes()) {
            if (!kernels.supports(node))
                throw new UnsupportedOperationException("GRAPH_OPERATOR_NOT_IMPLEMENTED "
                        + node.operation() + " layer=" + node.layer() + " node=" + node.id());
        }
        Map<String, float[]> activations = new HashMap<>();
        activations.put(KAIExecutionGraph.INPUT, input.clone());
        for (KAIExecutionGraph.Node node : graph.nodes()) {
            float[][] operands = new float[node.inputs().size()][];
            for (int i = 0; i < operands.length; i++) {
                float[] value = activations.get(node.inputs().get(i));
                if (value == null) throw new IllegalStateException("GRAPH_ACTIVATION_MISSING "+node.id());
                operands[i] = value.clone();
            }
            float[] result = Objects.requireNonNull(kernels.invoke(node, operands, position),
                    "graph kernel output for " + node.id());
            if (result.length != graph.embeddingSize())
                throw new IllegalStateException("GRAPH_KERNEL_WIDTH_MISMATCH " + node.id());
            validateFinite(result, node.id());
            activations.put(node.id(), result.clone());
        }
        float[] output = activations.get(graph.output());
        if (output == null) throw new IllegalStateException("GRAPH_OUTPUT_NOT_EVALUATED");
        return output.clone();
    }

    /** Opt-in stateful token execution with a per-request hybrid memory bank. */
    public static float[] execute(KAIExecutionGraph graph, float[] input,
            int position, KernelBinding kernels, KAIExecutionSession session) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(kernels, "kernels");
        // Perform operator preflight BEFORE taking the token boundary.
        for (KAIExecutionGraph.Node node : graph.nodes()) {
            if (!kernels.supports(node))
                throw new UnsupportedOperationException("GRAPH_OPERATOR_NOT_IMPLEMENTED "
                        + node.operation() + " layer=" + node.layer() + " node=" + node.id());
        }
        session.begin(graph, position);
        try {
            float[] result = execute(graph, input, position, kernels);
            session.commit();
            return result;
        } catch (RuntimeException | Error ex) {
            session.abort();
            throw ex;
        }
    }

    /**
     * Opt-in layer-major scheduler for a linear, causal, stateful graph.
     * This dispatches B tokens per layer (instead of N layers per token).
     * It preserves the numerical token order inside recurrent/KV layers.
     * The per-node kernel currently executes scalar matvec; a numerically
     * certified batch kernel may be registered independently in the future.
     * It must never be represented as a fused CUDA/GEMM kernel by itself.
     */
    public static float[][] executeLayerMajor(KAIExecutionGraph graph,
            float[][] inputs, int startPosition, KernelBinding kernels,
            KAIExecutionSession session) {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(kernels, "kernels");
        Objects.requireNonNull(session, "session");
        if (startPosition < 0 || inputs.length < 1 ||
                (long) startPosition+inputs.length > Integer.MAX_VALUE)
            throw new IllegalArgumentException("GRAPH_PREFILL_BATCH_RANGE");
        for (float[] row:inputs) {
            if (row==null || row.length != graph.embeddingSize())
                throw new IllegalArgumentException("GRAPH_PREFILL_ROW_WIDTH");
            validateFinite(row,"prefill.input");
        }
        String predecessor=KAIExecutionGraph.INPUT;
        for (KAIExecutionGraph.Node node:graph.nodes()) {
            if (node.inputs().size()!=1 || !node.inputs().get(0).equals(predecessor))
                throw new UnsupportedOperationException("GRAPH_PREFILL_REQUIRES_LINEAR_GRAPH " + node.id());
            if (!kernels.supports(node))
                throw new UnsupportedOperationException("GRAPH_PREFILL_KERNEL_UNAVAILABLE " + node.id());
            predecessor=node.id();
        }
        if (!graph.output().equals(predecessor))
            throw new IllegalArgumentException("GRAPH_PREFILL_OUTPUT_MISMATCH");
        session.beginBatch(graph,startPosition,inputs.length);
        try {
            float[][] current=new float[inputs.length][];
            for (int i=0;i<inputs.length;i++) current[i]=inputs[i].clone();
            final long started=System.nanoTime();
            for (KAIExecutionGraph.Node node:graph.nodes()) {
                float[][] next=new float[inputs.length][];
                long layerStarted=System.nanoTime();
                if (kernels instanceof BatchKernelBinding batch && batch.supportsBatch(node)) {
                    next=Objects.requireNonNull(batch.invokeBatch(node,current,startPosition),
                            "GRAPH_PREFILL_BATCH_KERNEL_NULL");
                    if (next.length!=current.length)
                        throw new IllegalStateException("GRAPH_PREFILL_BATCH_ROW_COUNT "+node.id());
                    for (float[] value:next) {
                        if(value==null || value.length!=graph.embeddingSize())
                            throw new IllegalStateException("GRAPH_PREFILL_BATCH_WIDTH "+node.id());
                        validateFinite(value,node.id());
                    }
                } else for (int i=0;i<current.length;i++) {
                    float[] value=Objects.requireNonNull(kernels.invoke(node,
                            new float[][]{current[i]},startPosition+i),"GRAPH_PREFILL_NULL_NODE_OUTPUT");
                    if (value.length!=graph.embeddingSize())
                        throw new IllegalStateException("GRAPH_PREFILL_NODE_WIDTH "+node.id());
                    validateFinite(value,node.id());
                    next[i]=value;
                    if (i==0 || (i+1)%64==0 || i+1==current.length)
                        System.out.println("[KAI-GRAPH-PREFILL] stage=PROGRESS layer="+(node.layer()+1)
                                +" token="+(i+1)+"/"+current.length
                                +" layerMs="+((System.nanoTime()-layerStarted)/1_000_000L));
                }
                current=next;
                System.out.println("[KAI-GRAPH-PREFILL] stage=LAYER_DONE layer="+(node.layer()+1)
                        +" rows="+current.length+" elapsedMs="+((System.nanoTime()-started)/1_000_000L));
            }
            session.commitBatch(inputs.length);
            return current;
        } catch (RuntimeException | Error failure) {
            session.abort();
            throw failure;
        }
    }

    private static void validateFinite(float[] x, String where) {
        for (float v : x) if (!Float.isFinite(v))
            throw new IllegalArgumentException("GRAPH_NONFINITE_ACTIVATION " + where);
    }
}
