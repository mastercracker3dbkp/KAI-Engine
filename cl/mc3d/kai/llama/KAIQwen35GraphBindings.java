package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIBackendKernelBinding;
import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Optional Qwen3.5 graph adapter. Recurrent blocks use their isolated
 * DeltaNet states; full-attention blocks require a *different*, explicitly
 * supplied gated-attention implementation. No substitution by Qwen3-VL.
 */
public final class KAIQwen35GraphBindings {
    private KAIQwen35GraphBindings() { }

    public static Map<Integer,KAIQwen35HybridBlock> recurrentFromGGUF(
            KAILlamaModel model, KAITensorExecutionRouter router,
            KAIExecutionGraph graph, KAIQwen35HybridProfile profile,
            Map<Integer,KAIQwen35DeltaLayer> recurrentStates) {
        Objects.requireNonNull(graph); Objects.requireNonNull(recurrentStates);
        requireModelGraph(model, graph);
        Map<Integer,KAIQwen35HybridBlock> blocks = new HashMap<>();
        for (var node : graph.nodes()) {
            if (node.operation() != KAIExecutionGraph.Operation.GATED_DELTA_BLOCK) continue;
            int index = node.layer();
            KAIQwen35DeltaLayer.Weights linear = KAIQwen35DeltaGGUFWeights.load(
                    model, router, profile, index, true);
            // llama.cpp's qwen35 GGUF conversion reorders V, Z, alpha,
            // beta, conv V channels and SSM parameters to tiled head order.
            // The corresponding Q/K head is h % keyHeads, NOT h/groupRatio.
            KAIQwen35DeltaLayer delta = new KAIQwen35DeltaLayer(linear,
                    KAIQwen35GatedDeltaCore.HeadLayout.TILED_GGUF);
            KAIQwen35HybridBlock.Weights outer = KAIQwen35HybridGGUFWeights.load(model,router,index);
            blocks.put(index,new KAIQwen35HybridBlock(outer,
                    new KAIQwen35HybridBlock.AttentionBatchBranch() {
                @Override public float[] step(float[] input,int position) {
                    if(delta.tokensProcessed()!=position)
                        throw new IllegalStateException("QWEN35_RECURRENT_POSITION_MISMATCH");
                    return delta.step(input);
                }
                @Override public float[][] stepBatch(float[][] inputs,int position) {
                    if(delta.tokensProcessed()!=position)
                        throw new IllegalStateException("QWEN35_RECURRENT_BATCH_POSITION_MISMATCH");
                    return delta.stepBatch(inputs);
                }
            }));
            recurrentStates.put(index, delta);
        }
        return Map.copyOf(blocks);
    }

    /** Full-attention Qwen3.5 block with a *distinct* gated Q/G projection. */
    public static Map<Integer,KAIQwen35HybridBlock> fullAttentionFromGGUF(
            KAILlamaModel model, KAITensorExecutionRouter router,
            KAIExecutionGraph graph, int context,
            Map<Integer,KAIQwen35GatedAttentionCpu.KVState> kvStates) {
        return fullAttentionFromGGUF(model,router,graph,context,kvStates,null);
    }
    public static Map<Integer,KAIQwen35HybridBlock> fullAttentionFromGGUF(
            KAILlamaModel model, KAITensorExecutionRouter router,
            KAIExecutionGraph graph, int context,
            Map<Integer,KAIQwen35GatedAttentionCpu.KVState> kvStates,
            KAIQwen35RopeSchedule ropeSchedule) {
        Objects.requireNonNull(kvStates);
        requireModelGraph(model, graph);
        if(context <= 0) throw new IllegalArgumentException("QWEN35_CONTEXT_INVALID");
        Map<Integer,KAIQwen35HybridBlock> blocks = new HashMap<>();
        for(var node:graph.nodes()) {
            if(node.operation()!=KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK) continue;
            int index=node.layer();
            var weights=KAIQwen35GatedAttentionGGUFWeights.load(model,router,index);
            var state=new KAIQwen35GatedAttentionCpu.KVState(
                    weights.kvHeads(),weights.headDim(),context);
            var sections=ropeSchedule==null?null:KAIQwen35Mrope.sections(
                    model.metadata(),weights.ropeDim());
            var attention=new KAIQwen35GatedAttentionCpu(weights,state,ropeSchedule,sections);
            var outer=KAIQwen35HybridGGUFWeights.load(model,router,index);
            blocks.put(index,new KAIQwen35HybridBlock(outer,
                    new KAIQwen35HybridBlock.AttentionBatchBranch() {
                @Override public float[] step(float[] input,int position) {
                    return attention.step(input,position);
                }
                @Override public float[][] stepBatch(float[][] inputs,int position) {
                    return attention.stepBatch(inputs,position);
                }
            }));
            kvStates.put(index,state);
        }
        return Map.copyOf(blocks);
    }

    /** Bind disjoint recurrent and attention memories for one sequence. */
    public static cl.mc3d.kai.llama.runtime.KAIExecutionSession session(
            KAIExecutionGraph graph,
            Map<Integer,KAIQwen35DeltaLayer> recurrentStates,
            Map<Integer,KAIQwen35GatedAttentionCpu.KVState> kvStates) {
        Objects.requireNonNull(graph);Objects.requireNonNull(recurrentStates);Objects.requireNonNull(kvStates);
        Map<String,cl.mc3d.kai.llama.runtime.KAIExecutionSession.State> states=new HashMap<>();
        int nr=0,nk=0;
        for(var node:graph.nodes()) {
            if(node.state()==KAIExecutionGraph.StateKind.RECURRENT) {
                KAIQwen35DeltaLayer delta=recurrentStates.get(node.layer());
                if(delta==null) throw new IllegalArgumentException("QWEN35_RECURRENT_MISSING "+node.layer());
                states.put(node.id(),new cl.mc3d.kai.llama.runtime.KAIExecutionSession.State() {
                    public KAIExecutionGraph.StateKind kind() {return KAIExecutionGraph.StateKind.RECURRENT;}
                    public long usedTokens() {return delta.tokensProcessed();}
                    public void clear() {delta.reset();}
                });
                nr++;
            } else if(node.state()==KAIExecutionGraph.StateKind.KV_CACHE) {
                var kv=kvStates.get(node.layer());
                if(kv==null)throw new IllegalArgumentException("QWEN35_GATED_KV_MISSING "+node.layer());
                states.put(node.id(),kv);nk++;
            }
        }
        if(nr!=recurrentStates.size() || nk!=kvStates.size())
            throw new IllegalArgumentException("QWEN35_UNUSED_LAYER_STATE");
        return new cl.mc3d.kai.llama.runtime.KAIExecutionSession(graph,states);
    }

    /** Never bind Qwen3-VL or an incorrectly overridden hybrid mask. */
    private static void requireModelGraph(KAILlamaModel model, KAIExecutionGraph graph) {
        Objects.requireNonNull(model);Objects.requireNonNull(graph);
        if(!KAIQwen35HybridProfile.matches(model.architecture()))
            throw new IllegalArgumentException("QWEN35_GRAPH_WRONG_MODEL");
        KAIExecutionGraph expected=KAILlamaModelGraphBridge.compile(model);
        if(expected.embeddingSize()!=graph.embeddingSize()
                || !expected.nodes().equals(graph.nodes())
                || !expected.output().equals(graph.output()))
            throw new IllegalArgumentException("QWEN35_GRAPH_GGUF_LAYOUT_MISMATCH");
    }

    /** First-token progress without changing the shared decoder's scheduling. */
    private static void traceFirstToken(KAIExecutionGraph.Node node, int position,
            float[] hidden, long started) {
        if (position != 0 || (node.layer() + 1) % 4 != 0) return;
        double normSquared = 0;
        for (float x : hidden) normSquared += (double) x * x;
        System.out.println("[KAI-QWEN35-FIRST-TOKEN] stage=LAYER_DONE layer="
                + (node.layer() + 1) + " operator=" + node.operation()
                + " rms=" + Math.sqrt(normSquared / hidden.length)
                + " layerMs=" + ((System.nanoTime() - started) / 1_000_000L));
    }

    /**
     * Registers CPU execution for each supplied recurrent/attention block.
     * If a required Qwen3.5 attention block is absent, the whole graph is
     * rejected by preflight before any recurrent or KV state is mutated.
     */
    public static KAIBackendKernelBinding cpu(KAIExecutionGraph graph,
            Map<Integer,KAIQwen35HybridBlock> recurrent,
            Map<Integer,KAIQwen35HybridBlock> gatedAttention) {
        Objects.requireNonNull(graph); Objects.requireNonNull(recurrent);
        Objects.requireNonNull(gatedAttention);
        KAIBackendKernelBinding.Kernel recurrentKernel = new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) {
                return node.operation() == KAIExecutionGraph.Operation.GATED_DELTA_BLOCK
                        && recurrent.containsKey(node.layer());
            }
            public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
                long started = position == 0 ? System.nanoTime() : 0;
                float[] out = recurrent.get(node.layer()).forward(x[0], position);
                traceFirstToken(node, position, out, started);
                return out;
            }
            @Override public float[][] invokeBatch(KAIExecutionGraph.Node node,
                    float[][] inputs,int start) {
                return recurrent.get(node.layer()).forwardBatch(inputs,start);
            }
        };
        KAIBackendKernelBinding.Kernel attentionKernel = new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) {
                return node.operation() == KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK
                        && gatedAttention.containsKey(node.layer());
            }
            public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
                long started = position == 0 ? System.nanoTime() : 0;
                float[] out = gatedAttention.get(node.layer()).forward(x[0], position);
                traceFirstToken(node, position, out, started);
                return out;
            }
            @Override public float[][] invokeBatch(KAIExecutionGraph.Node node,
                    float[][] inputs,int start) {
                return gatedAttention.get(node.layer()).forwardBatch(inputs,start);
            }
        };
        return KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.CPU_ONLY)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,recurrentKernel,null,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,attentionKernel,null,false)
                .build();
    }
}
