package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import java.util.Objects;

/**
 * Nonproduction parity harness. Runs the SAME Qwen3-VL block weights and
 * decoder against separate, empty KV caches on legacy and graph paths.
 * It does not silently promote graph execution to the production scheduler.
 */
public final class KAIQwen3VLGraphParity {
    private KAIQwen3VLGraphParity() { }
    public record Observation(int tokensCompared, double maximumAbsoluteError,
            double maximumRelativeError, boolean exact) { }

    public static Observation compare(KAILlamaDecoder decoder,
            KAILlamaDecoderWeights weights, KAIExecutionGraph graph,
            float[][] tokens, double tolerance) {
        Objects.requireNonNull(decoder);Objects.requireNonNull(weights);
        Objects.requireNonNull(graph);Objects.requireNonNull(tokens);
        if (tokens.length == 0 || !(tolerance >= 0) || !Double.isFinite(tolerance)
                || graph.embeddingSize() != weights.embeddingSize()
                || graph.nodes().size() != weights.layerCount())
            throw new IllegalArgumentException("QWEN3VL_GRAPH_PARITY_INVALID_TOPOLOGY");
        for(int l=0;l<weights.layerCount();l++) {
            var node=graph.nodes().get(l);
            if(node.layer()!=l || node.operation()!=KAIExecutionGraph.Operation.TRANSFORMER_BLOCK
                    || node.state()!=KAIExecutionGraph.StateKind.KV_CACHE)
                throw new IllegalArgumentException("QWEN3VL_GRAPH_PARITY_ONLY_CONVENTIONAL");
        }
        double maxAbs=0,maxRel=0;
        boolean exact=true;
        try (KAILlamaDecoderKVCache legacy=KAILlamaDecoderKVCache.forWeights(weights,tokens.length);
             KAILlamaDecoderKVCache tested=KAILlamaDecoderKVCache.forWeights(weights,tokens.length)) {
            for(int t=0;t<tokens.length;t++) {
                float[] original=decoder.forward(tokens[t],t,weights,legacy).output();
                float[] graphOutput=decoder.forwardGraph(tokens[t],t,weights,tested,graph).output();
                for(int i=0;i<original.length;i++) {
                    double error=Math.abs((double)original[i]-graphOutput[i]);
                    maxAbs=Math.max(maxAbs,error);
                    maxRel=Math.max(maxRel,error/Math.max(1e-6,Math.abs(original[i])));
                    if(Float.floatToIntBits(original[i])!=Float.floatToIntBits(graphOutput[i])) exact=false;
                }
            }
        }
        if(maxAbs>tolerance)
            throw new IllegalStateException("QWEN3VL_GRAPH_PARITY_REGRESSION abs="+maxAbs+" tol="+tolerance);
        return new Observation(tokens.length,maxAbs,maxRel,exact);
    }
}
