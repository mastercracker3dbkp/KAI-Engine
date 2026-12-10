package cl.mc3d.kai.llama;

/**
 * Per-sequence, per-recurrent-layer CPU state holder for Qwen3.5.
 *
 * This class intentionally does not load GGUF tensors or replace the production
 * decoder. The caller must supply independently validated projected Q/K/V,
 * decay and beta (and the convolution weights) before enabling full inference.
 * State must never be shared between requests or independent sequences.
 */
public final class KAIQwen35RecurrentLayerState {
    private final int layerIndex;
    private final KAIQwen35GatedDeltaCore recurrent;
    private final KAIQwen35GatedDeltaCore.CausalConvolution convolution;

    public KAIQwen35RecurrentLayerState(int layerIndex, int keyHeads, int valueHeads,
            int keyDim, int valueDim, int convChannels, int convKernel,
            float[] convWeights, float[] convBias) {
        if (layerIndex < 0) throw new IllegalArgumentException("Negative layer index");
        this.layerIndex=layerIndex;
        recurrent=new KAIQwen35GatedDeltaCore(keyHeads,valueHeads,keyDim,valueDim);
        convolution=new KAIQwen35GatedDeltaCore.CausalConvolution(
                convChannels,convKernel,convWeights,convBias);
    }

    public int layerIndex() { return layerIndex; }
    public float[] convolve(float[] projectedQkv) { return convolution.step(projectedQkv); }
    public float[] recur(float[] q, float[] k, float[] v, float[] logDecay, float[] beta) {
        return recurrent.step(q,k,v,logDecay,beta);
    }
    public void reset() { recurrent.reset(); convolution.reset(); }
    public long recurrentTokens() { return recurrent.tokensProcessed(); }
    public long convolutionTokens() { return convolution.tokensProcessed(); }
    public boolean synchronizedTokens() { return recurrentTokens()==convolutionTokens(); }

    public static final class Checkpoint {
        private final int layerIndex;
        private final KAIQwen35GatedDeltaCore.Snapshot recurrent;
        private final KAIQwen35GatedDeltaCore.CausalConvolution.Snapshot convolution;
        private Checkpoint(int index, KAIQwen35GatedDeltaCore.Snapshot r,
                KAIQwen35GatedDeltaCore.CausalConvolution.Snapshot c) {
            layerIndex=index; recurrent=r; convolution=c;
        }
    }
    public Checkpoint checkpoint() {
        if (!synchronizedTokens())
            throw new IllegalStateException("QWEN35_LAYER_PARTIAL_TOKEN_TRANSITION");
        return new Checkpoint(layerIndex,recurrent.snapshot(),convolution.snapshot());
    }
    public void restore(Checkpoint checkpoint) {
        if (checkpoint==null || checkpoint.layerIndex!=layerIndex)
            throw new IllegalArgumentException("QWEN35_LAYER_CHECKPOINT_MISMATCH");
        // This API is scoped to a single, identically configured layer.
        // Validate shape at both recurrent and convolution components first.
        if (!recurrent.accepts(checkpoint.recurrent)
                || !convolution.accepts(checkpoint.convolution)
                || checkpoint.convolution.tokensProcessed()!=checkpoint.recurrent.tokensProcessed())
            throw new IllegalArgumentException("QWEN35_LAYER_CHECKPOINT_GEOMETRY_MISMATCH");
        recurrent.restore(checkpoint.recurrent);
        convolution.restore(checkpoint.convolution);
    }
}
