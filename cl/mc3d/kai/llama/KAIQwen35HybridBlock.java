package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Numerically executable token block for the Qwen3.5 residual + SwiGLU
 * topology. An injected attention branch must implement either the recurrent
 * Gated DeltaNet or the distinctly gated full-attention algorithm; the two
 * are NEVER substituted for one another.
 *
 * This class is a CPU mathematical building block, not a complete GGUF model.
 */
public final class KAIQwen35HybridBlock {
    @FunctionalInterface public interface AttentionBranch { float[] step(float[] normalizedHidden, int position); }
    public interface AttentionBatchBranch extends AttentionBranch {
        float[][] stepBatch(float[][] normalizedHidden, int startPosition);
    }

    public record Weights(int embedding, int hidden, float eps,
            float[] inputNorm, float[] ffnNorm,
            KAIQwen35DeltaLayer.Projection ffnGate,
            KAIQwen35DeltaLayer.Projection ffnUp,
            KAIQwen35DeltaLayer.Projection ffnDown) {
        public Weights {
            if (embedding <= 0 || hidden <= 0 || eps <= 0 || !Float.isFinite(eps)
                    || inputNorm == null || ffnNorm == null || inputNorm.length != embedding
                    || ffnNorm.length != embedding)
                throw new IllegalArgumentException("QWEN35_BLOCK_GEOMETRY");
            if (ffnGate == null || ffnUp == null || ffnDown == null
                    || ffnGate.input() != embedding || ffnUp.input() != embedding
                    || ffnGate.output() != hidden || ffnUp.output() != hidden
                    || ffnDown.input() != hidden || ffnDown.output() != embedding)
                throw new IllegalArgumentException("QWEN35_FFN_GEOMETRY");
            inputNorm = inputNorm.clone();
            ffnNorm = ffnNorm.clone();
            for (float[] array : new float[][]{inputNorm, ffnNorm})
                for (float v : array) if (!Float.isFinite(v))
                    throw new IllegalArgumentException("QWEN35_NONFINITE_NORM");
        }
        @Override public float[] inputNorm() { return inputNorm.clone(); }
        @Override public float[] ffnNorm() { return ffnNorm.clone(); }
    }

    private final Weights weights;
    private final AttentionBranch branch;
    public KAIQwen35HybridBlock(Weights weights, AttentionBranch branch) {
        this.weights = Objects.requireNonNull(weights);
        this.branch = Objects.requireNonNull(branch);
    }
    public float[] forward(float[] hidden, int position) {
        if (position < 0 || hidden == null || hidden.length != weights.embedding())
            throw new IllegalArgumentException("QWEN35_BLOCK_TOKEN_INVALID");
        float[] norm = normalize(hidden, weights.inputNorm, weights.eps);
        float[] attention = Objects.requireNonNull(branch.step(norm, position), "Attention output");
        if (attention.length != hidden.length)
            throw new IllegalStateException("QWEN35_ATTENTION_OUTPUT_WIDTH");
        float[] residual = add(hidden, attention);
        float[] post = normalize(residual, weights.ffnNorm, weights.eps);
        float[] gate = weights.ffnGate.run(post);
        float[] up = weights.ffnUp.run(post);
        for (int i=0; i<gate.length; i++) gate[i] = silu(gate[i]) * up[i];
        float[] ffn = weights.ffnDown.run(gate);
        return add(residual, ffn);
    }
    /** True Batch-N matrix projections for QKV and FFN; the stateful delta/KV
     * portion remains causal in strictly increasing physical position order. */
    public float[][] forwardBatch(float[][] hidden,int startPosition) {
        if(hidden==null || hidden.length<1 || startPosition<0)
            throw new IllegalArgumentException("QWEN35_BLOCK_BATCH_RANGE");
        float[][] norms=new float[hidden.length][];
        for(int i=0;i<hidden.length;i++) {
            if(hidden[i]==null || hidden[i].length!=weights.embedding())
                throw new IllegalArgumentException("QWEN35_BLOCK_BATCH_WIDTH");
            norms[i]=normalize(hidden[i],weights.inputNorm,weights.eps);
        }
        float[][] branches;
        if(branch instanceof AttentionBatchBranch batched)
            branches=batched.stepBatch(norms,startPosition);
        else {
            branches=new float[hidden.length][];
            for(int i=0;i<branches.length;i++)
                branches[i]=branch.step(norms[i],startPosition+i);
        }
        if(branches==null || branches.length!=hidden.length)
            throw new IllegalStateException("QWEN35_BLOCK_BATCH_ATTENTION_ROWS");
        float[][] residual=new float[hidden.length][],post=new float[hidden.length][];
        for(int i=0;i<hidden.length;i++) {
            if(branches[i]==null || branches[i].length!=weights.embedding())
                throw new IllegalStateException("QWEN35_BLOCK_BATCH_ATTENTION_WIDTH");
            residual[i]=add(hidden[i],branches[i]);
            post[i]=normalize(residual[i],weights.ffnNorm,weights.eps);
        }
        float[][] gate=weights.ffnGate.runBatch(post);
        float[][] up=weights.ffnUp.runBatch(post);
        for(int i=0;i<gate.length;i++)for(int j=0;j<gate[i].length;j++)
            gate[i][j]=silu(gate[i][j])*up[i][j];
        float[][] ffn=weights.ffnDown.runBatch(gate);
        float[][] result=new float[hidden.length][];
        for(int i=0;i<result.length;i++)result[i]=add(residual[i],ffn[i]);
        return result;
    }

    private static float[] add(float[] a, float[] b) {
        float[] out = new float[a.length];
        for (int i=0; i<a.length; i++) {
            out[i] = a[i] + b[i];
            if (!Float.isFinite(out[i])) throw new IllegalArgumentException("QWEN35_NONFINITE_OUTPUT");
        }
        return out;
    }
    private static float[] normalize(float[] x, float[] weight, float eps) {
        double sum = 0;
        for (float v : x) {
            if (!Float.isFinite(v)) throw new IllegalArgumentException("QWEN35_NONFINITE_INPUT");
            sum += (double)v*v;
        }
        float scale = (float)(1.0 / Math.sqrt(sum/x.length + eps));
        float[] out = new float[x.length];
        for (int i=0; i<x.length; i++) out[i] = x[i] * scale * weight[i];
        return out;
    }
    private static float silu(float x) { return (float)(x/(1.0+Math.exp(-x))); }
}
