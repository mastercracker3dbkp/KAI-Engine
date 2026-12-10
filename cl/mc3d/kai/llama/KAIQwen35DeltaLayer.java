package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;

/**
 * CPU reference for an entire Qwen3.5 linear-attention sublayer, not the full
 * hybrid text decoder. Projects Q/K/V/Z, alpha/beta, applies causal depthwise
 * convolution and SiLU, recurrent gated delta rule, gated RMS norm and output
 * projection. States belong to one sequence and must not be shared across
 * concurrent requests. Production routing remains unchanged.
 *
 * Mathematical reference: transformers/models/qwen3_5/modeling_qwen3_5.py.
 */
public final class KAIQwen35DeltaLayer {
    @FunctionalInterface public interface Operator { float[] apply(float[] input); }

    /** Optional real multi-row projection backend (GGUF packed Batch-N CUDA/CPU). */
    public interface BatchOperator extends Operator {
        float[][] applyBatch(float[][] inputs);
    }

    /** A shape-checked matrix projection; no model-specific tensor format is assumed. */
    public record Projection(int input, int output, Operator operator) {
        public Projection {
            if (input <= 0 || output <= 0 || operator == null) throw new IllegalArgumentException("Invalid projection");
        }
        float[] run(float[] inputVector) {
            if (inputVector.length != input) throw new IllegalArgumentException("Projection input shape");
            float[] result = operator.apply(inputVector);
            if (result == null || result.length != output) throw new IllegalArgumentException("Projection output shape");
            for (float x : result) if (!Float.isFinite(x)) throw new IllegalArgumentException("Nonfinite projection");
            return result;
        }
        float[][] runBatch(float[][] vectors) {
            if(vectors==null || vectors.length==0)throw new IllegalArgumentException("QWEN35_PROJECTION_BATCH_EMPTY");
            for(float[] v:vectors)if(v==null || v.length!=input)
                throw new IllegalArgumentException("QWEN35_PROJECTION_BATCH_INPUT");
            float[][] out;
            if(operator instanceof BatchOperator batched) out=batched.applyBatch(vectors);
            else {
                out=new float[vectors.length][];
                for(int i=0;i<out.length;i++)out[i]=run(vectors[i]);
            }
            if(out==null || out.length!=vectors.length)
                throw new IllegalArgumentException("QWEN35_PROJECTION_BATCH_ROWS");
            for(float[] row:out) {
                if(row==null || row.length!=output)
                    throw new IllegalArgumentException("QWEN35_PROJECTION_BATCH_OUTPUT");
                for(float val:row)if(!Float.isFinite(val))
                    throw new IllegalArgumentException("QWEN35_PROJECTION_BATCH_NONFINITE");
            }
            return out;
        }
        public static Projection dense(int rows, int cols, float[] values) {
            if (values == null || values.length != Math.multiplyExact(rows, cols)) throw new IllegalArgumentException("Dense weights length");
            float[] data = values.clone();
            return new Projection(cols, rows, vector -> {
                float[] output = new float[rows];
                for (int r=0; r<rows; r++) {
                    double sum=0;
                    for (int c=0; c<cols; c++) sum += (double)data[r*cols+c]*vector[c];
                    output[r]=(float)sum;
                }
                return output;
            });
        }
    }

    public record Weights(int embedding, int keyHeads, int valueHeads, int keyDim,
            int valueDim, int convKernel, float eps, Projection qkv,
            Projection z, Projection beta, Projection alpha, Projection out,
            float[] convolution, float[] aLog, float[] dtBias, float[] gatedNorm) {
        public Weights {
            if (embedding<=0 || keyHeads<=0 || valueHeads<=0 || valueHeads%keyHeads!=0
                    || keyDim<=0 || valueDim<=0 || convKernel<=0 || eps<=0f)
                throw new IllegalArgumentException("Qwen3.5 linear attention geometry");
            int totalKey=Math.multiplyExact(keyHeads,keyDim);
            int totalValue=Math.multiplyExact(valueHeads,valueDim);
            int convDim=Math.addExact(Math.multiplyExact(2,totalKey), totalValue);
            validateProjection(qkv,embedding,convDim,"qkv");
            validateProjection(z,embedding,totalValue,"z");
            validateProjection(beta,embedding,valueHeads,"beta");
            validateProjection(alpha,embedding,valueHeads,"alpha");
            validateProjection(out,totalValue,embedding,"out");
            if (convolution==null || convolution.length!=Math.multiplyExact(convDim,convKernel)
                    || aLog==null || aLog.length!=valueHeads
                    || dtBias==null || dtBias.length!=valueHeads
                    || gatedNorm==null || gatedNorm.length!=valueDim)
                throw new IllegalArgumentException("Qwen3.5 linear attention vector dimensions");
            convolution=convolution.clone();
            aLog=aLog.clone(); dtBias=dtBias.clone(); gatedNorm=gatedNorm.clone();
            for(float[] array : new float[][]{convolution,aLog,dtBias,gatedNorm})
                for(float x:array) if(!Float.isFinite(x))throw new IllegalArgumentException("Nonfinite weight");
        }
        private static void validateProjection(Projection projection,int input,int output,String label) {
            if(projection==null || projection.input()!=input || projection.output()!=output)
                throw new IllegalArgumentException("Qwen3.5 projection shape: "+label);
        }
        public float[] convolution() { return convolution.clone(); }
        public float[] aLog() { return aLog.clone(); }
        public float[] dtBias() { return dtBias.clone(); }
        public float[] gatedNorm() { return gatedNorm.clone(); }
    }

    private final Weights weights;
    private final KAIQwen35GatedDeltaCore recurrent;
    private final KAIQwen35GatedDeltaCore.CausalConvolution convolution;
    private boolean healthy = true;

    public KAIQwen35DeltaLayer(Weights weights) {
        this(weights, KAIQwen35GatedDeltaCore.HeadLayout.GROUPED_HF);
    }

    /** The GGUF loader must explicitly select TILED_GGUF; synthetic HF
     * weights and legacy callers retain their original GROUPED_HF semantics. */
    public KAIQwen35DeltaLayer(Weights weights, KAIQwen35GatedDeltaCore.HeadLayout layout) {
        this.weights=Objects.requireNonNull(weights,"weights");
        int convDim=2*weights.keyHeads()*weights.keyDim()+weights.valueHeads()*weights.valueDim();
        recurrent=new KAIQwen35GatedDeltaCore(weights.keyHeads(),weights.valueHeads(),
                weights.keyDim(),weights.valueDim(),Objects.requireNonNull(layout,"layout"));
        convolution=new KAIQwen35GatedDeltaCore.CausalConvolution(convDim,weights.convKernel(),weights.convolution(),null);
    }

    /** Caller must provide a pre-normalized hidden vector; returns attention-branch output, not residual/FFN. */
    public synchronized float[] step(float[] normalizedHidden) {
        if(normalizedHidden==null || normalizedHidden.length!=weights.embedding())
            throw new IllegalArgumentException("Qwen3.5 hidden vector shape");
        for(float x:normalizedHidden) if(!Float.isFinite(x)) throw new IllegalArgumentException("Nonfinite input");
        if (!healthy) throw new IllegalStateException("QWEN35_LAYER_STATE_REQUIRES_RESET_OR_RESTORE");
        // Compute all input-dependent projections before mutating the states.
        return stepProjected(weights.qkv().run(normalizedHidden),
                weights.alpha().run(normalizedHidden),weights.beta().run(normalizedHidden),
                weights.z().run(normalizedHidden));
    }

    /** Preprojects across Batch-N using certified matrix kernels; the recurrent
     * state and convolution still advance causally token-by-token. */
    public synchronized float[][] stepBatch(float[][] normalized) {
        if (normalized==null || normalized.length<1 || !healthy)
            throw new IllegalStateException("QWEN35_GDN_BATCH_UNAVAILABLE");
        for(float[] x:normalized) {
            if(x==null || x.length!=weights.embedding())
                throw new IllegalArgumentException("QWEN35_GDN_BATCH_INPUT_SHAPE");
            for(float v:x)if(!Float.isFinite(v))
                throw new IllegalArgumentException("QWEN35_GDN_BATCH_NONFINITE");
        }
        float[][] qkv=weights.qkv().runBatch(normalized);
        float[][] alpha=weights.alpha().runBatch(normalized);
        float[][] beta=weights.beta().runBatch(normalized);
        float[][] gates=weights.z().runBatch(normalized);
        float[][] out=new float[normalized.length][];
        for(int i=0;i<out.length;i++)
            out[i]=stepProjected(qkv[i],alpha[i],beta[i],gates[i]);
        return out;
    }

    private float[] stepProjected(float[] projectedQkv,float[] a,float[] b,float[] gates) {
        float[] beta=new float[weights.valueHeads()];
        float[] logDecay=new float[weights.valueHeads()];
        for(int h=0;h<weights.valueHeads();h++) {
            beta[h]=sigmoid(b[h]);
            logDecay[h]=(float)(-Math.exp(weights.aLog[h])*softplus(a[h]+weights.dtBias[h]));
            if(!Float.isFinite(logDecay[h]))throw new IllegalArgumentException("Qwen3.5 invalid log decay");
        }
        // Past this boundary either state may change. Never permit a retry of
        // the same token after a failed partial step without reset/restore.
        try {
        float[] mixed=convolution.step(projectedQkv);
        for(int i=0;i<mixed.length;i++) mixed[i]=silu(mixed[i]);
        int kLen=weights.keyHeads()*weights.keyDim();
        int vLen=weights.valueHeads()*weights.valueDim();
        float[] q=Arrays.copyOfRange(mixed,0,kLen);
        float[] k=Arrays.copyOfRange(mixed,kLen,2*kLen);
        float[] v=Arrays.copyOfRange(mixed,2*kLen,2*kLen+vLen);
        float[] output=recurrent.step(q,k,v,logDecay,beta);
        int vdim=weights.valueDim();
        for(int h=0;h<weights.valueHeads();h++) {
            int base=h*vdim;
            double sum=0;
            for(int j=0;j<vdim;j++)sum+=(double)output[base+j]*output[base+j];
            float scale=(float)(1.0/Math.sqrt(sum/vdim+weights.eps()));
            for(int j=0;j<vdim;j++)output[base+j]=output[base+j]*scale*weights.gatedNorm[j]*silu(gates[base+j]);
        }
        return weights.out().run(output);
        } catch (RuntimeException | Error ex) {
            healthy=false;
            throw ex;
        }
    }
    private static float sigmoid(float v) { return (float)(1.0/(1.0+Math.exp(-v))); }
    private static float silu(float v) { return v*sigmoid(v); }
    private static float softplus(float v) { return v>20? v : (float)Math.log1p(Math.exp(v)); }
    public KAIQwen35GatedDeltaCore.HeadLayout headLayout() { return recurrent.headLayout(); }
    public synchronized long tokensProcessed() { return recurrent.tokensProcessed(); }
    public synchronized void reset(){ recurrent.reset(); convolution.reset(); healthy=true; }
    public synchronized boolean healthy() { return healthy; }

    public static final class Checkpoint {
        private final KAIQwen35GatedDeltaCore.Snapshot delta;
        private final KAIQwen35GatedDeltaCore.CausalConvolution.Snapshot conv;
        private Checkpoint(KAIQwen35GatedDeltaCore.Snapshot delta,KAIQwen35GatedDeltaCore.CausalConvolution.Snapshot conv){this.delta=delta;this.conv=conv;}
    }
    public synchronized Checkpoint checkpoint() {
        if(convolution.tokensProcessed()!=recurrent.tokensProcessed())
            throw new IllegalStateException("QWEN35_PARTIAL_TOKEN_UPDATE");
        return new Checkpoint(recurrent.snapshot(),convolution.snapshot());
    }
    public synchronized void restore(Checkpoint checkpoint) {
        Objects.requireNonNull(checkpoint,"checkpoint");
        if(!recurrent.accepts(checkpoint.delta) || !convolution.accepts(checkpoint.conv)
                || checkpoint.delta.tokensProcessed()!=checkpoint.conv.tokensProcessed())
            throw new IllegalArgumentException("QWEN35_CHECKPOINT_INCOMPATIBLE");
        // Validate both snapshots before mutating either state.
        recurrent.restore(checkpoint.delta);
        convolution.restore(checkpoint.conv);
        healthy=true;
    }
}
