package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIExecutionSession;
import java.util.Objects;

/**
 * Qwen3.5 *full* attention with interleaved query/gate projection, per-head
 * Q/K RMS norm, text RoPE, causal GQA softmax, sigmoid output gate and output
 * projection. This is a CPU reference and not the Qwen3-VL attention block.
 * Images/video need the architecture's multimodal positional input later.
 */
public final class KAIQwen35GatedAttentionCpu {
    public record Weights(int embedding, int queryHeads, int kvHeads, int headDim,
            int ropeDim, float rmsEps, float ropeBase, boolean ropeNeox,
            KAIQwen35DeltaLayer.Projection queryGate,
            KAIQwen35DeltaLayer.Projection key,
            KAIQwen35DeltaLayer.Projection value,
            KAIQwen35DeltaLayer.Projection output,
            float[] queryNorm, float[] keyNorm) {
        public Weights {
            if (embedding <= 0 || queryHeads <= 0 || kvHeads <= 0 || queryHeads % kvHeads != 0
                    || headDim <= 0 || ropeDim <= 0 || ropeDim > headDim || (ropeDim & 1) != 0
                    || rmsEps <= 0 || !Float.isFinite(rmsEps)
                    || ropeBase <= 0 || !Float.isFinite(ropeBase))
                throw new IllegalArgumentException("QWEN35_GATED_ATTN_GEOMETRY");
            int query = Math.multiplyExact(queryHeads, headDim);
            int kv = Math.multiplyExact(kvHeads, headDim);
            if (queryGate == null || queryGate.input() != embedding || queryGate.output() != Math.multiplyExact(2,query)
                    || key == null || key.input() != embedding || key.output() != kv
                    || value == null || value.input() != embedding || value.output() != kv
                    || output == null || output.input() != query || output.output() != embedding
                    || queryNorm == null || keyNorm == null || queryNorm.length != headDim || keyNorm.length != headDim)
                throw new IllegalArgumentException("QWEN35_GATED_ATTN_WEIGHT_SHAPES");
            queryNorm = queryNorm.clone(); keyNorm = keyNorm.clone();
            for (float[] vec : new float[][]{queryNorm,keyNorm}) for(float v:vec)
                if(!Float.isFinite(v))throw new IllegalArgumentException("QWEN35_NONFINITE_QK_NORM");
        }
        @Override public float[] queryNorm() { return queryNorm.clone(); }
        @Override public float[] keyNorm() { return keyNorm.clone(); }
    }

    /** Per-sequence CPU KV state; no GPU memory or multimodal position semantics implied. */
    public static final class KVState implements KAIExecutionSession.State {
        private final int kvHeads, headDim, capacity;
        private final float[][] keys, values;
        private int used;
        private boolean healthy = true;
        public KVState(int kvHeads,int headDim,int capacity) {
            if(kvHeads<=0 || headDim<=0 || capacity<=0)
                throw new IllegalArgumentException("QWEN35_KV_CAPACITY");
            this.kvHeads=kvHeads;this.headDim=headDim;this.capacity=capacity;
            keys=new float[capacity][Math.multiplyExact(kvHeads,headDim)];
            values=new float[capacity][Math.multiplyExact(kvHeads,headDim)];
        }
        @Override public KAIExecutionGraph.StateKind kind() { return KAIExecutionGraph.StateKind.KV_CACHE; }
        @Override public long usedTokens() { return used; }
        @Override public void clear() {
            for(int t=0;t<used;t++) {
                java.util.Arrays.fill(keys[t],0f);
                java.util.Arrays.fill(values[t],0f);
            }
            used=0;healthy=true;
        }
        private void append(int position,float[] k,float[] v) {
            if(!healthy || used!=position || used>=capacity || k.length!=keys[0].length || v.length!=values[0].length)
                throw new IllegalStateException("QWEN35_KV_STATE_INVALID");
            System.arraycopy(k,0,keys[used],0,k.length);
            System.arraycopy(v,0,values[used],0,v.length);
            used++;
        }
        public boolean healthy() { return healthy; }
    }

    private final Weights weights;
    private final KVState state;
    private final KAIQwen35RopeSchedule ropeSchedule;
    private final int[] ropeSections;
    public KAIQwen35GatedAttentionCpu(Weights weights, KVState state) {
        this(weights, state, null, null);
    }
    /** Metadata-bound M-RoPE positions; no static or global positional state. */
    public KAIQwen35GatedAttentionCpu(Weights weights, KVState state,
            KAIQwen35RopeSchedule schedule, int[] sections) {
        this.weights=Objects.requireNonNull(weights);
        this.state=Objects.requireNonNull(state);
        this.ropeSchedule=schedule;
        this.ropeSections=sections==null?null:sections.clone();
        if ((schedule==null)!=(sections==null))
            throw new IllegalArgumentException("QWEN35_MROPE_SCHEDULE_SECTIONS_PAIR");
        if(state.kvHeads!=weights.kvHeads() || state.headDim!=weights.headDim())
            throw new IllegalArgumentException("QWEN35_KV_STATE_WEIGHT_TOPOLOGY");
    }
    public KVState state() { return state; }

    /** Returns only the attention branch, not the outer residual or FFN. */
    public synchronized float[] step(float[] normalized, int position) {
        if(normalized==null || normalized.length!=weights.embedding() || position<0
                || position != state.used || !state.healthy)
            throw new IllegalArgumentException("QWEN35_GATED_ATTN_POSITION_OR_INPUT");
        // Finish projections and Q/K norm before appending KV.
        return stepProjected(weights.queryGate().run(normalized),
                weights.key().run(normalized),weights.value().run(normalized),position);
    }

    /** Batched independent Q/K/V projections, causal KV append and attention. */
    public synchronized float[][] stepBatch(float[][] normalized, int start) {
        if(normalized==null || normalized.length<1 || start!=state.used || !state.healthy)
            throw new IllegalArgumentException("QWEN35_GATED_ATTN_BATCH_POSITION");
        for(float[] row:normalized) {
            if(row==null || row.length!=weights.embedding())
                throw new IllegalArgumentException("QWEN35_GATED_ATTN_BATCH_WIDTH");
            for(float v:row)if(!Float.isFinite(v))
                throw new IllegalArgumentException("QWEN35_GATED_ATTN_BATCH_NONFINITE");
        }
        float[][] qg=weights.queryGate().runBatch(normalized);
        float[][] k=weights.key().runBatch(normalized);
        float[][] v=weights.value().runBatch(normalized);
        float[][] out=new float[normalized.length][];
        for(int i=0;i<out.length;i++)out[i]=stepProjected(qg[i],k[i],v[i],start+i);
        return out;
    }

    private float[] stepProjected(float[] qg,float[] k,float[] v,int position) {
        final int d=weights.headDim(),nq=weights.queryHeads(),nk=weights.kvHeads();
        if(position!=state.used || !state.healthy)
            throw new IllegalStateException("QWEN35_GATED_ATTN_BATCH_STATE_DESYNC");
        float[] q=new float[nq*d], gate=new float[nq*d];
        for(int h=0;h<nq;h++) {
            System.arraycopy(qg,h*2*d,q,h*d,d);
            System.arraycopy(qg,h*2*d+d,gate,h*d,d);
        }
        normalizeHeads(q,nq,d,weights.queryNorm,weights.rmsEps());
        normalizeHeads(k,nk,d,weights.keyNorm,weights.rmsEps());
        if (ropeSchedule != null) {
            int[] axes=ropeSchedule.positions(position);
            KAIQwen35Mrope.apply(q,nq,d,weights.ropeDim(),axes,ropeSections,
                    weights.ropeBase(),weights.ropeNeox());
            KAIQwen35Mrope.apply(k,nk,d,weights.ropeDim(),axes,ropeSections,
                    weights.ropeBase(),weights.ropeNeox());
        } else {
            rope(q,nq,d,weights.ropeDim(),position,weights.ropeBase(),weights.ropeNeox());
            rope(k,nk,d,weights.ropeDim(),position,weights.ropeBase(),weights.ropeNeox());
        }
        state.append(position,k,v);
        try {
            float[] attended=new float[nq*d];
            final int group=nq/nk;
            final double scale=1.0/Math.sqrt(d);
            for(int h=0;h<nq;h++) {
                int headKV=h/group;
                double[] scores=new double[position+1];
                double max=Double.NEGATIVE_INFINITY;
                for(int t=0;t<=position;t++) {
                    double dot=0;
                    for(int j=0;j<d;j++) dot+=(double)q[h*d+j]*state.keys[t][headKV*d+j];
                    scores[t]=dot*scale;
                    max=Math.max(max,scores[t]);
                }
                double denominator=0;
                for(int t=0;t<scores.length;t++) {
                    scores[t]=Math.exp(scores[t]-max);
                    denominator+=scores[t];
                }
                for(int t=0;t<=position;t++) {
                    float probability=(float)(scores[t]/denominator);
                    for(int j=0;j<d;j++) attended[h*d+j]+=probability*state.values[t][headKV*d+j];
                }
            }
            for(int i=0;i<attended.length;i++)
                attended[i] *= (float)(1.0/(1.0+Math.exp(-gate[i])));
            return weights.output().run(attended);
        } catch(RuntimeException | Error failure) {
            state.healthy=false;
            throw failure;
        }
    }
    private static void normalizeHeads(float[] x,int heads,int d,float[] norm,float eps) {
        for(int h=0;h<heads;h++) {
            double sq=0;
            for(int j=0;j<d;j++)sq+=(double)x[h*d+j]*x[h*d+j];
            float factor=(float)(1.0/Math.sqrt(sq/d+eps));
            for(int j=0;j<d;j++)x[h*d+j]*=factor*norm[j];
        }
    }
    private static void rope(float[] x,int heads,int d,int rd,int pos,float base,boolean neox) {
        int half=rd/2;
        for(int h=0;h<heads;h++)for(int i=0;i<half;i++) {
            int a=neox?i:i*2, b=neox?i+half:i*2+1;
            double angle=pos/Math.pow(base,(2.0*i)/rd);
            float cos=(float)Math.cos(angle), sin=(float)Math.sin(angle);
            float x0=x[h*d+a],x1=x[h*d+b];
            x[h*d+a]=x0*cos-x1*sin;
            x[h*d+b]=x0*sin+x1*cos;
        }
    }
}
