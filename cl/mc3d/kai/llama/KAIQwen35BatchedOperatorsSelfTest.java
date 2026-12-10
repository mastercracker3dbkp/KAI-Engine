package cl.mc3d.kai.llama;

import java.util.Random;
import java.util.concurrent.atomic.AtomicInteger;

/** Portable CPU parity and batching test; not a real GGUF / CUDA certificate. */
public final class KAIQwen35BatchedOperatorsSelfTest {
    private static int checks;
    private static void ok(boolean b,String where){if(!b)throw new AssertionError(where);checks++;}
    private static void near(float a,float b,String where){
        ok(Float.isFinite(a)&&Float.isFinite(b)&&Math.abs(a-b)<2e-5f,where+" "+a+" "+b);
    }
    private static float[][] input(int n){
        var r=new Random(585);float[][] x=new float[n][4];
        for(float[] row:x)for(int j=0;j<4;j++)row[j]=(r.nextFloat()-.5f)*.4f;
        return x;
    }
    private static KAIQwen35DeltaLayer.Projection proj(int rows,int cols,float scale){
        float[] w=new float[rows*cols];
        for(int i=0;i<w.length;i++)w[i]=(float)Math.sin(i+3)*scale;
        return KAIQwen35DeltaLayer.Projection.dense(rows,cols,w);
    }
    private static KAIQwen35DeltaLayer.Weights weights(){
        float[] conv=new float[8*3];
        for(int c=0;c<8;c++){conv[c*3+1]=.1f;conv[c*3+2]=.8f;}
        return new KAIQwen35DeltaLayer.Weights(4,1,2,2,2,3,1e-6f,
                proj(8,4,.07f),proj(4,4,.05f),proj(2,4,.05f),
                proj(2,4,.03f),proj(4,4,.09f),conv,
                new float[]{0,.1f},new float[]{-.3f,.2f},new float[]{1,.9f});
    }
    private static KAIQwen35HybridBlock.Weights outer(){
        float[] norm={1,1,1,1};
        return new KAIQwen35HybridBlock.Weights(4,4,1e-5f,norm,norm,
                proj(4,4,.05f),proj(4,4,.03f),proj(4,4,.09f));
    }
    private static void checkRecurrent() {
        int n=37;var x=input(n);
        var sequential=new KAIQwen35DeltaLayer(weights());
        var batched=new KAIQwen35DeltaLayer(weights());
        float[][] reference=new float[n][];
        for(int i=0;i<n;i++)reference[i]=sequential.step(x[i]);
        float[][] result=batched.stepBatch(x);
        for(int i=0;i<n;i++)for(int j=0;j<4;j++)near(reference[i][j],result[i][j],"GDN="+i+"/"+j);
        ok(batched.tokensProcessed()==n,"GDN token commit count");
        var next=input(2);var expected=sequential.step(next[0]);
        var actual=batched.stepBatch(new float[][]{next[0]})[0];
        for(int d=0;d<4;d++)near(expected[d],actual[d],"GDN continuation");
    }
    private static void checkAttention() {
        var qg=proj(8,4,.1f);var kv=proj(2,4,.1f);var out=proj(4,4,.1f);
        var w=new KAIQwen35GatedAttentionCpu.Weights(4,2,1,2,2,1e-6f,10000f,true,
                qg,kv,kv,out,new float[]{1,1},new float[]{1,1});
        float[][] inputs=input(21);
        var one=new KAIQwen35GatedAttentionCpu(w,new KAIQwen35GatedAttentionCpu.KVState(1,2,32));
        var many=new KAIQwen35GatedAttentionCpu(w,new KAIQwen35GatedAttentionCpu.KVState(1,2,32));
        float[][] output=many.stepBatch(inputs,0);
        for(int i=0;i<inputs.length;i++) {
            float[] expected=one.step(inputs[i],i);
            for(int j=0;j<4;j++)near(expected[j],output[i][j],"ATTN="+i+"/"+j);
        }
        ok(many.state().usedTokens()==21,"attention appended 21 slots");
    }
    private static void checkHybrid() {
        float[][] inputs=input(32);
        KAIQwen35DeltaLayer s=new KAIQwen35DeltaLayer(weights());
        KAIQwen35DeltaLayer b=new KAIQwen35DeltaLayer(weights());
        var sequential=new KAIQwen35HybridBlock(outer(),(x,p)->s.step(x));
        var batched=new KAIQwen35HybridBlock(outer(),new KAIQwen35HybridBlock.AttentionBatchBranch(){
            @Override public float[] step(float[] x,int pos){return b.step(x);}
            @Override public float[][] stepBatch(float[][] x,int pos){return b.stepBatch(x);}
        });
        var output=batched.forwardBatch(inputs,0);
        for(int i=0;i<inputs.length;i++) {
            var row=sequential.forward(inputs[i],i);
            for(int j=0;j<4;j++)near(row[j],output[i][j],"HYBRID="+i+"/"+j);
        }
        ok(s.tokensProcessed()==32 && b.tokensProcessed()==32,"hybrid 32 state slots");
    }
    private static void checkBatchOperator() {
        var calls=new AtomicInteger();
        KAIQwen35DeltaLayer.BatchOperator op=new KAIQwen35DeltaLayer.BatchOperator(){
            @Override public float[] apply(float[] x){return x.clone();}
            @Override public float[][] applyBatch(float[][] x){
                calls.incrementAndGet();
                float[][] out=new float[x.length][];
                for(int i=0;i<x.length;i++)out[i]=x[i].clone();
                return out;
            }
        };
        var proj=new KAIQwen35DeltaLayer.Projection(4,4,op);
        var sliced=KAIQwen35FusedProjections.slice(proj,1,2);
        float[][] x=input(11);var result=sliced.runBatch(x);
        ok(calls.get()==1,"fused slice uses Batch-N rather than MatVec");
        for(int i=0;i<11;i++)for(int j=0;j<2;j++)near(x[i][j+1],result[i][j],"slice");
    }
    public static void main(String[] args){
        checkRecurrent();checkAttention();checkHybrid();checkBatchOperator();
        System.out.println("[KAI-QWEN35-BATCH-OPERATORS] RESULT=PASS checks="+checks);
    }
}
