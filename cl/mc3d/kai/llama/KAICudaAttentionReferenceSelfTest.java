package cl.mc3d.kai.llama;

import java.util.Random;

/** Deterministic baseline for all experimental FP16 cache/Flash kernel versions. */
public final class KAICudaAttentionReferenceSelfTest {
    private KAICudaAttentionReferenceSelfTest() { }
    private static void check(boolean yes,String what){if(!yes)throw new AssertionError(what);}
    public static void main(String[] args){
        int cases=0;
        for(int[] shape:new int[][]{{1,1,1,8},{1,4,2,16},{4,8,2,32},{7,8,2,64},{8,32,8,128},{16,8,2,128}}){
            int batch=shape[0],qh=shape[1],kh=shape[2],dim=shape[3],start=5,capacity=64;
            Random r=new Random(4700+cases);
            float[] query=new float[batch*qh*dim],keyBatch=new float[batch*kh*dim],valueBatch=new float[batch*kh*dim];
            for(int i=0;i<query.length;i++)query[i]=(r.nextFloat()-.5f)*.4f;
            for(int i=0;i<keyBatch.length;i++){keyBatch[i]=(r.nextFloat()-.5f)*.3f;valueBatch[i]=(r.nextFloat()-.5f)*.3f;}
            float[] keys=new float[kh*capacity*dim],values=new float[keys.length];
            // Include history before the appended batch.
            for(int h=0;h<kh;h++)for(int p=0;p<start;p++)for(int d=0;d<dim;d++){
                int i=(h*capacity+p)*dim+d;
                keys[i]=(r.nextFloat()-.5f)*.3f;values[i]=(r.nextFloat()-.5f)*.3f;
            }
            short[] halfK=KAICudaAttentionReference.pack(keys),halfV=KAICudaAttentionReference.pack(values);
            KAICudaAttentionReference.append(halfK,halfV,keyBatch,valueBatch,start,batch,capacity,kh,dim);
            for(int b=0;b<batch;b++)for(int h=0;h<kh;h++)for(int d=0;d<dim;d++){
                int src=(b*kh+h)*dim,dst=(h*capacity+start+b)*dim+d;
                keys[dst]=keyBatch[src+d];values[dst]=valueBatch[src+d];
            }
            float[] fp32=KAICudaAttentionReference.attentionF32(query,keys,values,start,batch,capacity,qh,kh,dim);
            float[] fp16=KAICudaAttentionReference.attentionFp16Online(query,halfK,halfV,start,batch,capacity,qh,kh,dim);
            float maxAbs=0;
            for(int i=0;i<fp32.length;i++)maxAbs=Math.max(maxAbs,Math.abs(fp32[i]-fp16[i]));
            check(maxAbs<0.002f,"FP16 causal online parity case="+cases+" error="+maxAbs);
            cases++;
        }
        for(float sample:new float[]{0f,1f,-1f,.3333f,65504f,-3.14159f,0.000062f}) {
            short h=Float.floatToFloat16(sample);
            check(Float.isFinite(Float.float16ToFloat(h)),"finite FP16 roundtrip");cases++;
        }
        try{KAICudaAttentionReference.attentionF32(new float[4],new float[64],new float[64],0,1,1,3,2,4);throw new AssertionError("invalid GQA accepted");}
        catch(IllegalArgumentException expected){cases++;}
        System.out.println("KAICudaAttentionReferenceSelfTest PASS cases="+cases);
    }
}
