package cl.mc3d.kai.llama;

import java.util.Random;

/** Portable deterministic checks for prefill/decode parity and sequence isolation. */
public final class KAIQwen35RecurrentLayerStateSelfTest {
    private static void close(float[] a,float[] b) {
        if(a.length!=b.length) throw new AssertionError("length mismatch");
        for(int i=0;i<a.length;i++)
            if(Math.abs(a[i]-b[i])>2e-5f*Math.max(1f,Math.abs(a[i])))
                throw new AssertionError("index="+i+" actual="+a[i]+" expected="+b[i]);
    }
    private static KAIQwen35RecurrentLayerState layer(int index) {
        float[] w=new float[20];
        for(int i=0;i<w.length;i++)w[i]=(float)((i%4+1)*.1);
        return new KAIQwen35RecurrentLayerState(index,2,4,3,2,5,4,w,null);
    }
    private static void step(KAIQwen35RecurrentLayerState l,float[][] in,int t,float[][] out) {
        float[] conv=l.convolve(in[t]);
        float[] q=new float[6], k=new float[6], v=new float[8];
        for(int i=0;i<6;i++) {q[i]=conv[i%5]*.2f+i*.01f; k[i]=conv[(i+1)%5]*.3f;}
        for(int i=0;i<8;i++)v[i]=conv[i%5]*.1f+i*.02f;
        out[t]=l.recur(q,k,v,new float[]{-.1f,-.2f,-.3f,-.4f},
            new float[]{.3f,.4f,.5f,.6f});
    }
    public static void main(String[] args) {
        Random random=new Random(3509);
        float[][] samples=new float[32][5];
        for(float[] row:samples)for(int i=0;i<row.length;i++)row[i]=random.nextFloat()-.5f;
        KAIQwen35RecurrentLayerState entire=layer(3), split=layer(3);
        float[][] fullOut=new float[32][], splitOut=new float[32][];
        for(int i=0;i<samples.length;i++)step(entire,samples,i,fullOut);
        for(int i=0;i<13;i++)step(split,samples,i,splitOut);
        var checkpoint=split.checkpoint();
        var resumed=layer(3);
        resumed.restore(checkpoint);
        for(int i=13;i<samples.length;i++)step(resumed,samples,i,splitOut);
        for(int i=0;i<13;i++)close(fullOut[i],splitOut[i]);
        for(int i=13;i<samples.length;i++)close(fullOut[i],splitOut[i]);
        if(entire.recurrentTokens()!=resumed.recurrentTokens()) throw new AssertionError("recurrent position mismatch");
        if(resumed.recurrentTokens()!=32 || resumed.convolutionTokens()!=32)
            throw new AssertionError("sequence position mismatch");
        resumed.reset();
        if(resumed.recurrentTokens()!=0 || resumed.convolutionTokens()!=0)
            throw new AssertionError("reset didn't clear sequence state");
        try {layer(2).restore(checkpoint);throw new AssertionError("cross-layer restore accepted");}
        catch(IllegalArgumentException expected) { }
        KAIQwen35RecurrentLayerState wrongShape = new KAIQwen35RecurrentLayerState(3,1,4,3,2,
                5,4,new float[20],null);
        try { wrongShape.restore(checkpoint); throw new AssertionError("cross-geometry restore accepted"); }
        catch(IllegalArgumentException expected) { }
        if(wrongShape.recurrentTokens()!=0 || wrongShape.convolutionTokens()!=0)
            throw new AssertionError("failed restore mutated sequence");
        System.out.println("QWEN35_RECURRENT_STATE_CHECKPOINT PASS prefill=13 decode=19 isolation=PASS");
    }
}
