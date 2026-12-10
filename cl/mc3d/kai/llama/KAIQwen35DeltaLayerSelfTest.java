package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Random;

/** Test only the fully projected recurrent SUBLAYER; no claim of full decoder. */
public final class KAIQwen35DeltaLayerSelfTest {
    private KAIQwen35DeltaLayerSelfTest() {}
    public static void main(String[] args) {
        var w=fixture();
        KAIQwen35DeltaLayer continuous=new KAIQwen35DeltaLayer(w);
        KAIQwen35DeltaLayer restored=new KAIQwen35DeltaLayer(w);
        Random r=new Random(773); float[][] input=new float[32][4];
        for(int t=0;t<input.length;t++)for(int d=0;d<4;d++)input[t][d]=(r.nextFloat()-.5f)*.5f;
        float[][] a=new float[32][],b=new float[32][];
        for(int i=0;i<32;i++)a[i]=continuous.step(input[i]);
        for(int i=0;i<13;i++)b[i]=restored.step(input[i]);
        var cp=restored.checkpoint();
        restored.reset();
        restored.restore(cp);
        for(int i=13;i<32;i++)b[i]=restored.step(input[i]);
        for(int i=0;i<32;i++)for(int j=0;j<4;j++)near(a[i][j],b[i][j],1e-6f);
        if(restored.tokensProcessed()!=32)throw new AssertionError("token counter");
        restored.reset();
        for(int i=0;i<32;i++) {
            float[] again=restored.step(input[i]);
            for(int j=0;j<4;j++)near(a[i][j],again[j],1e-6f);
        }
        // Independent double-precision mathematical reference for one projected
        // delta step; not derived from this Java implementation's outputs.
        float[] reference=new KAIQwen35DeltaLayer(fixture()).step(new float[]{.2f,-.1f,.4f,-.3f});
        float[] expected={-3.8698575e-5f,-1.4463621e-4f,1.5907838e-4f,1.2236284e-5f};
        for(int i=0;i<expected.length;i++)near(expected[i],reference[i],3e-6f);
        // independent zero recurrence reference when beta=0 and zero initial state:
        // all gated-delta outputs must remain exactly zero, including FFN-free output.
        var wz=fixtureWithBeta(-100f);
        var z=new KAIQwen35DeltaLayer(wz);
        float[] zero=z.step(input[0]);
        for(float f:zero)if(Math.abs(f)>1e-5f)throw new AssertionError("zero delta rule "+f);
        boolean rejected=false;
        try{restored.step(new float[3]);}catch(IllegalArgumentException ok){rejected=true;}
        if(!rejected)throw new AssertionError("bad input accepted");
        System.out.println("QWEN35_DELTA_LAYER_FULL_SUBLAYER PASS tokens=32 checkpoint=13+19 reset=PASS zero=PASS errors=PASS; full_decoder=NOT_IMPLEMENTED");
    }
    private static void near(float a,float b,float tol) {
        if(!Float.isFinite(a)||!Float.isFinite(b)||Math.abs(a-b)>tol)throw new AssertionError(a+" != "+b);
    }
    private static KAIQwen35DeltaLayer.Weights fixture(){return fixtureWithBeta(.2f);}
    private static KAIQwen35DeltaLayer.Weights fixtureWithBeta(float beta) {
        // Embedding=4, keyHeads=1, valueHeads=2, keyDim=2, valueDim=2, convDim=8.
        var qkv=scale(8,4,.07f); var z=scale(4,4,.05f);
        var b=KAIQwen35DeltaLayer.Projection.dense(2,4,new float[]{beta,0,0,0,beta,0,0,0});
        var alpha=scale(2,4,.03f); var out=scale(4,4,.09f);
        float[] conv=new float[8*3];
        for(int c=0;c<8;c++){conv[c*3+1]=.1f;conv[c*3+2]=.8f;}
        return new KAIQwen35DeltaLayer.Weights(4,1,2,2,2,3,1e-6f,qkv,z,b,alpha,out,conv,
                new float[]{0f,.1f},new float[]{-.3f,.2f},new float[]{1f,.9f});
    }
    private static KAIQwen35DeltaLayer.Projection scale(int rows,int cols,float factor){
        float[] data=new float[rows*cols];
        for(int r=0;r<rows;r++)for(int c=0;c<cols;c++)data[r*cols+c]=(float)Math.sin(r*2+c+1)*factor;
        return KAIQwen35DeltaLayer.Projection.dense(rows,cols,data);
    }
}
