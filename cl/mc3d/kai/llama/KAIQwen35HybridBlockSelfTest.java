package cl.mc3d.kai.llama;

/** Portable synthetic test of the shared Qwen3.5 residual/FFN layer semantics. */
public final class KAIQwen35HybridBlockSelfTest {
    private KAIQwen35HybridBlockSelfTest() {}
    public static void main(String[] args) {
        float[] ones={1,1,1,1};
        float[] zeros={0,0,0,0};
        var gate=KAIQwen35DeltaLayer.Projection.dense(4,4,new float[16]);
        var up=KAIQwen35DeltaLayer.Projection.dense(4,4,new float[16]);
        var down=KAIQwen35DeltaLayer.Projection.dense(4,4,new float[16]);
        var weights=new KAIQwen35HybridBlock.Weights(4,4,1e-5f,ones,ones,gate,up,down);
        var recurrent=new KAIQwen35HybridBlock(weights,(normalized,pos)->new float[4]);
        float[] x={1,2,3,4};
        float[] y=recurrent.forward(x,0);
        for(int i=0;i<x.length;i++) if(y[i]!=x[i])throw new AssertionError("Zero branch must preserve input");
        var other = new KAIQwen35HybridBlock(weights,(normalized,pos)->new float[]{1,1,1,1});
        float[] out=other.forward(x,0);
        for(int i=0;i<x.length;i++) if(out[i]!=x[i]+1)throw new AssertionError("Attention residual mismatch");
        var ffOnes=KAIQwen35DeltaLayer.Projection.dense(4,4,new float[]{
                1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
        var nonzero=new KAIQwen35HybridBlock(new KAIQwen35HybridBlock.Weights(
                4,4,1e-5f,ones,ones,ffOnes,ffOnes,ffOnes),(n,pos)->new float[4]);
        float[] changed=nonzero.forward(x,0);
        if(changed[0] == x[0] || changed[1] == x[1])
            throw new AssertionError("SwiGLU FFN must contribute to residual");
        System.out.println("QWEN35 HYBRID RESIDUAL/FFN PASS (synthetic; no GGUF weights)");
    }
}
