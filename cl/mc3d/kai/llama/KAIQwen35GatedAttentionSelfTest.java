package cl.mc3d.kai.llama;

/** Synthetic full-attention GQA+gating tests, independent of GGUF. */
public final class KAIQwen35GatedAttentionSelfTest {
    private KAIQwen35GatedAttentionSelfTest() {}
    public static void main(String[] x) {
        var qg = KAIQwen35DeltaLayer.Projection.dense(8,4,new float[]{
                // head 0: q=(input 0, input 1), gate=(0, 0)
                1,0,0,0, 0,1,0,0, 0,0,0,0, 0,0,0,0,
                // head 1: q=(input 2, input 3), gate=(0, 0)
                0,0,1,0, 0,0,0,1, 0,0,0,0, 0,0,0,0});
        var kv=KAIQwen35DeltaLayer.Projection.dense(2,4,new float[]{1,0,0,0, 0,1,0,0});
        var identity=KAIQwen35DeltaLayer.Projection.dense(4,4,new float[]{
                1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1});
        var w=new KAIQwen35GatedAttentionCpu.Weights(4,2,1,2,2,1e-6f,10000f,true,
                qg,kv,kv,identity,new float[]{1,1},new float[]{1,1});
        var state=new KAIQwen35GatedAttentionCpu.KVState(1,2,10);
        var attention=new KAIQwen35GatedAttentionCpu(w,state);
        float[] y=attention.step(new float[]{3,4,5,6},0);
        // Both query heads share one KV head, gate=0 -> sigmoid=0.5
        if(state.usedTokens()!=1 || Math.abs(y[0]-1.5f)>1e-6f || Math.abs(y[2]-1.5f)>1e-6f)
            throw new AssertionError("GQA shared KV and sigmoid gate at first token");
        float[] z=attention.step(new float[]{0.1f,2f,0.3f,4f},1);
        if(state.usedTokens()!=2 || !Float.isFinite(z[0]) || z[0]==y[0])
            throw new AssertionError("causal softmax / KV continuation");
        try {attention.step(new float[]{1,2,3,4},1); throw new AssertionError("should reject replay"); }
        catch(IllegalArgumentException expected) {
            if(!expected.getMessage().contains("POSITION_OR_INPUT"))throw expected;
        }
        state.clear();
        float[] restored=attention.step(new float[]{3,4,5,6},0);
        if(Math.abs(restored[0]-y[0])>1e-6f) throw new AssertionError("state reset");
        checkMropeEquivalence();
        System.out.println("QWEN35 GATED ATTENTION CPU PASS gatedGqa=PASS mropeText=PASS"
                + " multimodalAxis=PASS (synthetic; real GGUF/CUDA not certified)");
    }
    private static void checkMropeEquivalence() {
        // A small four-dimensional head and partial rotary dim 4 contain
        // one temporal pair and one height pair. Identical logical axes
        // must be numerically equal to the single-axis legacy reference;
        // visual height must produce a distinct key/query rotation.
        float[] qgRows = new float[8 * 4];
        for (int d=0;d<4;d++)qgRows[d*4+d]=1f;
        var qg = KAIQwen35DeltaLayer.Projection.dense(8,4,qgRows);
        float[] identity = new float[16];
        for(int d=0;d<4;d++)identity[d*4+d]=1f;
        var kv=KAIQwen35DeltaLayer.Projection.dense(4,4,identity);
        var weights=new KAIQwen35GatedAttentionCpu.Weights(4,1,1,4,4,1e-6f,10000f,true,
                qg,kv,kv,kv,new float[]{1,1,1,1},new float[]{1,1,1,1});
        float[] first={1,2,3,4},second={-2,4,1,-3};
        var legacy=new KAIQwen35GatedAttentionCpu(weights,
                new KAIQwen35GatedAttentionCpu.KVState(1,4,4));
        var alignedSchedule=new KAIQwen35RopeSchedule();
        var aligned=new KAIQwen35GatedAttentionCpu(weights,
                new KAIQwen35GatedAttentionCpu.KVState(1,4,4),
                alignedSchedule,new int[]{1,1,0,0});
        alignedSchedule.prepare(0,null);
        float[] x0=aligned.step(first,0);
        alignedSchedule.commit(0);
        alignedSchedule.prepare(1,new int[]{1,1,1,1});
        float[] x1=aligned.step(second,1);
        alignedSchedule.commit(1);
        float[] y0=legacy.step(first,0),y1=legacy.step(second,1);
        for(int d=0;d<4;d++) {
            if(Math.abs(x0[d]-y0[d])>1e-6f || Math.abs(x1[d]-y1[d])>1e-6f)
                throw new AssertionError("QWEN35_FULL_ATTENTION_TEXT_MROPE_MISMATCH dim="+d);
        }
        var spatialSchedule=new KAIQwen35RopeSchedule();
        var spatial=new KAIQwen35GatedAttentionCpu(weights,
                new KAIQwen35GatedAttentionCpu.KVState(1,4,4),
                spatialSchedule,new int[]{1,1,0,0});
        spatialSchedule.prepare(0,null);
        spatial.step(first,0);
        spatialSchedule.commit(0);
        spatialSchedule.prepare(1,new int[]{1,1,9,1});
        float[] spatialOutput=spatial.step(second,1);
        spatialSchedule.commit(1);
        boolean differing=false;
        for(int d=0;d<4;d++)if(Math.abs(spatialOutput[d]-y1[d])>1e-6f)differing=true;
        if(!differing)throw new AssertionError("QWEN35_FULL_ATTENTION_VISUAL_AXIS_IGNORED");
        if(spatial.state().usedTokens()!=2)
            throw new AssertionError("QWEN35_FULL_ATTENTION_MULTIMODAL_KV_DESYNC");
    }
}
