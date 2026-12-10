package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelPlacement;

/** Portable regression: only attention layers accrue KV bytes per token. */
public final class KAIHybridMemoryPlannerSelfTest {
    private KAIHybridMemoryPlannerSelfTest() { }
    public static void main(String[] args) {
        var normal = KAILlamaMemoryPlanner.planGeometry(
                KAIModelPlacement.GPU, 16_000_000_000L, 512_000_000L,
                256_000_000L, 5_000_000_000L, 32, 8, 128,
                8192, 4096, 48, 16, KAILlamaMemoryPlanner.Policy.ADAPTIVE);
        var hybrid = KAILlamaMemoryPlanner.planGeometryWithFixedState(
                KAIModelPlacement.GPU, 16_000_000_000L, 512_000_000L,
                256_000_000L, 5_000_000_000L, 8, 8, 128,
                8192, 4096, 48, 16, KAILlamaMemoryPlanner.Policy.ADAPTIVE,
                64L*1024L*1024L);
        if(hybrid.bytesPerContextToken()*4 != normal.bytesPerContextToken()
                || hybrid.requestedKvBytes()*4 != normal.requestedKvBytes())
            throw new AssertionError("recurrent layers counted as KV layers");
        if(hybrid.workspaceBytes() < normal.workspaceBytes()+64L*1024L*1024L)
            throw new AssertionError("recurrent fixed state was not reserved");
        boolean rejected=false;
        try {KAILlamaMemoryPlanner.planGeometryWithFixedState(
                KAIModelPlacement.GPU,16_000_000_000L,512_000_000L,
                256_000_000L,5_000_000_000L,8,8,128,
                8192,4096,48,16,KAILlamaMemoryPlanner.Policy.ADAPTIVE,-1);}
        catch(IllegalArgumentException ok){rejected=true;}
        if(!rejected)throw new AssertionError("negative recurrent bytes accepted");
        System.out.println("HYBRID_MEMORY_PLANNER PASS recurrentFixed=64MiB kvAttentionOnly=8/32 backwardCompatible=PASS");
    }
}
