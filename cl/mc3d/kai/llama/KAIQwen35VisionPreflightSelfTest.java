package cl.mc3d.kai.llama;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/** Metadata-only self-test. NOT a Qwen3.5 photograph decoder. */
public final class KAIQwen35VisionPreflightSelfTest {
    private static Map<String,Object> text() {
        Map<String,Object> m=new HashMap<>();
        m.put("general.architecture","qwen35");
        m.put("general.name","Qwen3.5-9B");
        m.put("qwen35.embedding_length",4096);
        return m;
    }
    private static Map<String,Object> projector() {
        Map<String,Object> m=new HashMap<>();
        m.put("general.architecture","clip");
        m.put("general.type","mmproj");
        m.put("general.name","Qwen3.5-9B");
        m.put("clip.has_vision_encoder",true);
        m.put("clip.projector_type","qwen3vl_merger");
        m.put("clip.vision.projection_dim",4096);
        m.put("clip.vision.image_size",768);
        m.put("clip.vision.patch_size",16);
        m.put("clip.vision.spatial_merge_size",2);
        m.put("clip.vision.embedding_length",1152);
        m.put("clip.vision.block_count",27);
        m.put("clip.vision.attention.head_count",16);
        return m;
    }
    private static void rejects(Runnable r,String fragment){
        try{r.run();throw new AssertionError("Expected rejection: "+fragment);}
        catch(IllegalArgumentException expected){
            if(!expected.getMessage().contains(fragment))throw new AssertionError(expected);
        }
    }
    public static void main(String[] args){
        Set<String> tensors=Set.of("v.patch_embd.weight","mm.0.weight");
        var geometry=KAIQwen35VisionPreflight.inspect(text(),projector(),tensors);
        if(geometry.projection()!=4096 || geometry.visionTokensPerImage()!=576
                || geometry.inferenceCertified()) throw new AssertionError();
        var p=projector();p.put("clip.vision.projection_dim",3584);
        final var wrongProjection=p;
        rejects(()->KAIQwen35VisionPreflight.inspect(text(),wrongProjection,tensors),"PROJECTION_DIM_MISMATCH");
        p=projector();p.put("general.name","Qwen3.5-4B");
        final var mismatch=p;
        rejects(()->KAIQwen35VisionPreflight.inspect(text(),mismatch,tensors),"MODEL_SIZE_MISMATCH");
        p=projector();p.put("clip.projector_type","llava");
        final var wrongProjector=p;
        rejects(()->KAIQwen35VisionPreflight.inspect(text(),wrongProjector,tensors),"PROJECTOR_UNSUPPORTED");
        p=projector();p.put("clip.vision.patch_size",15);
        final var wrongGrid=p;
        rejects(()->KAIQwen35VisionPreflight.inspect(text(),wrongGrid,tensors),"PATCH_HEAD_GEOMETRY_MISMATCH");
        rejects(()->KAIQwen35VisionPreflight.inspect(text(),projector(),Set.of("mm.0.weight")),
                "TENSORS_INCOMPLETE");
        System.out.println("QWEN35_VISION_PREFLIGHT PASS (metadata compatibility only; no image inference)");
    }
}
