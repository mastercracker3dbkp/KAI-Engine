package cl.mc3d.kai.llama;

import java.awt.image.BufferedImage;
import java.io.File;
import javax.imageio.ImageIO;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/** Deterministic still-image patchification test; NOT a vision-model test. */
public final class KAIQwen35ImagePatchSelfTest {
    private static KAIQwen35VisionPreflight.Geometry geometry(){
        Map<String,Object> text=new HashMap<>();
        text.put("general.architecture","qwen35");text.put("general.name","Qwen3.5-9B");
        text.put("qwen35.embedding_length",4096);
        Map<String,Object> proj=new HashMap<>();
        proj.put("general.architecture","clip");proj.put("general.type","mmproj");
        proj.put("general.name","Qwen3.5-9B");proj.put("clip.has_vision_encoder",true);
        proj.put("clip.projector_type","qwen3vl_merger");
        proj.put("clip.vision.projection_dim",4096);proj.put("clip.vision.image_size",768);
        proj.put("clip.vision.patch_size",16);proj.put("clip.vision.spatial_merge_size",2);
        proj.put("clip.vision.embedding_length",1152);proj.put("clip.vision.block_count",27);
        proj.put("clip.vision.attention.head_count",16);
        return KAIQwen35VisionPreflight.inspect(text,proj,Set.of("v.patch_embd.weight","mm.0.weight"));
    }
    private static void eq(int expected,int actual){
        if(expected!=actual)throw new AssertionError("expected "+expected+" found "+actual);
    }
    private static void close(float expected,float actual){
        if(Math.abs(expected-actual)>1e-5f)throw new AssertionError("expected "+expected+" found "+actual);
    }
    public static void main(String[] args) throws Exception {
        var g=geometry();
        BufferedImage image=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        // Each 16x16 patch has a unique red value: patch-index -> pixels.
        for(int y=0;y<64;y++)for(int x=0;x<64;x++) {
            int patchIndex=(y/16)*4+(x/16);
            image.setRGB(x,y,(patchIndex*16)<<16);
        }
        var p=KAIQwen35ImagePatchProcessor.prepare(image,g,
                new KAIQwen35ImagePatchProcessor.Options(4096,4096,2));
        eq(64,p.resizedWidth());eq(64,p.resizedHeight());
        eq(4,p.gridH());eq(4,p.gridW());eq(2,p.mergedGridH());eq(2,p.mergedGridW());
        eq(16,p.patchCount());eq(4,p.mergedTokenCount());eq(1536,p.patchValueCount());
        int[] expectedPatchIndex={0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15};
        for(int i=0;i<16;i++){
            float expected=(expectedPatchIndex[i]*16/127.5f)-1f;
            close(expected,p.patchValues()[i][0]);
            // Temporal replicate within channel R (16*16 values per temporal slice)
            close(expected,p.patchValues()[i][256]);
            close(-1f,p.patchValues()[i][512]); // green channel
            close(-1f,p.patchValues()[i][1024]); // blue channel
        }
        BufferedImage black=new BufferedImage(32,32,BufferedImage.TYPE_INT_RGB);
        var b=KAIQwen35ImagePatchProcessor.prepare(black,g,
                new KAIQwen35ImagePatchProcessor.Options(1024,1024,2));
        eq(4,b.patchCount());eq(1,b.mergedTokenCount());
        eq(1,b.gridT());
        float[][] mockProjection=new float[b.mergedTokenCount()][g.projection()];
        KAIQwen35ImagePatchProcessor.validateProjectedEmbeddings(b,g,mockProjection);
        boolean badProjection=false;
        try { KAIQwen35ImagePatchProcessor.validateProjectedEmbeddings(b,g,new float[2][4096]); }
        catch(IllegalArgumentException e){badProjection=e.getMessage().contains("COUNT_MISMATCH");}
        if(!badProjection)throw new AssertionError("expected projection-count rejection");
        close(-1f,b.patchValues()[0][0]);
        var resized=KAIQwen35ImagePatchProcessor.smartResize(392,850,32,65536,1024*1024);
        eq(384,resized[0]);eq(864,resized[1]);
        boolean rejected=false;
        try{KAIQwen35ImagePatchProcessor.smartResize(1,1000,32,65536,1024*1024);}
        catch(IllegalArgumentException e){rejected=e.getMessage().contains("ASPECT_RATIO");}
        if(!rejected)throw new AssertionError("expected aspect-ratio rejection");
        System.out.println("QWEN35_IMAGE_PATCH_PREPROCESS PASS: 16 ordered patches, temporal replication, resize, budgets");
        if(args.length>0){
            BufferedImage real=ImageIO.read(new File(args[0]));
            if(real==null)throw new AssertionError("invalid photo path");
            var sampled=KAIQwen35ImagePatchProcessor.prepare(real,g,
                    KAIQwen35ImagePatchProcessor.Options.boundedDefault());
            System.out.println("QWEN35_REAL_IMAGE_INPUT_PREPARED source="
                    +real.getWidth()+"x"+real.getHeight()+" resized="
                    +sampled.resizedWidth()+"x"+sampled.resizedHeight()
                    +" patchCount="+sampled.patchCount()
                    +" visualTokens="+sampled.mergedTokenCount());
        }
        System.out.println("NOTE: This does not execute mmproj or Qwen3.5 inference");
    }
}
