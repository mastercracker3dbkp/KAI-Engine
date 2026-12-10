package cl.mc3d.kai.llama;

import java.awt.image.BufferedImage;
import java.util.Map;

/** Verifies that real video temporal patch pairs do not collapse to a still. */
public final class KAIQwen35VideoPatchSelfTest {
    public static void main(String[] args) {
        var txt=Map.<String,Object>of("general.architecture","qwen35", "general.name","Qwen3.5-9B", "qwen35.embedding_length",4096);
        var clip=Map.<String,Object>ofEntries(
            Map.entry("general.architecture","clip"),
            Map.entry("general.type","mmproj"),
            Map.entry("general.name","Qwen3.5-9B"),
            Map.entry("clip.has_vision_encoder",true),
            Map.entry("clip.projector_type","qwen3vl_merger"),
            Map.entry("clip.vision.image_size",768),
            Map.entry("clip.vision.patch_size",16),
            Map.entry("clip.vision.spatial_merge_size",2),
            Map.entry("clip.vision.embedding_length",1152),
            Map.entry("clip.vision.projection_dim",4096),
            Map.entry("clip.vision.attention.head_count",16),
            Map.entry("clip.vision.block_count",27));
        // Metadata names/types are validated in the companion preflight test;
        // this test isolates temporal assembly and uses that reference fixture.
        KAIQwen35VisionPreflight.Geometry geometry = KAIQwen35VisionPreflight.inspect(txt,clip,java.util.Set.of("v.patch_embd.weight","mm.0.weight"));
        BufferedImage before=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        BufferedImage after=new BufferedImage(64,64,BufferedImage.TYPE_INT_RGB);
        for(int y=0;y<64;y++)for(int x=0;x<64;x++){
            before.setRGB(x,y,0x000000);
            after.setRGB(x,y,0x00FFFFFF);
        }
        var options=new KAIQwen35ImagePatchProcessor.Options(1024,4096,2);
        var pair=KAIQwen35ImagePatchProcessor.prepareVideoPair(before,after,geometry,options);
        if(pair.patchCount()!=16 || pair.mergedTokenCount()!=4)throw new AssertionError("visual tokens");
        float[] p=pair.patchValues()[0];
        int px=pair.patchSize()*pair.patchSize();
        for(int channel=0;channel<3;channel++){
            if(Math.abs(p[channel*2*px]-(-1f))>1e-5 || Math.abs(p[channel*2*px+px]-1f)>1e-5)
                throw new AssertionError("Video temporal slices collapsed");
        }
        var timed=KAIQwen35ImagePatchProcessor.prepareTimedVideoPair(before,74088,after,1080600,geometry,options);
        if(timed.earlierPtsUs()!=74088 || timed.laterPtsUs()!=1080600)
            throw new AssertionError("PTS not preserved");
        boolean badPts=false;
        try { KAIQwen35ImagePatchProcessor.prepareTimedVideoPair(after,100, before,100,geometry,options); }
        catch(IllegalArgumentException expected){badPts=true;}
        if(!badPts)throw new AssertionError("Out-of-order video accepted");
        boolean bad=false;
        try { KAIQwen35ImagePatchProcessor.prepareVideoPair(before,new BufferedImage(32,64,1),geometry,options); }
        catch(IllegalArgumentException expected){bad=true;}
        if(!bad)throw new AssertionError("mismatched video shape accepted");
        System.out.println("QWEN35_VIDEO_PATCH_PAIR PASS sourceTemporalSlices=2 mergedTokens=4 pts=MONOTONIC stillReplication=DISABLED; encoder=NOT_EXECUTED");
    }
}
