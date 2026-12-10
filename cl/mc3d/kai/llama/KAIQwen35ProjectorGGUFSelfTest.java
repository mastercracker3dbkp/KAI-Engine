package cl.mc3d.kai.llama;

import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/** Deterministic miniature GGUF metadata regression, not real mmproj inference. */
public final class KAIQwen35ProjectorGGUFSelfTest {
    private KAIQwen35ProjectorGGUFSelfTest() { }
    private static void u32(DataOutputStream d,long v) throws java.io.IOException {
        for(int i=0;i<4;i++)d.writeByte((int)(v >>> (8*i)) & 0xff);
    }
    private static void u64(DataOutputStream d,long v) throws java.io.IOException {
        for(int i=0;i<8;i++)d.writeByte((int)(v >>> (8*i)) & 0xff);
    }
    private static void string(DataOutputStream d,String value) throws java.io.IOException {
        byte[] data=value.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        u64(d,data.length);d.write(data);
    }
    private static Path fixture() throws java.io.IOException {
        LinkedHashMap<String,Object> meta=new LinkedHashMap<>();
        meta.put("general.architecture","clip");
        meta.put("general.type","mmproj");
        meta.put("general.name","Qwen3.5-9B");
        meta.put("clip.has_vision_encoder",true);
        meta.put("clip.projector_type","qwen3vl_merger");
        meta.put("clip.vision.projection_dim",4096);
        meta.put("clip.vision.image_size",768);
        meta.put("clip.vision.patch_size",16);
        meta.put("clip.vision.spatial_merge_size",2);
        meta.put("clip.vision.embedding_length",1152);
        meta.put("clip.vision.block_count",27);
        meta.put("clip.vision.attention.head_count",16);
        Path f=Files.createTempFile("kai-qwen35-mmproj-header-",".gguf");
        try(DataOutputStream d=new DataOutputStream(Files.newOutputStream(f))) {
            d.write(new byte[]{'G','G','U','F'});u32(d,3);u64(d,2);u64(d,meta.size());
            for(var entry:meta.entrySet()) {
                string(d,entry.getKey());Object value=entry.getValue();
                if(value instanceof String v) {u32(d,8);string(d,v);}
                else if(value instanceof Boolean v) {u32(d,7);d.writeByte(v?1:0);}
                else if(value instanceof Integer v) {u32(d,4);u32(d,v);}
                else throw new AssertionError("fixture metadata type");
            }
            for(String name:new String[]{"v.patch_embd.weight","mm.0.weight"}) {
                string(d,name);u32(d,2);u64(d,4);u64(d,4);u32(d,0);u64(d,0);
            }
            d.write(new byte[64]);
        }
        return f;
    }
    public static void main(String[] ignored) throws Exception {
        Path path=fixture();
        try {
            var info=KAIQwen35ProjectorGGUF.readHeader(path);
            if(info.tensorNames().size()!=2 || !"mmproj".equals(info.metadata().get("general.type")))
                throw new AssertionError("header parsing");
            var model=Map.<String,Object>of("general.architecture","qwen35",
                    "general.name","Qwen3.5-9B", "qwen35.embedding_length",4096);
            var result=KAIQwen35VisionPreflight.inspect(model,info.metadata(),info.tensorNames());
            if(result.projection()!=4096 || result.visionBlocks()!=27 || result.patchSize()!=16)
                throw new AssertionError("projector contract");
            boolean rejected=false;
            try{KAIQwen35VisionPreflight.inspect(Map.of("general.architecture","qwen35",
                    "general.name","Qwen3.5-4B","qwen35.embedding_length",4096),
                    info.metadata(),info.tensorNames());}
            catch(IllegalArgumentException expected){rejected=expected.getMessage().contains("MODEL_SIZE_MISMATCH");}
            if(!rejected)throw new AssertionError("mixed projector models not rejected");
            System.out.println("QWEN35_PROJECTOR_GGUF_HEADER PASS: metadata, tensor directory, compatibility, mismatch");
        } finally {Files.deleteIfExists(path);}
    }
}
