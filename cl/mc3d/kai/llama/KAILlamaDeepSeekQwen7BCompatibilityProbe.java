package cl.mc3d.kai.llama;

import java.nio.file.Path;
import java.util.EnumMap;
import java.util.Map;

/** Validates the selected real certification model without executing a full 7B forward. */
public final class KAILlamaDeepSeekQwen7BCompatibilityProbe {
    public Result inspect(Path path){
        KAIGGUFModelData data=new KAIBasicGGUFLoader().load(path,KAILlamaLoadMode.MMAP);
        try {
            Map<KAITensorType,Integer> counts=new EnumMap<>(KAITensorType.class);
            for(KAIGGUFTensor t:data.tensors()) counts.merge(t.type(),1,Integer::sum);
            String arch=data.architecture();
            String pre=data.metadataString("tokenizer.ggml.pre");
            boolean topology="qwen2".equalsIgnoreCase(arch)
                    && data.layerCount()==28 && data.embeddingSize()==3584
                    && data.metadataInt("qwen2.feed_forward_length",0)==18944
                    && data.metadataInt("qwen2.attention.head_count",0)==28
                    && data.metadataInt("qwen2.attention.head_count_kv",0)==4;
            boolean types=counts.getOrDefault(KAITensorType.Q4_K,0)>0
                    && counts.getOrDefault(KAITensorType.Q6_K,0)>0
                    && counts.getOrDefault(KAITensorType.F32,0)>0;
            boolean biases=data.hasTensor("blk.0.attn_q.bias")
                    && data.hasTensor("blk.0.attn_k.bias")
                    && data.hasTensor("blk.0.attn_v.bias");
            boolean tokenizer="deepseek-r1-qwen".equalsIgnoreCase(pre);
            boolean large=data.sizeBytes()>Integer.MAX_VALUE && data.windowedStorage();
            boolean certified=topology&&types&&biases&&tokenizer&&large;
            return new Result(certified,data.sizeBytes(),data.tensorCount(),data.storageKind(),arch,pre,
                    counts.getOrDefault(KAITensorType.F32,0),counts.getOrDefault(KAITensorType.Q4_K,0),
                    counts.getOrDefault(KAITensorType.Q6_K,0),topology,biases,tokenizer,large,
                    certified?"Selected DeepSeek/Qwen2 Q4_K_M GGUF is compatible with V6.20 readiness path"
                            :"Selected GGUF does not match the V6.20 DeepSeek/Qwen2 target contract");
        } finally { data.close(); }
    }

    public record Result(boolean certified,long sizeBytes,int tensorCount,String storageKind,String architecture,
                         String tokenizerPre,int f32Tensors,int q4KTensors,int q6KTensors,boolean topologyCertified,
                         boolean qkvBiasesCertified,boolean tokenizerPreCertified,boolean largeGGUFCertified,String detail){}
}
