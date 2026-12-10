package cl.mc3d.kai.llama;

import java.nio.*;
import java.nio.file.Path;
import java.util.*;

/** Synthetic GGUF regression: Qwen3 conventional and wide per-head attention. */
public final class KAIQwen3WideAttentionSelfTest {
    private KAIQwen3WideAttentionSelfTest() { }
    public static void main(String[] args) {
        exercise(8, false);
        exercise(16, false);
        exercise(16, true);
        System.out.println("PASS Qwen3 standard/wide attention topology, norm, RoPE and KV dimensions");
    }
    private static void exercise(int headDim, boolean explicitMetadata) {
        int hidden=32,ffn=64,heads=4,kvheads=2,vocab=16;
        ArrayList<TSpec> specs=new ArrayList<>();
        add(specs,"token_embd.weight",new long[]{hidden,vocab},-1,weight(vocab,hidden,.02f,1));
        add(specs,"output_norm.weight",new long[]{hidden},-1,constant(hidden,1f));
        add(specs,"blk.0.attn_norm.weight",new long[]{hidden},0,constant(hidden,1f));
        add(specs,"blk.0.attn_q.weight",new long[]{hidden,heads*headDim},0,weight(heads*headDim,hidden,.013f,2));
        add(specs,"blk.0.attn_k.weight",new long[]{hidden,kvheads*headDim},0,weight(kvheads*headDim,hidden,.017f,3));
        add(specs,"blk.0.attn_v.weight",new long[]{hidden,kvheads*headDim},0,weight(kvheads*headDim,hidden,.012f,4));
        add(specs,"blk.0.attn_output.weight",new long[]{heads*headDim,hidden},0,weight(hidden,heads*headDim,.018f,5));
        add(specs,"blk.0.attn_q_norm.weight",new long[]{headDim},0,constant(headDim,1f));
        add(specs,"blk.0.attn_k_norm.weight",new long[]{headDim},0,constant(headDim,1f));
        add(specs,"blk.0.ffn_norm.weight",new long[]{hidden},0,constant(hidden,1f));
        add(specs,"blk.0.ffn_gate.weight",new long[]{hidden,ffn},0,weight(ffn,hidden,.019f,7));
        add(specs,"blk.0.ffn_up.weight",new long[]{hidden,ffn},0,weight(ffn,hidden,.022f,8));
        add(specs,"blk.0.ffn_down.weight",new long[]{ffn,hidden},0,weight(hidden,ffn,.021f,9));
        Map<String,Object> meta=new LinkedHashMap<>();
        meta.put("qwen3.block_count",1); meta.put("qwen3.embedding_length",hidden);
        meta.put("qwen3.attention.head_count",heads);
        meta.put("qwen3.attention.head_count_kv",kvheads);
        if (explicitMetadata) {
            meta.put("qwen3.attention.key_length",headDim);
            meta.put("qwen3.attention.value_length",headDim);
        }
        meta.put("qwen3.rope.dimension_count",headDim);
        meta.put("qwen3.feed_forward_length",ffn);
        meta.put("qwen3.context_length",16);
        meta.put("qwen3.attention.layer_norm_rms_epsilon",1e-5f);
        var image=build(specs);
        KAIGGUFModelData data=new KAIGGUFModelData(Path.of("synthetic-qwen3.gguf"),KAILlamaLoadMode.RAM,
                3,0,32,"qwen3","synthetic-qwen3",1,hidden,16,image.storage.capacity(),meta,image.tensors,image.storage);
        String[] tokens=new String[vocab];for(int i=0;i<vocab;i++)tokens[i]="t"+i;
        KAILlamaVocab vocabulary=new KAILlamaVocab(KAILlamaVocabType.SPM,"qwen3",tokens,null,null,
                -1,-1,-1,-1,-1,-1,-1,-1,-1,false,false,Map.of());
        KAILlamaModel model=new KAILlamaModel(65432,Path.of("synthetic-qwen3.gguf"),"qwen3","synthetic-qwen3",
                meta,vocabulary,1,hidden,16,image.tensors.size(),image.storage.capacity(),KAILlamaBackend.CUDA_CPU,
                data.createTensorStore(),data);
        KAILlamaArchitectureConfig c=KAILlamaArchitectureConfig.fromModel(model);
        KAILlamaTransformerBlockWeights w=KAILlamaTransformerBlockWeights.fromModel(model,0);
        check(c.headDim()==headDim && w.headDim()==headDim,"consistent head width");
        check(c.ropeDims()==headDim && w.ropeDims()==headDim,"RoPE dimensions");
        check(w.hasQkNorm() && w.query().rows()==heads*headDim,"Q/K norm and projection");
        KAILlamaDecoderWeights decoder=KAILlamaDecoderWeights.fromModel(model);
        try (KAILlamaDecoderKVCache cache=KAILlamaDecoderKVCache.forWeights(decoder,4)) {
            check(cache.headDim()==headDim && cache.kvHeadCount()==kvheads,"KV allocation");
        }
        KAILlamaForwardWeights forward=KAILlamaForwardWeights.fromModel(model);
        check(forward.config().headDim()==headDim,"full forward topology");
    }
    private record TSpec(String name,long[] dims,int layer,float[] floats) { }
    private record Image(List<KAIGGUFTensor> tensors,ByteBuffer storage) { }
    private static void add(List<TSpec> a,String n,long[] dims,int layer,float[] f){a.add(new TSpec(n,dims,layer,f));}
    private static Image build(List<TSpec> specs) {
        int size=0;List<Integer> offsets=new ArrayList<>();
        for(var spec:specs){size=(size+31)&~31;offsets.add(size);size+=spec.floats.length*4;}
        ByteBuffer b=ByteBuffer.allocate((size+31)&~31).order(ByteOrder.LITTLE_ENDIAN);
        List<KAIGGUFTensor> tensors=new ArrayList<>();
        for(int i=0;i<specs.size();i++){var s=specs.get(i);int off=offsets.get(i);
            b.position(off);for(float v:s.floats)b.putFloat(v);
            tensors.add(new KAIGGUFTensor(s.name,KAITensorType.F32,s.dims,(long)s.floats.length*4,
                    off,s.layer,KAITensorLocation.RAM));}
        b.clear();return new Image(tensors,b);
    }
    private static float[] weight(int rows,int cols,float scale,int seed){float[] a=new float[rows*cols];
        for(int r=0;r<rows;r++)for(int c=0;c<cols;c++)
            a[r*cols+c]=scale*(float)Math.sin((r+1)*.17+(c+1)*.19+seed);
        return a;}
    private static float[] constant(int n,float value){float[] a=new float[n];Arrays.fill(a,value);return a;}
    private static void check(boolean x,String why){if(!x)throw new AssertionError(why);}
    private static void close(float actual,float expected,float tolerance){if(!Float.isFinite(actual)
            ||Math.abs(actual-expected)>tolerance)throw new AssertionError(actual+" != "+expected);}
}
