package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.nio.*;
import java.nio.file.Path;
import java.lang.reflect.Proxy;
import java.util.*;

/** V6.54.13 GGUF-backed synthetic Qwen3-MoE 3x2 full Transformer FFN integration. */
public final class KAIMoEQwen3IntegratedSelfTest {
    private KAIMoEQwen3IntegratedSelfTest() { }
    public static void main(String[] ignored) {
        System.setProperty("kai.llm.cuda.enabled", "false");
        System.setProperty("kai.moe.cuda.experts.enabled", "false");
        int hidden=32,ffn=64,heads=4,kvheads=2,headDim=16,experts=3,k=2,vocab=16;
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
        add(specs,"blk.0.ffn_gate_inp.weight",new long[]{hidden,experts},0,weight(experts,hidden,.019f,7));
        add(specs,"blk.0.ffn_gate_exps.weight",new long[]{hidden,ffn,experts},0,weight(experts*ffn,hidden,.022f,8));
        add(specs,"blk.0.ffn_up_exps.weight",new long[]{hidden,ffn,experts},0,weight(experts*ffn,hidden,.021f,9));
        add(specs,"blk.0.ffn_down_exps.weight",new long[]{ffn,hidden,experts},0,weight(experts*hidden,ffn,.019f,10));
        Map<String,Object> meta=new LinkedHashMap<>();
        meta.put("qwen3moe.expert_count",experts);meta.put("qwen3moe.expert_used_count",k);
        meta.put("qwen3moe.expert_feed_forward_length",ffn);meta.put("qwen3moe.block_count",1);
        meta.put("qwen3moe.embedding_length",hidden);meta.put("qwen3moe.attention.head_count",heads);
        meta.put("qwen3moe.attention.head_count_kv",kvheads);
        meta.put("qwen3moe.attention.key_length",headDim);
        meta.put("qwen3moe.attention.value_length",headDim);
        meta.put("qwen3moe.expert_weights_scale",1.5f);meta.put("qwen3moe.rope.dimension_count",headDim);
        meta.put("qwen3moe.feed_forward_length",ffn*4);meta.put("qwen3moe.context_length",16);
        meta.put("qwen3moe.attention.layer_norm_rms_epsilon",1e-5f);
        var image=build(specs);
        KAIGGUFModelData data=new KAIGGUFModelData(Path.of("synthetic-moe.gguf"),KAILlamaLoadMode.RAM,
                3,0,32,"qwen3moe","synthetic-qwen3-moe",1,hidden,16,image.storage.capacity(),meta,image.tensors,image.storage);
        String[] tokens=new String[vocab];for(int i=0;i<vocab;i++) tokens[i]="t"+i;
        KAILlamaVocab v=new KAILlamaVocab(KAILlamaVocabType.SPM,"qwen3moe",tokens,null,null,
                -1,-1,-1,-1,-1,-1,-1,-1,-1,false,false,Map.of());
        KAILlamaModel model=new KAILlamaModel(6513,Path.of("synthetic-moe.gguf"),"qwen3moe","synthetic-qwen3-moe",
                meta,v,1,hidden,16,image.tensors.size(),image.storage.capacity(),KAILlamaBackend.CUDA_CPU,
                data.createTensorStore(),data);
        KAILlamaTransformerBlockWeights w=KAILlamaTransformerBlockWeights.fromModel(model,0);
        check(w.isMoE() && w.ffnSize()==ffn,"load MoE block FFN");
        check(w.headDim()==headDim && w.ropeNeox() && w.hasQkNorm(),
                "Qwen3-MoE nonstandard attention geometry and QK normalization");
        check(KAILlamaArchitectureConfig.fromModel(model).hasMoE(),"MoE model topology");
        check(KAILlamaArchitectureConfig.fromModel(model).feedForwardSize()==ffn,
                "MoE FFN workspace must use expert width, not dense metadata");
        PhoenixGpuCompute gpu=(PhoenixGpuCompute)Proxy.newProxyInstance(PhoenixGpuCompute.class.getClassLoader(),
                new Class[]{PhoenixGpuCompute.class},(p,m,a)-> {throw new UnsupportedOperationException();});
        KAITensorExecutionRouter router=new KAITensorExecutionRouter(gpu);
        KAILlamaTransformerBlock block=new KAILlamaTransformerBlock(router);
        float[] a=weight(1,hidden,.15f,17), b=weight(1,hidden,.15f,18);
        KAILlamaBlockKVCache single=new KAILlamaBlockKVCache(4,kvheads,headDim);
        float[] first=block.forward(a,0,w,single).output();
        float[] second=block.forward(b,1,w,single).output();
        KAILlamaBlockKVCache batched=new KAILlamaBlockKVCache(4,kvheads,headDim);
        var batch=block.forwardBatch(new float[][]{a,b},0,w,batched);
        for(int i=0;i<hidden;i++) {
            close(first[i],batch.outputs()[0][i],1e-4f);
            close(second[i],batch.outputs()[1][i],1e-4f);
        }
        KAIDecodeWorkspace workspace=new KAIDecodeWorkspace();
        workspace.ensure(hidden,heads*headDim,kvheads*headDim,ffn,vocab,4);
        KAILlamaBlockKVCache reusable=new KAILlamaBlockKVCache(4,kvheads,headDim);
        float[] out0=new float[hidden],out1=new float[hidden];
        block.forwardReusable(a,out0,0,w,reusable,workspace);
        block.forwardReusable(b,out1,1,w,reusable,workspace);
        for(int i=0;i<hidden;i++) {close(first[i],out0[i],1e-4f);close(second[i],out1[i],1e-4f);}
        check(single.usedPositions()==2 && batched.usedPositions()==2 && reusable.usedPositions()==2,"KV advancement");
        // V6.54.19: exercise the production forward entrypoints, including the
        // Qwen3-MoE wider Q/K head decode workspace, not just standalone blocks.
        KAILlamaForwardWeights forwardWeights=KAILlamaForwardWeights.fromModel(model);
        check(forwardWeights.config().hasMoE(),"forward GGUF MoE topology");
        try {KAICudaQuantizationPlan.from(forwardWeights);
            throw new AssertionError("dense model CUDA plan must reject MoE");
        } catch (UnsupportedOperationException expected) { }
        check(!KAICudaQ4KRuntime.promoteMixedIfSupported(forwardWeights,"moe-selftest"),
                "dense CUDA promotion must skip MoE");
        check(!KAICudaQ4KRuntime.preload(forwardWeights),"dense CUDA preload must skip MoE");
        check(!KAICudaQ4KRuntime.preDecodeWarmup(forwardWeights),"dense CUDA warmup must skip MoE");
        KAILlamaForwardEngine engine=new KAILlamaForwardEngine(router);
        try(KAILlamaDecoderKVCache tokenCache=KAILlamaDecoderKVCache.forWeights(forwardWeights.decoder(),4);
                KAILlamaDecoderKVCache reusableCache=KAILlamaDecoderKVCache.forWeights(forwardWeights.decoder(),4)) {
            float[] logit0=engine.forwardToken(1,0,forwardWeights,tokenCache).logits();
            float[] logit1=engine.forwardToken(2,1,forwardWeights,tokenCache).logits();
            float[] fast0=engine.forwardTokenReusable(1,0,forwardWeights,reusableCache).logitsInternal().clone();
            float[] fast1=engine.forwardTokenReusable(2,1,forwardWeights,reusableCache).logitsInternal().clone();
            for(int i=0;i<vocab;i++) {close(logit0[i],fast0[i],2e-4f);close(logit1[i],fast1[i],2e-4f);}
            check(tokenCache.usedPositions()==2 && reusableCache.usedPositions()==2,"full forward KV advancement");
        }
        System.out.println("PASS MoE V6.54.19: Qwen3-MoE synthetic GGUF, full forward/reusable, headDim, prefill/decode and KV cache");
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
