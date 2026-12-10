package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;

/** V6.20 synthetic certification for Q4_K/Q6_K, long GGUF windows and Qwen2 NeoX RoPE. */
public final class KAILlamaQwen2KQuantProbe {
    private final PhoenixGpuCompute compute;
    public KAILlamaQwen2KQuantProbe(PhoenixGpuCompute compute){ this.compute=compute; }

    public Result certify(){
        KAITensorExecutionRouter router=new KAITensorExecutionRouter(compute);

        ByteBuffer q4=ByteBuffer.allocate(KAIQ4_KCodec.BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        q4.putShort(0, Float.floatToFloat16(1f));
        q4.putShort(2, Float.floatToFloat16(0f));
        for(int i=0;i<4;i++){ q4.put(4+i,(byte)1); q4.put(8+i,(byte)0); q4.put(12+i,(byte)1); }
        for(int i=0;i<128;i++) q4.put(16+i,(byte)0x21);
        float[] ones=new float[256]; java.util.Arrays.fill(ones,1f);
        float q4Actual=router.executeQ4KMatVec(q4.asReadOnlyBuffer(),1,256,ones).output()[0];
        float q4Expected=384f;

        ByteBuffer q6=ByteBuffer.allocate(KAIQ6_KCodec.BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for(int i=0;i<128;i++) q6.put(i,(byte)0x11);
        for(int i=0;i<64;i++) q6.put(128+i,(byte)0xAA);
        for(int i=0;i<16;i++) q6.put(192+i,(byte)1);
        q6.putShort(208,Float.floatToFloat16(1f));
        float q6Actual=router.executeQ6KMatVec(q6.asReadOnlyBuffer(),1,256,ones).output()[0];
        float q6Expected=256f;

        // V6.32.0: packed-row reuse for prompt batches must be bit-identical
        // to independent MATVEC dot products.
        float[] ramp=new float[256];
        float[] alt=new float[256];
        for(int i=0;i<256;i++){ ramp[i]=(i-127)*0.0078125f; alt[i]=(i&1)==0?0.5f:-0.25f; }
        float[][] batchVectors={ones,ramp,alt};
        float[][] q4Batch=new float[batchVectors.length][1];
        float[][] q6Batch=new float[batchVectors.length][1];
        float[] scratch=new float[batchVectors.length];
        float[] blockScratch=new float[batchVectors.length];
        KAIQ4_KCodec.dotRowBatch(q4.asReadOnlyBuffer(),0,256,batchVectors,q4Batch,scratch,blockScratch);
        KAIQ6_KCodec.dotRowBatch(q6.asReadOnlyBuffer(),0,256,batchVectors,q6Batch,scratch,blockScratch);
        float quantBatchError=0f;
        for(int b=0;b<batchVectors.length;b++){
            quantBatchError=Math.max(quantBatchError,Math.abs(q4Batch[b][0]-KAIQ4_KCodec.dotRow(q4.asReadOnlyBuffer(),0,256,batchVectors[b])));
            quantBatchError=Math.max(quantBatchError,Math.abs(q6Batch[b][0]-KAIQ6_KCodec.dotRow(q6.asReadOnlyBuffer(),0,256,batchVectors[b])));
        }

        // V6.32.0: the real prefill kernel uses a column-major prompt layout.
        int batch=batchVectors.length;
        float[] byColumn=new float[256*batch];
        for(int col=0;col<256;col++) for(int b=0;b<batch;b++) byColumn[col*batch+b]=batchVectors[b][col];
        float[][] q4Transposed=new float[batch][1];
        float[][] q6Transposed=new float[batch][1];
        KAIQ4_KCodec.dotRowBatchTransposed(q4.asReadOnlyBuffer(),0,256,byColumn,batch,q4Transposed,scratch,blockScratch);
        KAIQ6_KCodec.dotRowBatchTransposed(q6.asReadOnlyBuffer(),0,256,byColumn,batch,q6Transposed,scratch,blockScratch);
        for(int b=0;b<batch;b++){
            quantBatchError=Math.max(quantBatchError,Math.abs(q4Transposed[b][0]-KAIQ4_KCodec.dotRow(q4.asReadOnlyBuffer(),0,256,batchVectors[b])));
            quantBatchError=Math.max(quantBatchError,Math.abs(q6Transposed[b][0]-KAIQ6_KCodec.dotRow(q6.asReadOnlyBuffer(),0,256,batchVectors[b])));
        }

        float[] neoxIn={1f,2f,3f,4f};
        float[] neox=router.executeF32RopeNeox(neoxIn,4,1,10000f).output();
        float[] expectedNeox=new float[4];
        double c0=Math.cos(1d),s0=Math.sin(1d),c1=Math.cos(.01d),s1=Math.sin(.01d);
        expectedNeox[0]=(float)(1*c0-3*s0); expectedNeox[2]=(float)(1*s0+3*c0);
        expectedNeox[1]=(float)(2*c1-4*s1); expectedNeox[3]=(float)(2*s1+4*c1);
        float neoxErr=maxError(neox,expectedNeox);

        final long hugeOffset=2_147_483_648L;
        KAIGGUFStorage virtual=new KAIGGUFStorage(){
            boolean open=true;
            public long size(){ if(!open)throw new IllegalStateException(); return hugeOffset+64; }
            public ByteBuffer slice(long off,long len){
                if(!open)throw new IllegalStateException();
                KAIByteBufferGGUFStorage.checkRange(off,len,size());
                ByteBuffer b=ByteBuffer.allocate(Math.toIntExact(len)).order(ByteOrder.LITTLE_ENDIAN);
                if(off==hugeOffset && len>=4) b.putFloat(0,123.25f);
                return b.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
            }
            public boolean isWindowed(){return true;}
            public String kind(){return "VIRTUAL_LONG_WINDOW";}
            public void close(){open=false;}
        };
        KAIGGUFTensor t=new KAIGGUFTensor("probe",KAITensorType.F32,new long[]{1},4,
                hugeOffset,-1,KAITensorLocation.MMAP);
        // tensorDataOffset=0 lets descriptor offset itself cross the 2 GiB boundary.
        KAIGGUFModelData md=new KAIGGUFModelData(null,KAILlamaLoadMode.MMAP,3,0,32,
                "qwen2","v6.20-long-address",0,0,0,hugeOffset+64,
                Map.of(),List.of(t),virtual);
        float longValue=md.tensorData(t).getFloat();
        boolean longAddress=Float.floatToIntBits(longValue)==Float.floatToIntBits(123.25f)
                && md.windowedStorage();
        md.close();

        boolean qwenTokenizer = certifyQwen2Pretokenizer();
        float qwenBiasError = certifyQwen2BiasPath(router);
        boolean qwenBias = qwenBiasError < 1.0e-6f;

        boolean q4ok=Math.abs(q4Actual-q4Expected)<1e-5f;
        boolean q6ok=Math.abs(q6Actual-q6Expected)<1e-5f;
        boolean neoxOk=neoxErr<1e-6f;
        boolean certified=q4ok&&q6ok&&neoxOk&&longAddress&&qwenTokenizer&&qwenBias&&quantBatchError==0f;
        return new Result(certified,q4Actual,q4Expected,q6Actual,q6Expected,neoxErr,longAddress,qwenTokenizer,qwenBiasError,quantBatchError,
                certified?"Qwen2/Q4_K_M readiness certified":"V6.20 readiness mismatch");
    }

    private static float certifyQwen2BiasPath(KAITensorExecutionRouter router) {
        int embd=4, heads=2, kvHeads=1, ropeDims=2;
        float[] zero16=new float[16];
        float[] zero8=new float[8];
        float[] identity16={
                1,0,0,0,
                0,1,0,0,
                0,0,1,0,
                0,0,0,1};
        float[] ones4={1,1,1,1};
        KAILlamaTransformerBlockWeights w=new KAILlamaTransformerBlockWeights(
                0,embd,heads,kvHeads,ropeDims,1e-6f,10000f,ones4,
                KAILlamaWeightMatrix.f32("q",4,4,zero16),
                KAILlamaWeightMatrix.f32("k",2,4,zero8),
                KAILlamaWeightMatrix.f32("v",2,4,zero8),
                new float[]{0.5f,-0.5f,0.25f,-0.25f},
                new float[]{0.75f,-0.75f},
                new float[]{1f,2f},
                true,
                KAILlamaWeightMatrix.f32("o",4,4,identity16),
                ones4,
                KAILlamaWeightMatrix.f32("gate",4,4,zero16),
                KAILlamaWeightMatrix.f32("up",4,4,zero16),
                KAILlamaWeightMatrix.f32("down",4,4,zero16));
        KAILlamaBlockKVCache cache=new KAILlamaBlockKVCache(1,kvHeads,2);
        float[] out=new KAILlamaTransformerBlock(router)
                .forward(new float[]{0,0,0,0},0,w,cache).output();
        return maxError(out,new float[]{1f,2f,1f,2f});
    }

    private static boolean certifyQwen2Pretokenizer() {
        Object[] tokens={"1","2","12","<unk>"};
        Object[] types={1,1,1,1};
        Object[] scores={0f,0f,0f,0f};
        Map<String,Object> meta=new java.util.LinkedHashMap<>();
        meta.put("tokenizer.ggml.model","gpt2");
        meta.put("tokenizer.ggml.pre","deepseek-r1-qwen");
        meta.put("tokenizer.ggml.tokens",tokens);
        meta.put("tokenizer.ggml.token_type",types);
        meta.put("tokenizer.ggml.scores",scores);
        meta.put("tokenizer.ggml.merges",new Object[]{"1 2"});
        meta.put("tokenizer.ggml.unknown_token_id",3);
        KAIGGUFModelData md=new KAIGGUFModelData(
                null,KAILlamaLoadMode.RAM,3,0,32,"qwen2","tok",0,0,0,1,
                meta,List.of(),ByteBuffer.allocate(1));
        try {
            KAIBasicTokenizerEngine engine=new KAIBasicTokenizerEngine();
            KAILlamaVocab vocab=engine.createVocab(md);
            int[] ids=engine.tokenize(vocab,"12",false,false);
            return java.util.Arrays.equals(ids,new int[]{0,1});
        } finally { md.close(); }
    }

    private static float maxError(float[]a,float[]b){float m=0;for(int i=0;i<a.length;i++)m=Math.max(m,Math.abs(a[i]-b[i]));return m;}

    public record Result(boolean certified,float q4Actual,float q4Expected,float q6Actual,float q6Expected,
                         float neoxMaxAbsError,boolean longAddressedGGUF,boolean qwen2Pretokenizer,
                         float qwen2BiasMaxAbsError,float quantBatchMaxAbsError,String detail){}
}
