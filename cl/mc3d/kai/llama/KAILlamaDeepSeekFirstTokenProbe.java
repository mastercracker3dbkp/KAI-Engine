package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.nio.file.Path;
import java.util.Objects;

/**
 * V6.20 optional end-to-end real-model probe.
 *
 * Loads a real Qwen2 GGUF, tokenizes a prompt, executes every prompt token
 * through the V6.18/V6.20 forward path and returns one greedy next token.
 * It deliberately stays behind KAITensorExecutionRouter: no direct OpenGL.
 */
public final class KAILlamaDeepSeekFirstTokenProbe {

    public Result run(Path path, String prompt, PhoenixGpuCompute compute) {
        Objects.requireNonNull(path,"path");
        Objects.requireNonNull(prompt,"prompt");
        Objects.requireNonNull(compute,"compute");

        long start=System.nanoTime();
        KAIGGUFModelData data=new KAIBasicGGUFLoader().load(path,KAILlamaLoadMode.MMAP);
        KAILlamaModel model=null;
        try {
            KAIBasicTokenizerEngine tokenizer=new KAIBasicTokenizerEngine();
            KAILlamaVocab vocab=tokenizer.createVocab(data);
            KAITensorStore store=data.createTensorStore();
            model=new KAILlamaModel(
                    1L,path,data.architecture(),data.name(),data.metadata(),vocab,
                    data.layerCount(),data.embeddingSize(),data.contextTrain(),
                    data.tensorCount(),data.sizeBytes(),KAILlamaBackend.CPU,store,data);

            KAILlamaForwardWeights weights=KAILlamaForwardWeights.fromModel(model);
            int[] tokens=tokenizer.tokenize(vocab,prompt,true,true);
            if(tokens.length==0) throw new IllegalArgumentException("Prompt tokenized to zero tokens");
            if(tokens.length>=weights.config().contextTrain()) {
                throw new IllegalArgumentException("Prompt exceeds model context");
            }

            KAITensorExecutionRouter router=new KAITensorExecutionRouter(compute);
            KAILlamaForwardEngine forward=new KAILlamaForwardEngine(router);
            KAILlamaDecoderKVCache cache=KAILlamaDecoderKVCache.forWeights(
                    weights.decoder(),tokens.length+1);
            KAILlamaForwardEngine.Result last=null;
            long forwardNanos=0L;
            for(int pos=0;pos<tokens.length;pos++){
                long f=System.nanoTime();
                last=forward.forwardToken(tokens[pos],pos,weights,cache);
                forwardNanos+=System.nanoTime()-f;
            }
            float[] logits=last.logits();
            int next=argmax(logits);
            String piece=tokenizer.detokenize(vocab,new int[]{next},false,true);
            return new Result(true,prompt,tokens,next,piece,cache.usedPositions(),
                    last.selectedMode(),forwardNanos,System.nanoTime()-start,
                    "Real DeepSeek/Qwen2 greedy next-token forward completed");
        } finally {
            if(model!=null) model.close(); else data.close();
        }
    }

    private static int argmax(float[] logits){
        int best=0;
        for(int i=1;i<logits.length;i++) if(logits[i]>logits[best]) best=i;
        return best;
    }

    public record Result(boolean certified,String prompt,int[] promptTokens,int nextToken,
                         String nextPiece,int kvPositions,KAITensorExecutionMode selectedMode,
                         long forwardNanos,long totalNanos,String detail){
        public Result { promptTokens=promptTokens.clone(); }
        @Override public int[] promptTokens(){return promptTokens.clone();}
    }
}
