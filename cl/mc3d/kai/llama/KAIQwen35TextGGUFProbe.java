package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import cl.mc3d.kai.llama.runtime.KAITextGenerationRuntime;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Explicit REAL-GGUF diagnostic entry for the opt-in shared graph decoder.
 * A successful invocation proves only this text prompt on these real weights:
 * it does not enable/claim CUDA, M-RoPE, mmproj, video or production routing.
 * Execute on Java25 with the same PhoenixGpuCompute compatibility object as
 * other KAI GGUF probes; KAITensorExecutionRouter owns all actual CPU/CUDA
 * selection, not an OpenGL call from this probe.
 */
public final class KAIQwen35TextGGUFProbe {
    /** CPU-only diagnostic on Java25. Any unexpected graphics/GPU call fails
     * loudly rather than pretending this experiment has CUDA certification. */
    public static void main(String[] args) {
        if(args.length < 2 || args.length > 3)
            throw new IllegalArgumentException(
                    "usage: KAIQwen35TextGGUFProbe <model.gguf> <prompt> [tokens:1..32]");
        int tokens=args.length==3?Integer.parseInt(args[2]):1;
        PhoenixGpuCompute cpuOnly=(PhoenixGpuCompute)java.lang.reflect.Proxy.newProxyInstance(
                PhoenixGpuCompute.class.getClassLoader(),new Class<?>[]{PhoenixGpuCompute.class},
                (proxy, method, values)-> {
                    if(method.getName().equals("toString"))return "KAI_CPU_ONLY_PROBE";
                    throw new UnsupportedOperationException("QWEN35_PROBE_GRAPHICS_OR_GPU_FORBIDDEN "
                            + method.getName());
                });
        Result result=new KAIQwen35TextGGUFProbe().run(Path.of(args[0]),args[1],tokens,cpuOnly);
        System.out.println("[KAI-QWEN35-GGUF-TEXT-EXPERIMENT] architecture=" +result.architecture()
                + " evaluated=" +result.evaluatedTokens() + " next="
                +java.util.Arrays.toString(result.generatedTokens())
                + " text=" +result.text() + " elapsedMs=" +result.elapsedMillis()
                + " realModelCertification=NOT_ESTABLISHED");
    }
    public record Result(String architecture, int[] promptTokens,
            int[] generatedTokens, String text, int evaluatedTokens,
            long elapsedMillis, boolean stoppedByEog) {
        public Result {
            promptTokens=promptTokens.clone();generatedTokens=generatedTokens.clone();
        }
        @Override public int[] promptTokens(){return promptTokens.clone();}
        @Override public int[] generatedTokens(){return generatedTokens.clone();}
    }

    public Result run(Path path, String prompt, int newTokens, PhoenixGpuCompute compute) {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(prompt, "prompt");
        Objects.requireNonNull(compute, "compute");
        if(newTokens < 1 || newTokens > 32)
            throw new IllegalArgumentException("QWEN35_GGUF_PROBE_TOKENS_MUST_BE_1_TO_32");
        long started=System.nanoTime();
        KAIGGUFModelData data=new KAIBasicGGUFLoader().load(path,KAILlamaLoadMode.MMAP);
        KAILlamaModel model=null;
        try {
            if(!KAIQwen35HybridProfile.matches(data.architecture()))
                throw new IllegalArgumentException("QWEN35_GGUF_PROBE_ARCH_MISMATCH " + data.architecture());
            KAIBasicTokenizerEngine tokenizer=new KAIBasicTokenizerEngine();
            KAILlamaVocab vocab=tokenizer.createVocab(data);
            model=new KAILlamaModel(1L,path,data.architecture(),data.name(),
                    data.metadata(),vocab,data.layerCount(),data.embeddingSize(),
                    data.contextTrain(),data.tensorCount(),data.sizeBytes(),
                    KAILlamaBackend.CPU,data.createTensorStore(),data);
            int[] promptTokens=tokenizer.tokenize(vocab,prompt,true,true);
            if(promptTokens.length==0) throw new IllegalArgumentException("QWEN35_GGUF_PROBE_EMPTY_PROMPT");
            long requested=(long)promptTokens.length + newTokens;
            int context=Math.toIntExact(Math.min(requested,model.contextTrain()));
            if(context<requested) throw new IllegalArgumentException("QWEN35_GGUF_PROBE_CONTEXT_EXCEEDED");
            KAIQwen35TextGraphRuntime runtime=KAIQwen35TextGraphRuntime.bind(
                    model,new KAITensorExecutionRouter(compute),context);
            KAITextGenerationRuntime.Result result=runtime.generate(promptTokens,newTokens,
                    logits -> {
                        int best=0;
                        for(int i=1;i<logits.length;i++)if(logits[i]>logits[best])best=i;
                        return best;
                    },vocab::isEog);
            return new Result(data.architecture(),promptTokens,result.generatedTokens(),
                    tokenizer.detokenize(vocab,result.generatedTokens(),true,false),
                    result.evaluatedTokens(),(System.nanoTime()-started)/1_000_000L,
                    result.endedByStopToken());
        } finally {
            if(model!=null)model.close();else data.close();
        }
    }
}
