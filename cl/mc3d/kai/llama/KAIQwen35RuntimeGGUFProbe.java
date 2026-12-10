package cl.mc3d.kai.llama;

import java.nio.file.Path;
import java.util.Arrays;

/**
 * Java 25/GraalVM manual certification entry for the REAL llama-compatible
 * lifecycle: GGUF -> KAILlamaRuntime.initFromModel -> batch prefill -> logits
 * -> sampler -> incremental decode -> detokenize.
 *
 * This intentionally exercises the same runtime as KAISharedLlamaRuntime,
 * unlike the isolated Qwen3.5 graph-only probe. It does NOT certify the model
 * from successful initialization alone; compare actual generated token IDs
 * and next-token logits with llama.cpp using identical prompt/template.
 * No images, M-RoPE or Qwen3.5-specific CUDA is enabled here.
 */
public final class KAIQwen35RuntimeGGUFProbe {
    private KAIQwen35RuntimeGGUFProbe() { }

    public static void main(String[] args) {
        if (args.length < 2 || args.length > 3)
            throw new IllegalArgumentException("usage: KAIQwen35RuntimeGGUFProbe <model.gguf> <prompt> [tokens:1..8]");
        int maxTokens = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        if (maxTokens < 1 || maxTokens > 8)
            throw new IllegalArgumentException("QWEN35_RUNTIME_PROBE_MAX_1_TO_8");
        long started = System.nanoTime();
        KAILlamaRuntime runtime = new KAILlamaRuntime(new KAICpuFallbackCompute(),
                new KAIBasicGGUFLoader(), new KAIBasicTokenizerEngine(),
                new KAIBasicForwardInferenceEngine(), new KAIBasicSamplingEngine());
        KAILlamaModel model = null;
        KAILlamaContext context = null;
        KAILlamaSampler sampler = null;
        try {
            runtime.backendInit();
            var mp = runtime.modelDefaultParams();
            mp.backend = KAILlamaBackend.CPU;
            mp.gpuOffload = false;
            mp.gpuLayers = 0;
            model = runtime.modelLoadFromFile(Path.of(args[0]).toString(), mp);
            if (!KAIQwen35HybridProfile.matches(model.architecture()))
                throw new IllegalArgumentException("QWEN35_RUNTIME_PROBE_WRONG_ARCHITECTURE " + model.architecture());
            var vocab = runtime.modelGetVocab(model);
            int[] prompt = runtime.tokenize(vocab, args[1], true, true);
            if (prompt.length == 0) throw new IllegalArgumentException("QWEN35_RUNTIME_PROBE_EMPTY_PROMPT");
            System.out.println("[KAI-QWEN35-TEXT-CERT] stage=TOKENIZED prompt="
                    + java.util.Arrays.toString(prompt) + " length=" + prompt.length
                    + " architecture=" + model.architecture()
                    + " mode=TEXT_ONLY_CPU_REFERENCE");
            var cp = runtime.contextDefaultParams();
            cp.contextSize = Math.min(Math.max(prompt.length + maxTokens, 32), model.contextTrain());
            // Keep the real runtime batch limit: long prompts must exercise
            // the shared incremental prefill rather than enlarge n_batch.
            cp.batchSize = Math.min(cp.batchSize, Math.max(1, prompt.length));
            cp.microBatchSize = Math.min(cp.microBatchSize, cp.batchSize);
            cp.maxSequences = 1;
            context = runtime.initFromModel(model, cp);
            sampler = runtime.samplerGreedy();
            long prefillBegin = System.nanoTime();
            System.out.println("[KAI-QWEN35-TEXT-CERT] stage=PREFILL_BEGIN tokens=" + prompt.length
                    + " batchCapacity=" + cp.batchSize + " context=" + cp.contextSize);
            KAILlamaBatch batch = runtime.batchInit(prompt.length, 0, 1);
            try {
                for (int i = 0; i < prompt.length; i++)
                    batch.addToken(prompt[i], i, 0, i == prompt.length - 1);
                int rc = runtime.decode(context, batch);
                if (rc != 0) throw new IllegalStateException("QWEN35_RUNTIME_PREFILL_FAILED " + rc);
            } finally { runtime.batchFree(batch); }
            System.out.println("[KAI-QWEN35-TEXT-CERT] stage=PREFILL_COMPLETE elapsedMs="
                    + ((System.nanoTime()-prefillBegin)/1_000_000L)
                    + " contextPosition=" + context.position());
            float[] firstLogits = runtime.getLogits(context);
            if (firstLogits == null || firstLogits.length == 0)
                throw new IllegalStateException("QWEN35_TEXT_CERT_LOGITS_MISSING");
            int[] bestIds = new int[Math.min(5,firstLogits.length)];
            java.util.Arrays.fill(bestIds,-1);
            for (int i=0;i<firstLogits.length;i++) {
                if (!Float.isFinite(firstLogits[i]))
                    throw new IllegalStateException("QWEN35_TEXT_CERT_NONFINITE_LOGIT id="+i);
                for(int j=0;j<bestIds.length;j++) {
                    if(bestIds[j]<0 || firstLogits[i]>firstLogits[bestIds[j]]) {
                        for(int k=bestIds.length-1;k>j;k--)bestIds[k]=bestIds[k-1];
                        bestIds[j]=i; break;
                    }
                }
            }
            float[] bestValues=new float[bestIds.length];
            for(int i=0;i<bestIds.length;i++)bestValues[i]=firstLogits[bestIds[i]];
            System.out.println("[KAI-QWEN35-TEXT-CERT] stage=FIRST_LOGITS topIds="
                    + java.util.Arrays.toString(bestIds) + " topValues="
                    + java.util.Arrays.toString(bestValues)
                    + " floatCount=" + firstLogits.length
                    + " comparison=REQUIRES_SAME_PROMPT_IDS_AND_REFERENCE_LOGITS");
            int[] generated = new int[maxTokens];
            int n = 0;
            for (; n < maxTokens; n++) {
                int token = runtime.samplerSample(sampler, context, -1);
                generated[n] = token;
                System.out.println("[KAI-QWEN35-TEXT-CERT] stage=TOKEN index=" + n
                        + " id=" + token + " elapsedMs="
                        + ((System.nanoTime()-started)/1_000_000L));
                if (runtime.vocabIsEog(vocab, token)) { n++; break; }
                if (n + 1 < maxTokens) {
                    int pos = Math.toIntExact(context.position());
                    KAILlamaBatch single = runtime.batchInit(1, 0, 1);
                    try {
                        single.addToken(token, pos, 0, true);
                        int rc = runtime.decode(context, single);
                        if (rc != 0) throw new IllegalStateException("QWEN35_RUNTIME_DECODE_FAILED " + rc);
                    } finally { runtime.batchFree(single); }
                }
            }
            int[] tokens = Arrays.copyOf(generated,n);
            System.out.println("[KAI-QWEN35-RUNTIME-GGUF] build=" + cl.mc3d.kai.KAIVersion.VERSION
                    + " architecture=" + model.architecture() + " layers=" + model.layerCount()
                    + " contextUsed=" + context.position() + " outputTokens=" + Arrays.toString(tokens)
                    + " text=" + runtime.detokenize(vocab,tokens,true,false)
                    + " elapsedMs=" + ((System.nanoTime()-started)/1_000_000L)
                    + " backend=CPU_GRAPH_REFERENCE numericalCertification=PENDING");
        } finally {
            if (sampler != null) runtime.samplerFree(sampler);
            if (context != null) runtime.free(context);
            if (model != null) runtime.modelFree(model);
            runtime.backendFree();
        }
    }
}
