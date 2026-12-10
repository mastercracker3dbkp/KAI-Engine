package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.nio.file.Path;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * KAI llama-compatible runtime for the V6.32.0 inference architecture.
 *
 * <p>GPU inference is owned by the direct KAICuda* runtimes. If CUDA is not
 * available/certified, the same KAI graph falls back to the existing CPU
 * implementation. This class does not acquire AWT/Java2D/OpenGL contexts and
 * does not route tensor execution through a graphics API.</p>
 */
public final class KAILlamaRuntime implements KAILlama {

    private final PhoenixGpuCompute compute;
    private final KAIGGUFLoader ggufLoader;
    private final KAITokenizerEngine tokenizerEngine;
    private final KAILlamaInferenceEngine inferenceEngine;
    private final KAIArchitectureContextRegistry architectureContexts;
    private final KAILlamaSamplingEngine samplingEngine;

    private final AtomicLong modelIds = new AtomicLong();
    private final AtomicLong contextIds = new AtomicLong();
    private final AtomicLong samplerIds = new AtomicLong();

    private volatile boolean backendInitialized;

    public KAILlamaRuntime(
            PhoenixGpuCompute compute,
            KAIGGUFLoader ggufLoader,
            KAITokenizerEngine tokenizerEngine,
            KAILlamaInferenceEngine inferenceEngine,
            KAILlamaSamplingEngine samplingEngine) {
        this.compute = Objects.requireNonNull(compute, "compute");
        this.ggufLoader = Objects.requireNonNull(ggufLoader, "ggufLoader");
        this.tokenizerEngine = Objects.requireNonNull(tokenizerEngine, "tokenizerEngine");
        this.inferenceEngine = Objects.requireNonNull(inferenceEngine, "inferenceEngine");
        this.architectureContexts = KAIArchitectureContextRegistry.defaults();
        this.samplingEngine = Objects.requireNonNull(samplingEngine, "samplingEngine");
    }

    @Override
    public synchronized void backendInit() {
        if (backendInitialized) return;
        compute.initialize();
        backendInitialized = true;
        System.out.println("[KAI] inference backend initialized: direct CUDA when certified; CPU fallback otherwise");
    }

    @Override
    public synchronized void backendFree() {
        if (!backendInitialized) return;
        compute.shutdown();
        backendInitialized = false;
    }

    @Override public boolean supportsMmap() { return true; }
    @Override public boolean supportsMlock() { return false; }

    @Override
    public boolean supportsGpuOffload() {
        ensureBackend();
        return Boolean.parseBoolean(System.getProperty("kai.cuda.driver.certified", "false"));
    }

    @Override
    public KAILlamaModelParams modelDefaultParams() {
        KAILlamaModelParams params = new KAILlamaModelParams();
        params.gpuLayers = -1;
        params.mainGpu = 0;
        params.loadMode = KAILlamaLoadMode.MMAP;
        params.backend = KAILlamaBackend.CUDA_CPU;
        return params;
    }

    @Override
    public KAILlamaContextParams contextDefaultParams() {
        KAILlamaContextParams params = new KAILlamaContextParams();
        params.contextSize = 4096;
        params.batchSize = 512;
        params.microBatchSize = 128;
        params.maxSequences = 1;
        params.threads = Runtime.getRuntime().availableProcessors();
        params.batchThreads = params.threads;
        // CUDA execution is selected by dedicated KAICuda* runtimes, not by
        // PhoenixGpuCompute capability flags. Keep generic offload flags false.
        params.offloadKQV = false;
        params.operationOffload = false;
        return params;
    }

    @Override
    public KAILlamaSamplerChainParams samplerChainDefaultParams() {

        return new KAILlamaSamplerChainParams();
    }


    // =========================================================
    // MODEL
    // =========================================================

    @Override
    public KAILlamaModel modelLoadFromFile(String path, KAILlamaModelParams params) {
        ensureBackend();
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(params, "params");

        Path ggufPath = Path.of(path);
        KAIGGUFModelData gguf = ggufLoader.load(ggufPath, params.loadMode);
        KAILlamaVocab vocab = tokenizerEngine.createVocab(gguf);
        KAITensorStore tensorStore = gguf.createTensorStore();

        // Keep GGUF weights in their existing mmap/RAM store. Direct CUDA
        // runtimes own their own residency/preload caches and fetch immutable
        // matrix identities from KAI; no graphics API tensor offload occurs.
        return new KAILlamaModel(
                modelIds.incrementAndGet(),
                ggufPath,
                gguf.architecture(),
                gguf.name(),
                gguf.metadata(),
                vocab,
                gguf.layerCount(),
                gguf.embeddingSize(),
                gguf.contextTrain(),
                gguf.tensorCount(),
                gguf.sizeBytes(),
                params.backend,
                tensorStore,
                gguf);
    }

    @Override
    public void modelFree(KAILlamaModel model) {
        if (model == null || model.isClosed()) return;
        model.close();
    }

    // =========================================================
    // MODEL INFO
    // =========================================================

    @Override
    public KAILlamaVocab modelGetVocab(
            KAILlamaModel model) {

        return model.vocab();
    }

    @Override
    public int modelContextTrain(
            KAILlamaModel model) {

        return model.contextTrain();
    }

    @Override
    public int modelEmbeddingSize(
            KAILlamaModel model) {

        return model.embeddingSize();
    }

    @Override
    public int modelLayerCount(
            KAILlamaModel model) {

        return model.layerCount();
    }


    // =========================================================
    // CONTEXT
    // =========================================================

    @Override
    public KAILlamaContext initFromModel(KAILlamaModel model, KAILlamaContextParams params) {
        ensureBackend();
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(params, "params");
        if (model.isClosed()) throw new IllegalStateException("Model is already closed");

        // The registered model adapter owns specialized states (KV per full
        // attention layer + recurrent DeltaNet), not a second decoder.
        // Unregistered architectures retain the previous engine unchanged.
        KAIKVCache kv = null;
        KAIContextState state = null;
        try {
            var resources = architectureContexts.createIfRegistered(model, params, compute);
            if (resources != null) {
                kv = resources.cache();
                state = resources.state();
            } else {
                kv = inferenceEngine.createKVCache(model, params, compute);
                state = inferenceEngine.createContextState(model, params, compute);
            }
            if (kv == null || state == null)
                throw new IllegalStateException("KAI context initialization completed without KV/state");
            return new KAILlamaContext(contextIds.incrementAndGet(), model, params, kv, state);
        } catch (RuntimeException | Error failure) {
            if (state != null) try { state.close(); } catch (Throwable cleanup) { failure.addSuppressed(cleanup); }
            if (kv != null) try { kv.close(); } catch (Throwable cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    @Override
    public void free(KAILlamaContext context) {
        if (context != null && !context.isClosed()) context.close();
    }

    // =========================================================
    // CONTEXT INFO
    // =========================================================

    @Override
    public int contextSize(
            KAILlamaContext context) {

        return context.contextSize();
    }

    @Override
    public int batchSize(
            KAILlamaContext context) {

        return context.batchSize();
    }

    @Override
    public int microBatchSize(
            KAILlamaContext context) {

        return context.microBatchSize();
    }

    @Override
    public int maxSequences(
            KAILlamaContext context) {

        return context.maxSequences();
    }


    // =========================================================
    // VOCAB
    // =========================================================

    @Override
    public int vocabSize(
            KAILlamaVocab vocab) {

        return vocab.size();
    }

    @Override
    public boolean vocabIsEog(
            KAILlamaVocab vocab,
            int token) {

        return vocab.isEog(token);
    }


    // =========================================================
    // TOKENIZE
    // =========================================================

    @Override
    public int[] tokenize(
            KAILlamaVocab vocab,
            String text,
            boolean addSpecial,
            boolean parseSpecial) {

        return tokenizerEngine.tokenize(
                vocab,
                text,
                addSpecial,
                parseSpecial);
    }

    @Override
    public String detokenize(
            KAILlamaVocab vocab,
            int[] tokens,
            boolean removeSpecial,
            boolean unparseSpecial) {

        return tokenizerEngine.detokenize(
                vocab,
                tokens,
                removeSpecial,
                unparseSpecial);
    }

    @Override
    public String tokenToPiece(
            KAILlamaVocab vocab,
            int token) {

        return tokenizerEngine.tokenToPiece(
                vocab,
                token);
    }


    // =========================================================
    // BATCH
    // =========================================================

    @Override
    public KAILlamaBatch batchInit(
            int maxTokens,
            int embeddingSize,
            int maxSequences) {

        return new KAILlamaBatch(
                maxTokens,
                embeddingSize,
                maxSequences);
    }

    @Override
    public KAILlamaBatch batchGetOne(
            int[] tokens) {

        Objects.requireNonNull(
                tokens,
                "tokens");

        KAILlamaBatch batch =
                new KAILlamaBatch(
                        tokens.length,
                        0,
                        1);

        for (int i = 0;
             i < tokens.length;
             i++) {

            batch.addToken(
                    tokens[i],
                    i,
                    0,
                    i == tokens.length - 1);
        }

        return batch;
    }

    @Override
    public void batchFree(
            KAILlamaBatch batch) {

        if (batch != null) {
            batch.clear();
        }
    }


    // =========================================================
    // ENCODE / DECODE / SYNCHRONIZE
    // =========================================================

    @Override
    public int encode(KAILlamaContext context, KAILlamaBatch batch) {
        ensureBackend();
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(batch, "batch");
        int result = inferenceFor(context).encode(context, batch, compute);
        if (result == 0) context.advancePosition(batch.tokenCount());
        return result;
    }

    @Override
    public int decode(KAILlamaContext context, KAILlamaBatch batch) {
        ensureBackend();
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(batch, "batch");
        // Adapter-gated streaming prefill: a 2,251-entry multimodal input
        // may exceed n_batch=512 while still fitting n_ctx=4096. Preserve one
        // shared context and decoder; the conventional Qwen3-VL path remains
        // byte-for-byte behaviorally identical (no automatic splitting).
        if (batch.tokenCount() > context.batchSize()
                && context.state() instanceof KAIPrefillBatchScheduler.Continuation continuation) {
            return KAIPrefillBatchScheduler.decode(this, context, batch, continuation);
        }
        int result = inferenceFor(context).decode(context, batch, compute);
        if (result == 0) context.advancePosition(batch.tokenCount());
        return result;
    }

    @Override
    public void synchronize(KAILlamaContext context) {
        ensureBackend();
        inferenceFor(context).synchronize(context, compute);
    }

    // =========================================================
    // LOGITS
    // =========================================================

    @Override
    public float[] getLogits(
            KAILlamaContext context) {

        return inferenceFor(context).getLogits(
                context);
    }

    @Override
    public float[] getLogits(
            KAILlamaContext context,
            int index) {

        return inferenceFor(context).getLogits(
                context,
                index);
    }


    // =========================================================
    // SAMPLER CHAIN
    // =========================================================

    @Override
    public KAILlamaSampler samplerChain(
            KAILlamaSamplerChainParams params) {

        Objects.requireNonNull(
                params,
                "params");

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.CHAIN,
                "chain",
                null);
    }

    @Override
    public void samplerChainAdd(
            KAILlamaSampler chain,
            KAILlamaSampler sampler) {

        chain.add(
                sampler);
    }


    // =========================================================
    // SAMPLERS
    // =========================================================

    @Override
    public KAILlamaSampler samplerGreedy() {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.GREEDY,
                "greedy",
                null);
    }

    @Override
    public KAILlamaSampler samplerDist(
            int seed) {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.DIST,
                "dist",
                new KAIDistSamplerState(
                        seed));
    }

    @Override
    public KAILlamaSampler samplerTopK(
            int k) {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.TOP_K,
                "top-k",
                new KAITopKSamplerState(
                        k));
    }

    @Override
    public KAILlamaSampler samplerTopP(
            float probability,
            int minKeep) {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.TOP_P,
                "top-p",
                new KAITopPSamplerState(
                        probability,
                        minKeep));
    }

    @Override
    public KAILlamaSampler samplerTemperature(
            float temperature) {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.TEMPERATURE,
                "temperature",
                new KAITemperatureSamplerState(
                        temperature));
    }

    @Override
    public KAILlamaSampler samplerRepeatPenalty(
            int lastN,
            float repeatPenalty) {

        return new KAILlamaSampler(
                samplerIds.incrementAndGet(),
                KAILlamaSamplerType.PENALTIES,
                "repeat-penalty",
                new KAIPenaltiesSamplerState(
                        lastN,
                        repeatPenalty));
    }


    // =========================================================
    // SAMPLING
    // =========================================================

    @Override
    public int samplerSample(
            KAILlamaSampler sampler,
            KAILlamaContext context,
            int index) {

        int token;
        if (isGpuGreedyCompatible(sampler)
                && inferenceFor(context).hasGpuGreedyToken(context)) {
            token = inferenceFor(context).getGpuGreedyToken(context);
            System.out.println("[KAI-CUDA-LOGITS] sampler=GREEDY authority=GPU_ARGMAX fullLogitsD2H=false token=" + token);
        } else {
            float[] logits = getLogits(context, index);
            token = samplingEngine.sample(sampler, logits);
        }

        /*
         * Igual que el helper moderno de llama.cpp:
         *
         * sample + accept
         */
        sampler.accept(
                token);

        return token;
    }

    private static boolean isGpuGreedyCompatible(KAILlamaSampler sampler) {
        if (sampler == null) return false;
        if (sampler.type() == KAILlamaSamplerType.GREEDY) return true;
        if (sampler.type() != KAILlamaSamplerType.CHAIN) return false;
        java.util.List<KAILlamaSampler> children = sampler.children();
        return children.size() == 1 && isGpuGreedyCompatible(children.get(0));
    }

    @Override
    public void samplerAccept(
            KAILlamaSampler sampler,
            int token) {

        sampler.accept(
                token);
    }

    @Override
    public void samplerReset(
            KAILlamaSampler sampler) {

        sampler.reset();
    }

    @Override
    public void samplerFree(
            KAILlamaSampler sampler) {

        if (sampler != null) {
            sampler.close();
        }
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    /** Dispatch by state ownership; existing model paths retain their engine. */
    private KAILlamaInferenceEngine inferenceFor(KAILlamaContext context) {
        Objects.requireNonNull(context, "context");
        KAIContextState state = context.state();
        return state instanceof KAIArchitectureBoundState routed
                ? routed.inferenceEngine() : inferenceEngine;
    }

    private void ensureBackend() {
        if (!backendInitialized) {
            throw new IllegalStateException(
                    "KAI backend has not been initialized. Call backendInit() first.");
        }
    }
}
