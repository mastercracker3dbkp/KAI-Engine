package cl.mc3d.kai.llama;

/**
 * API base de KAI para ejecución de modelos compatibles
 * semánticamente con llama.cpp.
 *
 * No es un wrapper JNI de llama.cpp.
 *
 * Mapeo conceptual:
 *
 * llama.cpp C API
 *       ↓
 * KAILlama Java API
 *       ↓
 * implementación KAI
 *       ↓
 * CUDA directo (cuando está certificado)
 *       ↓
 * GPU
 *
 * con CPU como fallback portable.
 *
 * Los nombres se mantienen deliberadamente cercanos a llama.cpp
 * para facilitar portabilidad de algoritmos y ejemplos.
 */
public interface KAILlama {

    int DEFAULT_SEED = -1;
    int TOKEN_NULL   = -1;


    // =========================================================
    // BACKEND
    //
    // llama_backend_init()
    // llama_backend_free()
    // =========================================================

    void backendInit();

    void backendFree();


    // =========================================================
    // CAPABILITIES
    //
    // llama_supports_mmap()
    // llama_supports_mlock()
    // llama_supports_gpu_offload()
    // =========================================================

    boolean supportsMmap();

    boolean supportsMlock();

    boolean supportsGpuOffload();


    // =========================================================
    // DEFAULT PARAMETERS
    //
    // llama_model_default_params()
    // llama_context_default_params()
    // llama_sampler_chain_default_params()
    // =========================================================

    KAILlamaModelParams modelDefaultParams();

    KAILlamaContextParams contextDefaultParams();

    KAILlamaSamplerChainParams samplerChainDefaultParams();


    // =========================================================
    // MODEL
    //
    // llama_model_load_from_file()
    // llama_model_free()
    // =========================================================

    KAILlamaModel modelLoadFromFile(
            String path,
            KAILlamaModelParams params
    );

    void modelFree(
            KAILlamaModel model
    );


    // =========================================================
    // MODEL INFORMATION
    //
    // llama_model_get_vocab()
    // llama_model_n_ctx_train()
    // llama_model_n_embd()
    // llama_model_n_layer()
    // =========================================================

    KAILlamaVocab modelGetVocab(
            KAILlamaModel model
    );

    int modelContextTrain(
            KAILlamaModel model
    );

    int modelEmbeddingSize(
            KAILlamaModel model
    );

    int modelLayerCount(
            KAILlamaModel model
    );


    // =========================================================
    // CONTEXT
    //
    // llama_init_from_model()
    // llama_free()
    // =========================================================

    KAILlamaContext initFromModel(
            KAILlamaModel model,
            KAILlamaContextParams params
    );

    void free(
            KAILlamaContext context
    );


    // =========================================================
    // CONTEXT INFORMATION
    //
    // llama_n_ctx()
    // llama_n_batch()
    // llama_n_ubatch()
    // llama_n_seq_max()
    // =========================================================

    int contextSize(
            KAILlamaContext context
    );

    int batchSize(
            KAILlamaContext context
    );

    int microBatchSize(
            KAILlamaContext context
    );

    int maxSequences(
            KAILlamaContext context
    );


    // =========================================================
    // VOCABULARY
    //
    // llama_vocab_n_tokens()
    // llama_vocab_is_eog()
    // =========================================================

    int vocabSize(
            KAILlamaVocab vocab
    );

    boolean vocabIsEog(
            KAILlamaVocab vocab,
            int token
    );


    // =========================================================
    // TOKENIZATION
    //
    // llama_tokenize()
    // llama_detokenize()
    // llama_token_to_piece()
    // =========================================================

    int[] tokenize(
            KAILlamaVocab vocab,
            String text,
            boolean addSpecial,
            boolean parseSpecial
    );

    String detokenize(
            KAILlamaVocab vocab,
            int[] tokens,
            boolean removeSpecial,
            boolean unparseSpecial
    );

    String tokenToPiece(
            KAILlamaVocab vocab,
            int token
    );


    // =========================================================
    // BATCH
    //
    // llama_batch_init()
    // llama_batch_get_one()
    // llama_batch_free()
    // =========================================================

    KAILlamaBatch batchInit(
            int maxTokens,
            int embeddingSize,
            int maxSequences
    );

    KAILlamaBatch batchGetOne(
            int[] tokens
    );

    void batchFree(
            KAILlamaBatch batch
    );


    // =========================================================
    // INFERENCE
    //
    // llama_encode()
    // llama_decode()
    // llama_synchronize()
    // =========================================================

    int encode(
            KAILlamaContext context,
            KAILlamaBatch batch
    );

    int decode(
            KAILlamaContext context,
            KAILlamaBatch batch
    );

    void synchronize(
            KAILlamaContext context
    );


    // =========================================================
    // LOGITS
    //
    // llama_get_logits()
    // llama_get_logits_ith()
    // =========================================================

    float[] getLogits(
            KAILlamaContext context
    );

    float[] getLogits(
            KAILlamaContext context,
            int index
    );


    // =========================================================
    // SAMPLER CHAIN
    //
    // llama_sampler_chain_init()
    // llama_sampler_chain_add()
    // =========================================================

    KAILlamaSampler samplerChain(
            KAILlamaSamplerChainParams params
    );

    default KAILlamaSampler samplerChain() {

        return samplerChain(
                samplerChainDefaultParams()
        );
    }

    void samplerChainAdd(
            KAILlamaSampler chain,
            KAILlamaSampler sampler
    );


    // =========================================================
    // SAMPLERS
    //
    // llama_sampler_init_greedy()
    // llama_sampler_init_dist()
    // llama_sampler_init_top_k()
    // llama_sampler_init_top_p()
    // llama_sampler_init_temp()
    // =========================================================

    KAILlamaSampler samplerGreedy();

    KAILlamaSampler samplerDist(
            int seed
    );

    KAILlamaSampler samplerTopK(
            int k
    );

    KAILlamaSampler samplerTopP(
            float probability,
            int minKeep
    );

    KAILlamaSampler samplerTemperature(
            float temperature
    );

    /**
     * V6.32.0: repeat penalty con historial de los últimos N tokens.
     * Semántica equivalente al componente repeat_penalty de los samplers
     * de penalización de llama.cpp.
     */
    KAILlamaSampler samplerRepeatPenalty(
            int lastN,
            float repeatPenalty
    );


    // =========================================================
    // SAMPLING
    //
    // llama_sampler_sample()
    // llama_sampler_accept()
    // llama_sampler_reset()
    // llama_sampler_free()
    // =========================================================

    int samplerSample(
            KAILlamaSampler sampler,
            KAILlamaContext context,
            int index
    );

    void samplerAccept(
            KAILlamaSampler sampler,
            int token
    );

    void samplerReset(
            KAILlamaSampler sampler
    );

    void samplerFree(
            KAILlamaSampler sampler
    );
}