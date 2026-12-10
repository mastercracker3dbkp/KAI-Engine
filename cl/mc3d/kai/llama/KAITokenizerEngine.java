package cl.mc3d.kai.llama;

/**
 * Motor de tokenización de KAI.
 *
 * Separa:
 *
 * 1. Los datos del vocabulario almacenados en GGUF.
 * 2. El algoritmo utilizado para tokenizar/detokenizar.
 *
 *
 * Arquitectura:
 *
 * GGUF
 *  ↓
 * KAIGGUFModelData
 *  ↓
 * KAITokenizerEngine
 *  ↓
 * KAILlamaVocab
 *
 *
 * El engine puede soportar diferentes familias:
 *
 * - SentencePiece / SPM
 * - BPE
 * - WordPiece
 * - Unigram
 * - RWKV
 *
 *
 * NO:
 *
 * - ejecuta inferencia
 * - conoce GPU
 * - conoce OpenGL
 * - modifica el modelo
 */
public interface KAITokenizerEngine {

    // =========================================================
    // VOCAB CREATION
    // =========================================================

    /**
     * Construye el vocabulario KAI a partir
     * de la metadata tokenizer.ggml.* del GGUF.
     *
     * Ejemplos de metadata:
     *
     * tokenizer.ggml.model
     * tokenizer.ggml.tokens
     * tokenizer.ggml.scores
     * tokenizer.ggml.token_type
     * tokenizer.ggml.bos_token_id
     * tokenizer.ggml.eos_token_id
     * tokenizer.ggml.unknown_token_id
     */
    KAILlamaVocab createVocab(
            KAIGGUFModelData modelData);


    // =========================================================
    // TOKENIZE
    // =========================================================

    /**
     * Convierte texto UTF-8 a IDs de tokens.
     *
     * @param vocab
     *      vocabulario utilizado.
     *
     * @param text
     *      texto a tokenizar.
     *
     * @param addSpecial
     *      agrega tokens especiales definidos
     *      por el vocabulario cuando corresponda.
     *
     * @param parseSpecial
     *      permite interpretar secuencias especiales
     *      presentes explícitamente en el texto.
     *
     * @return IDs de tokens.
     */
    int[] tokenize(
            KAILlamaVocab vocab,
            String text,
            boolean addSpecial,
            boolean parseSpecial);


    // =========================================================
    // DETOKENIZE
    // =========================================================

    /**
     * Reconstruye texto desde IDs de tokens.
     *
     * @param vocab
     *      vocabulario.
     *
     * @param tokens
     *      IDs de tokens.
     *
     * @param removeSpecial
     *      elimina BOS/EOS/control tokens cuando corresponda.
     *
     * @param unparseSpecial
     *      convierte tokens especiales en su representación
     *      textual cuando corresponda.
     */
    String detokenize(
            KAILlamaVocab vocab,
            int[] tokens,
            boolean removeSpecial,
            boolean unparseSpecial);


    // =========================================================
    // TOKEN -> PIECE
    // =========================================================

    /**
     * Convierte un único token en su fragmento textual.
     *
     * Es el equivalente conceptual de:
     *
     * llama_token_to_piece(...)
     */
    String tokenToPiece(
            KAILlamaVocab vocab,
            int token);


    // =========================================================
    // SUPPORT
    // =========================================================

    /**
     * Indica si este engine soporta el tipo de vocabulario.
     */
    boolean supports(
            KAILlamaVocabType type);
}