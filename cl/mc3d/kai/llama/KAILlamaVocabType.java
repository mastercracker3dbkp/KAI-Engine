package cl.mc3d.kai.llama;

/**
 * Tipo de vocabulario/tokenizer utilizado por KAI.
 *
 * Equivalente conceptual a los modelos de vocabulario
 * soportados por llama.cpp / GGUF.
 *
 * Esta enum NO tokeniza por sí misma.
 *
 * Sólo identifica qué estrategia debe utilizar:
 *
 *     KAITokenizerEngine
 *
 *
 * Arquitectura:
 *
 * GGUF
 *   │
 *   └── tokenizer.ggml.model
 *             │
 *             ▼
 *     KAILlamaVocabType
 *             │
 *             ▼
 *    KAITokenizerEngine
 */
public enum KAILlamaVocabType {

    /**
     * SentencePiece Model.
     *
     * Usado históricamente por varias familias Llama.
     *
     * Ejemplos conceptuales:
     *
     * - LLaMA
     * - algunos Mistral
     *
     * Requiere lógica tipo SentencePiece.
     */
    SPM,

    /**
     * Byte Pair Encoding.
     *
     * Estilo GPT-2 / tiktoken-like según modelo.
     *
     * Utilizado por muchas familias modernas.
     */
    BPE,

    /**
     * WordPiece Model.
     *
     * Tokenización basada en subpalabras estilo WordPiece.
     */
    WPM,

    /**
     * Unigram Model.
     *
     * Tokenización basada en modelo unigram.
     */
    UGM,

    /**
     * Vocabulario/tokenización estilo RWKV.
     *
     * Normalmente basado fuertemente en bytes.
     */
    RWKV,

    /**
     * Tipo no reconocido todavía por KAI.
     *
     * El loader puede permitir leer metadata,
     * pero tokenize() debería fallar explícitamente
     * si no existe un tokenizer implementado.
     */
    UNKNOWN;


    // =========================================================
    // HELPERS
    // =========================================================

    /**
     * Indica si el tipo es conocido por KAI.
     */
    public boolean isKnown() {

        return this != UNKNOWN;
    }


    /**
     * Indica si el tokenizer es principalmente
     * de tipo BPE.
     */
    public boolean isBpe() {

        return this == BPE;
    }


    /**
     * Indica si utiliza SentencePiece.
     */
    public boolean isSentencePiece() {

        return this == SPM;
    }


    /**
     * Convierte el valor textual procedente
     * de metadata GGUF a KAILlamaVocabType.
     *
     * Ejemplos habituales:
     *
     * "llama"
     * "gpt2"
     * "spm"
     * "sentencepiece"
     * "bert"
     * "rwkv"
     */
    public static KAILlamaVocabType fromGGUF(
            String model) {

        if (model == null
                || model.isBlank()) {

            return UNKNOWN;
        }

        String value =
                model.trim()
                        .toLowerCase(
                                java.util.Locale.ROOT);

        return switch (value) {

            /*
             * SentencePiece
             */
            case "llama",
                 "spm",
                 "sentencepiece" ->
                    SPM;

            /*
             * BPE / GPT-like
             */
            case "gpt2",
                 "bpe",
                 "tiktoken" ->
                    BPE;

            /*
             * WordPiece
             */
            case "bert",
                 "wordpiece",
                 "wpm" ->
                    WPM;

            /*
             * Unigram
             */
            case "unigram",
                 "ugm" ->
                    UGM;

            /*
             * RWKV
             */
            case "rwkv" ->
                    RWKV;

            default ->
                    UNKNOWN;
        };
    }
}