package cl.mc3d.kai.llama;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Vocabulario/tokenizer asociado a un KAILlamaModel.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_vocab;
 *
 * de llama.cpp.
 *
 * Responsabilidades:
 *
 * - conservar los tokens del modelo
 * - mapear token ID -> pieza textual
 * - mapear pieza textual -> token ID
 * - conservar scores/tipos
 * - identificar tokens especiales
 *
 * NO realiza inferencia.
 * NO conoce AWT.
 * NO conoce OpenGL.
 * NO conoce GPU.
 *
 * Arquitectura:
 *
 * GGUF
 *   │
 *   └── tokenizer.ggml.*
 *            │
 *            ▼
 *     KAILlamaVocab
 *            │
 *       ┌────┴────┐
 *       │         │
 *   tokenize   detokenize
 */
public final class KAILlamaVocab {

    /**
     * Token inválido.
     *
     * Equivalente conceptual:
     * LLAMA_TOKEN_NULL
     */
    public static final int TOKEN_NULL = -1;

    /**
     * Tipo/modelo de tokenizer.
     */
    private final KAILlamaVocabType type;

    /**
     * Nombre declarado del tokenizer.
     *
     * Ejemplos:
     *
     * llama
     * gpt2
     * sentencepiece
     * qwen
     */
    private final String model;

    /**
     * Tabla:
     *
     * tokenId -> texto/pieza
     */
    private final String[] tokens;

    /**
     * Score de cada token.
     *
     * Utilizado principalmente por tokenizers
     * tipo SentencePiece.
     */
    private final float[] scores;

    /**
     * Tipo semántico de cada token.
     */
    private final KAILlamaTokenType[] tokenTypes;

    /**
     * Tabla inversa:
     *
     * pieza textual -> token ID
     */
    private final Map<String, Integer> tokenToId;

    /*
     * =========================================================
     * SPECIAL TOKENS
     * =========================================================
     */

    private final int tokenBos;
    private final int tokenEos;
    private final int tokenEot;
    private final int tokenEom;

    private final int tokenUnk;
    private final int tokenSep;
    private final int tokenPad;
    private final int tokenCls;
    private final int tokenMask;

    /**
     * Si el tokenizer debe agregar BOS automáticamente.
     */
    private final boolean addBos;

    /**
     * Si el tokenizer debe agregar EOS automáticamente.
     */
    private final boolean addEos;

    /**
     * Mapa adicional de tokens especiales definidos
     * por el modelo.
     */
    private final Map<String, Integer> specialTokens;


    KAILlamaVocab(
            KAILlamaVocabType type,
            String model,
            String[] tokens,
            float[] scores,
            KAILlamaTokenType[] tokenTypes,
            int tokenBos,
            int tokenEos,
            int tokenEot,
            int tokenEom,
            int tokenUnk,
            int tokenSep,
            int tokenPad,
            int tokenCls,
            int tokenMask,
            boolean addBos,
            boolean addEos,
            Map<String, Integer> specialTokens) {

        this.type =
                Objects.requireNonNull(
                        type,
                        "type");

        this.model =
                model != null
                        ? model
                        : "unknown";

        this.tokens =
                Objects.requireNonNull(
                        tokens,
                        "tokens");

        /*
         * Si no hay scores, creamos una tabla del
         * mismo tamaño.
         */
        this.scores =
                scores != null
                        ? scores
                        : new float[tokens.length];

        /*
         * Si GGUF no entrega tipos, asumimos NORMAL.
         */
        if (tokenTypes != null) {

            this.tokenTypes =
                    tokenTypes;

        } else {

            this.tokenTypes =
                    new KAILlamaTokenType[
                            tokens.length];

            java.util.Arrays.fill(
                    this.tokenTypes,
                    KAILlamaTokenType.NORMAL);
        }

        if (this.scores.length
                != tokens.length) {

            throw new IllegalArgumentException(
                    "scores length != token count");
        }

        if (this.tokenTypes.length
                != tokens.length) {

            throw new IllegalArgumentException(
                    "tokenTypes length != token count");
        }

        this.tokenBos = tokenBos;
        this.tokenEos = tokenEos;
        this.tokenEot = tokenEot;
        this.tokenEom = tokenEom;

        this.tokenUnk = tokenUnk;
        this.tokenSep = tokenSep;
        this.tokenPad = tokenPad;
        this.tokenCls = tokenCls;
        this.tokenMask = tokenMask;

        this.addBos = addBos;
        this.addEos = addEos;

        /*
         * Construimos lookup inverso.
         */
        Map<String, Integer> reverse =
                new HashMap<>(
                        tokens.length * 2);

        for (int i = 0;
             i < tokens.length;
             i++) {

            String token =
                    tokens[i];

            if (token != null) {

                /*
                 * putIfAbsent:
                 *
                 * en caso de tokens textualmente iguales,
                 * conservamos el primer ID.
                 */
                reverse.putIfAbsent(
                        token,
                        i);
            }
        }

        this.tokenToId =
                Collections.unmodifiableMap(
                        reverse);

        if (specialTokens != null) {

            this.specialTokens =
                    Collections.unmodifiableMap(
                            new HashMap<>(
                                    specialTokens));

        } else {

            this.specialTokens =
                    Collections.emptyMap();
        }
    }


    // =========================================================
    // VOCAB INFO
    // =========================================================

    public KAILlamaVocabType type() {
        return type;
    }

    public String model() {
        return model;
    }

    /**
     * Equivalente conceptual:
     *
     * llama_vocab_n_tokens()
     */
    public int size() {
        return tokens.length;
    }


    // =========================================================
    // TOKEN -> DATA
    // =========================================================

    /**
     * Retorna la pieza textual asociada al token.
     */
    public String token(
            int tokenId) {

        checkToken(tokenId);

        return tokens[tokenId];
    }

    /**
     * Score del token.
     */
    public float score(
            int tokenId) {

        checkToken(tokenId);

        return scores[tokenId];
    }

    /**
     * Tipo del token.
     */
    public KAILlamaTokenType tokenType(
            int tokenId) {

        checkToken(tokenId);

        return tokenTypes[tokenId];
    }


    // =========================================================
    // TEXT -> TOKEN
    // =========================================================

    /**
     * Busca un token cuyo contenido coincida exactamente.
     *
     * Si no existe:
     *
     * TOKEN_NULL
     */
    public int tokenId(
            String piece) {

        if (piece == null) {
            return TOKEN_NULL;
        }

        return tokenToId.getOrDefault(
                piece,
                TOKEN_NULL);
    }

    public boolean contains(
            String piece) {

        return piece != null
                && tokenToId.containsKey(piece);
    }


    // =========================================================
    // SPECIAL TOKENS
    // =========================================================

    public int bos() {
        return tokenBos;
    }

    public int eos() {
        return tokenEos;
    }

    public int eot() {
        return tokenEot;
    }

    public int eom() {
        return tokenEom;
    }

    public int unk() {
        return tokenUnk;
    }

    public int sep() {
        return tokenSep;
    }

    public int pad() {
        return tokenPad;
    }

    public int cls() {
        return tokenCls;
    }

    public int mask() {
        return tokenMask;
    }

    public boolean addBos() {
        return addBos;
    }

    public boolean addEos() {
        return addEos;
    }


    // =========================================================
    // EOG
    //
    // llama_vocab_is_eog()
    // =========================================================

    /**
     * Indica si un token representa fin de generación.
     *
     * Dependiendo de la arquitectura puede ser:
     *
     * EOS
     * EOT
     * EOM
     */
    public boolean isEog(
            int tokenId) {

        if (tokenId == TOKEN_NULL) {
            return false;
        }

        return tokenId == tokenEos
                || tokenId == tokenEot
                || tokenId == tokenEom;
    }


    // =========================================================
    // SPECIAL LOOKUP
    // =========================================================

    public int specialToken(
            String name) {

        if (name == null) {
            return TOKEN_NULL;
        }

        return specialTokens.getOrDefault(
                name,
                TOKEN_NULL);
    }

    public Map<String, Integer> specialTokens() {
        return specialTokens;
    }


    // =========================================================
    // INTERNAL DATA
    // =========================================================

    /**
     * Uso interno del tokenizer KAI.
     *
     * No hacemos público el array mutable.
     */
    String[] tokensInternal() {
        return tokens;
    }

    float[] scoresInternal() {
        return scores;
    }

    KAILlamaTokenType[] tokenTypesInternal() {
        return tokenTypes;
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    public boolean isValidToken(
            int tokenId) {

        return tokenId >= 0
                && tokenId < tokens.length;
    }

    private void checkToken(
            int tokenId) {

        if (!isValidToken(tokenId)) {

            throw new IndexOutOfBoundsException(
                    "Invalid token id: "
                    + tokenId);
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaVocab{" +
                "type=" + type +
                ", model='" + model + '\'' +
                ", tokens=" + tokens.length +
                ", bos=" + tokenBos +
                ", eos=" + tokenEos +
                ", eot=" + tokenEot +
                ", eom=" + tokenEom +
                ", addBos=" + addBos +
                ", addEos=" + addEos +
                '}';
    }
}