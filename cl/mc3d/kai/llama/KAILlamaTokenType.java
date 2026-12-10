package cl.mc3d.kai.llama;

/**
 * Tipo semántico de un token dentro del vocabulario KAI.
 *
 * Equivalente conceptual a:
 *
 *     enum llama_token_type
 *
 * de llama.cpp.
 *
 * IMPORTANTE:
 *
 * Los IDs se mantienen compatibles con los valores
 * utilizados por GGUF / llama.cpp.
 *
 * tokenizer.ggml.token_type[]
 *              │
 *              ▼
 *      KAILlamaTokenType
 */
public enum KAILlamaTokenType {

    /**
     * Tipo no definido.
     *
     * LLAMA_TOKEN_TYPE_UNDEFINED = 0
     */
    UNDEFINED(0),

    /**
     * Token normal del vocabulario.
     *
     * LLAMA_TOKEN_TYPE_NORMAL = 1
     */
    NORMAL(1),

    /**
     * Token desconocido.
     *
     * Ejemplo:
     *
     * <unk>
     *
     * LLAMA_TOKEN_TYPE_UNKNOWN = 2
     */
    UNKNOWN(2),

    /**
     * Token de control/especial.
     *
     * Ejemplos:
     *
     * BOS
     * EOS
     * EOT
     *
     * LLAMA_TOKEN_TYPE_CONTROL = 3
     */
    CONTROL(3),

    /**
     * Token agregado o definido por el modelo/usuario.
     *
     * LLAMA_TOKEN_TYPE_USER_DEFINED = 4
     */
    USER_DEFINED(4),

    /**
     * Entrada del vocabulario que no debe utilizarse
     * durante tokenización normal.
     *
     * LLAMA_TOKEN_TYPE_UNUSED = 5
     */
    UNUSED(5),

    /**
     * Token que representa directamente un byte.
     *
     * LLAMA_TOKEN_TYPE_BYTE = 6
     */
    BYTE(6);


    // =========================================================
    // ID
    // =========================================================

    private final int llamaId;


    KAILlamaTokenType(
            int llamaId) {

        this.llamaId =
                llamaId;
    }


    /**
     * ID compatible con llama_token_type.
     */
    public int llamaId() {

        return llamaId;
    }


    // =========================================================
    // LOOKUP
    // =========================================================

    /**
     * Convierte el valor almacenado en GGUF a
     * KAILlamaTokenType.
     */
    public static KAILlamaTokenType fromLlama(
            int value) {

        return switch (value) {

            case 0 -> UNDEFINED;
            case 1 -> NORMAL;
            case 2 -> UNKNOWN;
            case 3 -> CONTROL;
            case 4 -> USER_DEFINED;
            case 5 -> UNUSED;
            case 6 -> BYTE;

            default ->
                    throw new IllegalArgumentException(
                            "Unknown llama token type: "
                            + value);
        };
    }


    // =========================================================
    // HELPERS
    // =========================================================

    public boolean isNormal() {

        return this == NORMAL;
    }

    public boolean isUnknown() {

        return this == UNKNOWN;
    }

    public boolean isControl() {

        return this == CONTROL;
    }

    public boolean isUserDefined() {

        return this == USER_DEFINED;
    }

    public boolean isUnused() {

        return this == UNUSED;
    }

    public boolean isByte() {

        return this == BYTE;
    }

    /**
     * Indica si normalmente debe considerarse
     * un token especial.
     */
    public boolean isSpecial() {

        return this == CONTROL
                || this == USER_DEFINED;
    }
}