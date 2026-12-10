package cl.mc3d.phoenix.gpu;

/**
 * Uso lógico de un buffer GPU administrado por Phoenix.
 *
 * No representa directamente constantes OpenGL.
 *
 * La implementación concreta, por ejemplo:
 *
 *     PhoenixOpenGLCompute
 *
 * decidirá cómo crear y utilizar físicamente el buffer.
 *
 *
 * Arquitectura:
 *
 * KAI
 *  ↓
 * PhoenixGpuBufferUsage
 *  ↓
 * PhoenixGpuBuffer
 *  ↓
 * PhoenixGpuCompute
 *  ↓
 * AWT / Java2D
 *  ↓
 * OpenGL
 *  ↓
 * VRAM
 */
public enum PhoenixGpuBufferUsage {

    /**
     * Pesos persistentes de un modelo.
     *
     * Ejemplos:
     *
     * token_embd.weight
     * blk.0.attn_q.weight
     * blk.0.ffn_up.weight
     *
     * Normalmente son buffers de larga duración.
     */
    MODEL_WEIGHT,

    /**
     * Entrada temporal de una operación.
     *
     * Ejemplos:
     *
     * tokens
     * embeddings
     * activaciones de entrada
     */
    INPUT,

    /**
     * Salida temporal de una operación.
     */
    OUTPUT,

    /**
     * KV cache de una sesión de inferencia.
     *
     * Ejemplos:
     *
     * kv.keys
     * kv.values
     *
     * Normalmente permanece residente durante
     * toda la vida del KAILlamaContext.
     */
    KV_CACHE,

    /**
     * Activaciones intermedias del modelo.
     *
     * Normalmente se reutilizan entre layers.
     */
    ACTIVATION,

    /**
     * Memoria temporal utilizada por kernels.
     *
     * Ejemplos:
     *
     * matmul workspace
     * attention workspace
     * reducción parcial
     */
    WORKSPACE,

    /**
     * Vector/matriz de logits.
     */
    LOGITS,

    /**
     * Buffer utilizado para parámetros o datos auxiliares.
     *
     * Ejemplos:
     *
     * escalas
     * índices
     * metadata compacta
     */
    AUXILIARY,

    /**
     * Buffer genérico cuando no existe
     * una categoría más específica.
     */
    GENERIC;


    // =========================================================
    // HELPERS
    // =========================================================

    /**
     * Indica si normalmente el buffer debe permanecer
     * residente durante bastante tiempo.
     */
    public boolean isPersistent() {

        return this == MODEL_WEIGHT
                || this == KV_CACHE;
    }

    /**
     * Indica si normalmente es memoria temporal
     * reutilizable.
     */
    public boolean isTemporary() {

        return this == INPUT
                || this == OUTPUT
                || this == ACTIVATION
                || this == WORKSPACE
                || this == LOGITS
                || this == AUXILIARY
                || this == GENERIC;
    }

    /**
     * Indica si el buffer pertenece directamente
     * a los pesos del modelo.
     */
    public boolean isModelWeight() {

        return this == MODEL_WEIGHT;
    }

    /**
     * Indica si pertenece al estado de una sesión.
     */
    public boolean isContextState() {

        return this == KV_CACHE
                || this == ACTIVATION
                || this == WORKSPACE
                || this == LOGITS
                || this == INPUT
                || this == OUTPUT;
    }
}