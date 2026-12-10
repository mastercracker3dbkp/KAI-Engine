package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

/**
 * Motor de inferencia de KAI.
 *
 * Responsabilidad:
 *
 * KAILlamaRuntime
 *        │
 *        ▼
 * KAILlamaInferenceEngine
 *        │
 *        ├── crea KV cache
 *        ├── crea estado de ejecución
 *        ├── encode
 *        ├── decode
 *        └── logits
 *                │
 *                ▼
 *        PhoenixGpuCompute
 *                │
 *                ▼
 *            GPU / CPU
 *
 *
 * Esta interfaz contiene la semántica de ejecución tipo llama.cpp.
 * CUDA se selecciona en los runtimes dedicados y CPU es el fallback.
 *
 *
 * NO:
 *
 * - carga GGUF
 * - tokeniza
 * - hace sampling
 * - obtiene contextos gráficos
 * - administra AWT/Java2D
 */
public interface KAILlamaInferenceEngine {

    // =========================================================
    // CONTEXT RESOURCES
    // =========================================================

    /**
     * Crea el KV cache correspondiente a un contexto.
     *
     * El modelo contiene pesos compartidos.
     *
     * Cada KAILlamaContext debe poseer su propio KV cache.
     *
     *
     * @param model
     *      modelo asociado.
     *
     * @param params
     *      parámetros del contexto.
     *
     * @param compute
     *      backend GPU de Phoenix.
     *
     * @return KV cache inicializado.
     */
    KAIKVCache createKVCache(
            KAILlamaModel model,
            KAILlamaContextParams params,
            PhoenixGpuCompute compute);


    /**
     * Crea el estado de ejecución reutilizable.
     *
     * Puede contener:
     *
     * - input buffers
     * - activations
     * - workspace
     * - logits
     * - kernels
     * - programas GPU
     *
     * pero NO los pesos del modelo.
     */
    KAIContextState createContextState(
            KAILlamaModel model,
            KAILlamaContextParams params,
            PhoenixGpuCompute compute);


    // =========================================================
    // ENCODE
    // =========================================================

    /**
     * Ejecuta encoder inference.
     *
     * Equivalente conceptual de:
     *
     * llama_encode(...)
     *
     *
     * En modelos decoder-only puede no estar soportado.
     *
     * @return
     *      0 si fue exitoso.
     *
     *      distinto de 0 si ocurrió un error.
     */
    int encode(
            KAILlamaContext context,
            KAILlamaBatch batch,
            PhoenixGpuCompute compute);


    // =========================================================
    // DECODE
    // =========================================================

    /**
     * Ejecuta decoder inference.
     *
     * Equivalente conceptual de:
     *
     * llama_decode(...)
     *
     *
     * Flujo típico:
     *
     * tokens
     *   ↓
     * embeddings
     *   ↓
     * transformer blocks
     *   ↓
     * KV cache
     *   ↓
     * final norm
     *   ↓
     * output projection
     *   ↓
     * logits
     *
     *
     * @return
     *      0 si fue exitoso.
     *
     *      distinto de 0 si ocurrió un error.
     */
    int decode(
            KAILlamaContext context,
            KAILlamaBatch batch,
            PhoenixGpuCompute compute);


    // =========================================================
    // SYNCHRONIZATION
    // =========================================================

    /**
     * Espera a que finalicen operaciones pendientes
     * del contexto.
     *
     * Para GPU puede terminar delegando en:
     *
     * PhoenixGpuCompute.synchronize()
     */
    default void synchronize(
            KAILlamaContext context,
            PhoenixGpuCompute compute) {

        if (context == null) {

            throw new NullPointerException(
                    "context");
        }

        if (compute == null) {

            throw new NullPointerException(
                    "compute");
        }

        compute.synchronize();

        KAIContextState state =
                context.state();

        if (state.hasPendingWork()) {

            state.markCompleted();
        }
    }


    // =========================================================
    // LOGITS
    // =========================================================

    /**
     * Obtiene los últimos logits producidos.
     *
     * Normalmente corresponde a:
     *
     * getLogits(context, -1)
     *
     * o al último output solicitado.
     */
    float[] getLogits(
            KAILlamaContext context);


    /**
     * Obtiene los logits correspondientes a una posición
     * de salida del último batch.
     *
     * Semántica similar a:
     *
     * llama_get_logits_ith(...)
     *
     *
     * @param index
     *      índice dentro de las salidas del batch.
     */
    float[] getLogits(
            KAILlamaContext context,
            int index);


    // =========================================================
    // GPU-RESIDENT GREEDY LOGITS
    // =========================================================

    /**
     * V6.32.0 optional fast path: true when the last requested logits row
     * remains resident on GPU and already has a certified greedy argmax token.
     */
    default boolean hasGpuGreedyToken(KAILlamaContext context) { return false; }

    /** Returns the GPU argmax token without materializing the full logits row. */
    default int getGpuGreedyToken(KAILlamaContext context) {
        throw new IllegalStateException("GPU greedy token unavailable");
    }

    // =========================================================
    // CAPABILITIES
    // =========================================================

    /**
     * Indica si el engine soporta encode.
     */
    default boolean supportsEncode() {

        return true;
    }


    /**
     * Indica si el engine soporta decode.
     */
    default boolean supportsDecode() {

        return true;
    }


    /**
     * Indica si esta implementación utiliza GPU.
     */
    boolean usesGpu();
}