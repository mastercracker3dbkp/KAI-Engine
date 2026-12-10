package cl.mc3d.kai.llama;

/**
 * Estado interno de ejecución asociado a un KAILlamaContext.
 *
 * No representa los pesos del modelo.
 * No representa el KV cache.
 *
 * Su responsabilidad es conservar recursos temporales o
 * reutilizables necesarios para ejecutar encode()/decode().
 *
 * Ejemplos:
 *
 * - buffers de entrada
 * - buffers de salida
 * - logits
 * - workspace
 * - activaciones temporales
 * - programas/kernels compilados
 * - estado específico del backend
 *
 * Arquitectura:
 *
 * KAILlamaContext
 *      │
 *      ├── KAIKVCache
 *      │      └── estado K/V de la conversación
 *      │
 *      └── KAIContextState
 *             └── estado de ejecución reutilizable
 *
 *
 * La implementación concreta puede mantener recursos CPU o asociados a un
 * backend acelerado, pero esta interfaz no expone detalles de CUDA o gráficos.
 */
public interface KAIContextState {

    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Memoria utilizada actualmente por los recursos
     * temporales del contexto.
     *
     * No incluye necesariamente:
     *
     * - pesos del modelo
     * - KV cache
     */
    long usedBytes();


    /**
     * Capacidad total reservada actualmente para este contexto.
     */
    long capacityBytes();


    // =========================================================
    // LOGITS
    // =========================================================

    /**
     * Número de filas de logits actualmente disponibles.
     *
     * Normalmente:
     *
     * 1
     *
     * si sólo pedimos logits del último token.
     */
    int logitsCount();


    /**
     * Tamaño de cada vector de logits.
     *
     * Normalmente coincide con:
     *
     * vocab.size()
     */
    int logitsSize();


    /**
     * Obtiene una fila de logits.
     *
     * @param index índice de salida
     */
    float[] logits(
            int index
    );


    /**
     * Obtiene la última fila de logits disponible.
     */
    default float[] lastLogits() {

        int count =
                logitsCount();

        if (count <= 0) {

            throw new IllegalStateException(
                    "No logits available");
        }

        return logits(
                count - 1);
    }


    // =========================================================
    // EXECUTION STATE
    // =========================================================

    /**
     * Indica si hay una operación pendiente de sincronización.
     */
    boolean hasPendingWork();


    /**
     * Marca que comenzó trabajo del backend.
     *
     * Uso interno del motor de inferencia.
     */
    void markPending();


    /**
     * Marca que el backend terminó su trabajo.
     */
    void markCompleted();


    // =========================================================
    // RESET
    // =========================================================

    /**
     * Reinicia el estado lógico de inferencia.
     *
     * IMPORTANTE:
     *
     * reset() no debería destruir recursos reutilizables.
     *
     * Por ejemplo:
     *
     * antes:
     *
     * inputBuffer
     * outputBuffer
     * workspace
     *
     * reset()
     *
     * después:
     *
     * los buffers continúan reservados
     * pero el estado lógico vuelve a cero.
     */
    void reset();


    // =========================================================
    // LIFECYCLE
    // =========================================================

    boolean isClosed();


    /**
     * Libera completamente los recursos asociados
     * al contexto.
     *
     * La implementación es responsable de liberar correctamente sus recursos
     * específicos de backend.
     */
    void close();
}