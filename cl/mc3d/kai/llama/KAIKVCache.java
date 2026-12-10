package cl.mc3d.kai.llama;

/**
 * KV Cache asociado a un KAILlamaContext.
 *
 * Contiene las claves (K) y valores (V) generados
 * durante la inferencia autoregresiva.
 *
 * NO pertenece al KAILlamaModel.
 *
 * Un mismo modelo puede tener múltiples contextos:
 *
 * KAILlamaModel
 *      │
 *      ├── KAILlamaContext A
 *      │       └── KAIKVCache A
 *      │
 *      ├── KAILlamaContext B
 *      │       └── KAIKVCache B
 *      │
 *      └── KAILlamaContext C
 *              └── KAIKVCache C
 *
 *
 * La implementación concreta decide si el cache permanece en RAM o utiliza
 * recursos asociados a una ruta GPU. La interfaz no expone APIs gráficas ni
 * detalles del driver CUDA.
 */
public interface KAIKVCache {

    // =========================================================
    // CONFIGURATION
    // =========================================================

    /**
     * Tipo utilizado para almacenar las claves K.
     */
    KAIKVType keyType();

    /**
     * Tipo utilizado para almacenar los valores V.
     */
    KAIKVType valueType();

    /**
     * Número máximo de posiciones/tokens que
     * puede contener el cache.
     */
    long capacity();

    /**
     * Número máximo de secuencias independientes.
     */
    int maxSequences();


    // =========================================================
    // STATE
    // =========================================================

    /**
     * Número total de posiciones actualmente utilizadas.
     */
    long usedPositions();

    /**
     * Número de posiciones utilizadas por una secuencia.
     */
    long usedPositions(
            int sequenceId
    );

    /**
     * Indica si el KV cache está vacío.
     */
    default boolean isEmpty() {

        return usedPositions() == 0;
    }

    /**
     * Indica si se alcanzó la capacidad máxima.
     */
    default boolean isFull() {

        return usedPositions() >= capacity();
    }


    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Localización principal del KV cache.
     *
     * Normalmente:
     *
     * RAM
     *
     * o:
     *
     * VRAM
     */
    KAITensorLocation location();

    /**
     * Memoria actualmente utilizada por K.
     */
    long keyBytes();

    /**
     * Memoria actualmente utilizada por V.
     */
    long valueBytes();

    /**
     * Memoria total utilizada.
     */
    default long totalBytes() {

        return keyBytes()
                + valueBytes();
    }


    // =========================================================
    // POSITION MANAGEMENT
    // =========================================================

    /**
     * Reserva posiciones para una secuencia.
     *
     * El backend puede utilizar esto antes del decode()
     * para asegurar que existe espacio suficiente.
     *
     * @param sequenceId secuencia
     * @param position posición inicial
     * @param count número de posiciones
     */
    void reserve(
            int sequenceId,
            long position,
            int count
    );

    /**
     * Indica que una posición ha sido escrita correctamente.
     *
     * Generalmente será llamada por el motor de inferencia
     * después de generar K y V.
     */
    void commit(
            int sequenceId,
            long position,
            int count
    );


    // =========================================================
    // SEQUENCE MANAGEMENT
    // =========================================================

    /**
     * Elimina completamente el KV cache
     * asociado a una secuencia.
     */
    void clearSequence(
            int sequenceId
    );

    /**
     * Elimina un rango de posiciones.
     *
     * Útil para:
     *
     * - sliding context
     * - context shift
     * - rollback
     */
    void remove(
            int sequenceId,
            long fromPosition,
            long toPosition
    );

    /**
     * Copia el estado KV de una secuencia a otra.
     *
     * Útil para:
     *
     * - branching
     * - prompt sharing
     * - speculative decoding
     */
    void copySequence(
            int sourceSequenceId,
            int targetSequenceId,
            long fromPosition,
            long toPosition
    );


    // =========================================================
    // RESET
    // =========================================================

    /**
     * Limpia completamente el KV cache.
     *
     * No necesariamente libera los buffers físicos.
     *
     * Esto permite reutilizar VRAM/RAM entre prompts.
     */
    void clear();


    // =========================================================
    // LIFECYCLE
    // =========================================================

    /**
     * Indica si el cache fue liberado.
     */
    boolean isClosed();

    /**
     * Libera los recursos asociados.
     *
     * Debe liberar los recursos que pertenezcan a la implementación concreta,
     * ya sean buffers RAM u otros recursos asociados al backend.
     */
    void close();
}