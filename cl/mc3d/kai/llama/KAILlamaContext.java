package cl.mc3d.kai.llama;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Contexto de inferencia KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_context;
 *
 * de llama.cpp.
 *
 * Un KAILlamaModel representa los pesos del modelo.
 *
 * Un KAILlamaContext representa una ejecución/sesión
 * sobre ese modelo.
 *
 * Arquitectura:
 *
 * KAILlamaModel
 *       │
 *       ▼
 * KAILlamaContext
 *       │
 *       ├── KV Cache
 *       ├── posiciones
 *       ├── batch
 *       ├── logits
 *       └── estado de ejecución
 *               │
 *               ▼
 *       KAILlamaRuntime
 *               │
 *               ├── KAICuda* / Phoenix CUDA Driver (cuando está certificado)
 *               └── CPU fallback determinístico
 */
public final class KAILlamaContext {

    /**
     * Identificador interno del contexto.
     */
    private final long id;

    /**
     * Modelo asociado.
     */
    private final KAILlamaModel model;

    /**
     * Parámetros con los cuales se creó el contexto.
     */
    private final KAILlamaContextParams params;

    /**
     * Tamaño máximo del contexto activo.
     *
     * Equivalente conceptual a llama_n_ctx().
     */
    private final int contextSize;

    /**
     * Tamaño máximo del batch.
     *
     * Equivalente conceptual a llama_n_batch().
     */
    private final int batchSize;

    /**
     * Tamaño de micro batch.
     *
     * Equivalente conceptual a llama_n_ubatch().
     */
    private final int microBatchSize;

    /**
     * Número máximo de secuencias simultáneas.
     *
     * Equivalente conceptual a llama_n_seq_max().
     */
    private final int maxSequences;

    /**
     * KV cache perteneciente a este contexto.
     *
     * IMPORTANTE:
     *
     * El KV cache NO pertenece al modelo.
     *
     * Dos contextos sobre el mismo modelo pueden tener
     * conversaciones completamente independientes.
     */
    private final KAIKVCache kvCache;

    /**
     * Estado interno reutilizable de la sesión. Puede contener buffers de
     * activaciones, workspace, logits y recursos asociados al backend.
     * KAILlamaContext no expone detalles de CUDA ni de la implementación CPU.
     */
    private final KAIContextState state;

    /**
     * Número de tokens procesados por este contexto.
     */
    private final AtomicLong decodedTokens =
            new AtomicLong();

    /**
     * Posición lógica actual dentro de la secuencia.
     */
    private long position;

    /**
     * Indica si el contexto fue liberado.
     */
    private volatile boolean closed;


    KAILlamaContext(
            long id,
            KAILlamaModel model,
            KAILlamaContextParams params,
            KAIKVCache kvCache,
            KAIContextState state) {

        this.id = id;

        this.model =
                Objects.requireNonNull(
                        model,
                        "model");

        this.params =
                Objects.requireNonNull(
                        params,
                        "params");

        this.kvCache =
                Objects.requireNonNull(
                        kvCache,
                        "kvCache");

        this.state =
                Objects.requireNonNull(
                        state,
                        "state");

        this.contextSize =
                params.contextSize;

        this.batchSize =
                params.batchSize;

        this.microBatchSize =
                params.microBatchSize;

        this.maxSequences =
                params.maxSequences;
    }


    // =========================================================
    // IDENTIFICATION
    // =========================================================

    public long id() {
        return id;
    }


    // =========================================================
    // MODEL
    // =========================================================

    public KAILlamaModel model() {

        ensureOpen();

        return model;
    }


    // =========================================================
    // PARAMETERS
    // =========================================================

    public KAILlamaContextParams params() {

        ensureOpen();

        return params;
    }


    // =========================================================
    // CONTEXT INFORMATION
    //
    // llama_n_ctx()
    // llama_n_batch()
    // llama_n_ubatch()
    // llama_n_seq_max()
    // =========================================================

    public int contextSize() {

        ensureOpen();

        return contextSize;
    }

    public int batchSize() {

        ensureOpen();

        return batchSize;
    }

    public int microBatchSize() {

        ensureOpen();

        return microBatchSize;
    }

    public int maxSequences() {

        ensureOpen();

        return maxSequences;
    }


    // =========================================================
    // POSITION
    // =========================================================

    /**
     * Posición actual de generación.
     */
    public long position() {

        ensureOpen();

        return position;
    }

    /**
     * Avanza la posición después de procesar tokens.
     *
     * Package-private:
     *
     * solamente KAILlamaRuntime / runtime KAI debe modificarla.
     */
    void advancePosition(
            int tokenCount) {

        ensureOpen();

        if (tokenCount < 0) {

            throw new IllegalArgumentException(
                    "tokenCount < 0");
        }

        position += tokenCount;

        decodedTokens.addAndGet(
                tokenCount);
    }


    // =========================================================
    // STATISTICS
    // =========================================================

    public long decodedTokens() {

        ensureOpen();

        return decodedTokens.get();
    }


    // =========================================================
    // KV CACHE
    // =========================================================

    KAIKVCache kvCache() {

        ensureOpen();

        return kvCache;
    }


    // =========================================================
    // BACKEND STATE
    // =========================================================

    KAIContextState state() {

        ensureOpen();

        return state;
    }


    // =========================================================
    // RESET
    // =========================================================

    /**
     * Limpia el estado conversacional del contexto.
     *
     * El modelo permanece cargado.
     */
    void reset() {

        ensureOpen();

        kvCache.clear();

        state.reset();

        position = 0;

        decodedTokens.set(0);
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    public boolean isClosed() {
        return closed;
    }

    /**
     * Equivalente conceptual a:
     *
     *     llama_free(ctx)
     */
    void close() {

        if (closed) {
            return;
        }

        closed = true;

        /*
         * Primero liberamos recursos específicos
         * de la inferencia.
         */
        state.close();

        /*
         * Después KV cache.
         */
        kvCache.close();
    }

    private void ensureOpen() {

        if (closed) {

            throw new IllegalStateException(
                    "KAILlamaContext has already been freed");
        }

        if (model.isClosed()) {

            throw new IllegalStateException(
                    "KAILlamaModel has already been freed");
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaContext{" +
                "id=" + id +
                ", model=" + model.name() +
                ", contextSize=" + contextSize +
                ", batchSize=" + batchSize +
                ", microBatchSize=" + microBatchSize +
                ", maxSequences=" + maxSequences +
                ", position=" + position +
                ", decodedTokens=" + decodedTokens.get() +
                '}';
    }
}