package cl.mc3d.kai.llama;

/**
 * Parámetros de creación de un contexto de inferencia KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_context_params;
 *
 * de llama.cpp.
 *
 * Un KAILlamaModel contiene los pesos.
 *
 * KAILlamaContextParams define cómo se ejecutará
 * una sesión concreta sobre esos pesos.
 *
 * Ejemplo:
 *
 * KAILlamaModel
 *      │
 *      ▼
 * KAILlamaContextParams
 *      │
 *      ├── contextSize
 *      ├── batchSize
 *      ├── microBatchSize
 *      ├── threads
 *      ├── KV cache
 *      └── GPU offload
 *              │
 *              ▼
 *      KAILlamaContext
 */
public final class KAILlamaContextParams {

    /**
     * Tamaño máximo del contexto activo.
     *
     * Equivalente conceptual a:
     *
     *     llama_context_params.n_ctx
     *
     * 0 puede interpretarse como:
     *
     * usar el tamaño por defecto/del modelo.
     */
    public int contextSize = 4096;


    /**
     * Tamaño lógico máximo del batch.
     *
     * Equivalente conceptual a:
     *
     *     llama_context_params.n_batch
     */
    public int batchSize = 512;


    /**
     * Tamaño físico de micro-batch utilizado
     * durante la ejecución.
     *
     * Equivalente conceptual a:
     *
     *     llama_context_params.n_ubatch
     *
     * KAI puede dividir:
     *
     * batch = 512
     *
     * en:
     *
     * 4 micro-batches de 128.
     */
    public int microBatchSize = 128;


    /**
     * Número máximo de secuencias simultáneas.
     *
     * Equivalente conceptual a:
     *
     *     llama_context_params.n_seq_max
     */
    public int maxSequences = 1;


    /**
     * Número de threads CPU utilizados
     * para operaciones generales.
     */
    public int threads =
            Runtime.getRuntime()
                    .availableProcessors();


    /**
     * Threads CPU utilizados para procesamiento
     * de batches.
     */
    public int batchThreads =
            Runtime.getRuntime()
                    .availableProcessors();


    /**
     * Seed del contexto.
     *
     * -1 = automático.
     */
    public int seed =
            KAILlama.DEFAULT_SEED;


    // =========================================================
    // KV CACHE
    // =========================================================

    /**
     * Tipo utilizado para almacenar K en KV cache.
     *
     * Inicialmente:
     *
     * F16
     */
    public KAIKVType keyType =
            KAIKVType.F16;


    /**
     * Tipo utilizado para almacenar V en KV cache.
     */
    public KAIKVType valueType =
            KAIKVType.F16;


    /**
     * Indica si K, Q y V deben ejecutarse/offload
     * mediante GPU cuando el backend lo permita.
     *
     * Equivalente conceptual a:
     *
     *     offload_kqv
     */
    public boolean offloadKQV = true;


    /**
     * Mantener KV cache en GPU cuando sea posible.
     *
     * Extensión KAI.
     *
     * true:
     *
     * KV cache -> VRAM
     *
     * false:
     *
     * KV cache -> RAM
     */
    public boolean kvCacheOnGpu = true;


    // =========================================================
    // COMPUTE
    // =========================================================

    /**
     * Permite que operaciones del grafo sean
     * offloaded hacia GPU.
     *
     * En el runtime actual, la selección efectiva de GPU la realizan los
     * runtimes KAICuda* certificados. CPU permanece como fallback. Este flag
     * conserva semántica de contrato y no habilita una ruta gráfica.
     */
    public boolean operationOffload = true;


    /**
     * Solicita ejecución de embeddings.
     *
     * Útil para modelos usados como encoder
     * o generación de embeddings.
     */
    public boolean embeddings = false;


    /**
     * Si KAI debe generar logits para todas
     * las posiciones del batch.
     *
     * false:
     *
     * normalmente sólo el último token.
     */
    public boolean logitsAll = false;


    // =========================================================
    // ATTENTION
    // =========================================================

    /**
     * Permite utilizar una implementación optimizada
     * de attention cuando esté disponible.
     *
     * Extensión KAI.
     */
    public boolean flashAttention = true;


    /**
     * Permite usar kernels fusionados.
     *
     * Ejemplo:
     *
     * dequantize + matmul
     *
     * en una única operación GPU.
     */
    public boolean fusedKernels = true;


    // =========================================================
    // ROPE
    // =========================================================

    /**
     * Frecuencia base RoPE.
     *
     * 0 significa:
     *
     * utilizar metadata del modelo.
     */
    public float ropeFrequencyBase = 0.0f;


    /**
     * Escala de frecuencia RoPE.
     *
     * 0 significa:
     *
     * utilizar metadata del modelo.
     */
    public float ropeFrequencyScale = 0.0f;


    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Límite opcional de memoria para workspace
     * de esta sesión.
     *
     * -1 = automático.
     */
    public long maxWorkspaceBytes = -1L;


    /**
     * Reserva opcional máxima para KV cache.
     *
     * -1 = automático.
     */
    public long maxKvCacheBytes = -1L;


    /**
     * Permitir reutilización de buffers entre
     * llamadas decode().
     */
    public boolean reuseBuffers = true;


    // =========================================================
    // DISTRIBUTED
    // =========================================================

    /**
     * Identificador lógico de secuencia/nodo preferido.
     *
     * Primera versión local:
     *
     * -1 = automático.
     *
     * Puede ser útil posteriormente con Ignite.
     */
    public int preferredNode = -1;


    // =========================================================
    // COPY
    // =========================================================

    public KAILlamaContextParams copy() {

        KAILlamaContextParams copy =
                new KAILlamaContextParams();

        copy.contextSize =
                contextSize;

        copy.batchSize =
                batchSize;

        copy.microBatchSize =
                microBatchSize;

        copy.maxSequences =
                maxSequences;

        copy.threads =
                threads;

        copy.batchThreads =
                batchThreads;

        copy.seed =
                seed;

        copy.keyType =
                keyType;

        copy.valueType =
                valueType;

        copy.offloadKQV =
                offloadKQV;

        copy.kvCacheOnGpu =
                kvCacheOnGpu;

        copy.operationOffload =
                operationOffload;

        copy.embeddings =
                embeddings;

        copy.logitsAll =
                logitsAll;

        copy.flashAttention =
                flashAttention;

        copy.fusedKernels =
                fusedKernels;

        copy.ropeFrequencyBase =
                ropeFrequencyBase;

        copy.ropeFrequencyScale =
                ropeFrequencyScale;

        copy.maxWorkspaceBytes =
                maxWorkspaceBytes;

        copy.maxKvCacheBytes =
                maxKvCacheBytes;

        copy.reuseBuffers =
                reuseBuffers;

        copy.preferredNode =
                preferredNode;

        return copy;
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    public void validate() {

        if (contextSize < 0) {

            throw new IllegalArgumentException(
                    "contextSize < 0");
        }

        if (batchSize <= 0) {

            throw new IllegalArgumentException(
                    "batchSize must be > 0");
        }

        if (microBatchSize <= 0) {

            throw new IllegalArgumentException(
                    "microBatchSize must be > 0");
        }

        if (microBatchSize
                > batchSize) {

            throw new IllegalArgumentException(
                    "microBatchSize > batchSize");
        }

        if (maxSequences <= 0) {

            throw new IllegalArgumentException(
                    "maxSequences must be > 0");
        }

        if (threads <= 0) {

            throw new IllegalArgumentException(
                    "threads must be > 0");
        }

        if (batchThreads <= 0) {

            throw new IllegalArgumentException(
                    "batchThreads must be > 0");
        }

        if (maxWorkspaceBytes < -1) {

            throw new IllegalArgumentException(
                    "maxWorkspaceBytes must be -1 or >= 0");
        }

        if (maxKvCacheBytes < -1) {

            throw new IllegalArgumentException(
                    "maxKvCacheBytes must be -1 or >= 0");
        }

        if (ropeFrequencyBase < 0.0f) {

            throw new IllegalArgumentException(
                    "ropeFrequencyBase < 0");
        }

        if (ropeFrequencyScale < 0.0f) {

            throw new IllegalArgumentException(
                    "ropeFrequencyScale < 0");
        }
    }


    // =========================================================
    // HELPERS
    // =========================================================

    public boolean gpuKVCacheEnabled() {

        return offloadKQV
                && kvCacheOnGpu;
    }

    public boolean usesMicroBatching() {

        return microBatchSize
                < batchSize;
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaContextParams{" +
                "contextSize=" + contextSize +
                ", batchSize=" + batchSize +
                ", microBatchSize=" + microBatchSize +
                ", maxSequences=" + maxSequences +
                ", threads=" + threads +
                ", batchThreads=" + batchThreads +
                ", seed=" + seed +
                ", keyType=" + keyType +
                ", valueType=" + valueType +
                ", offloadKQV=" + offloadKQV +
                ", kvCacheOnGpu=" + kvCacheOnGpu +
                ", operationOffload=" + operationOffload +
                ", embeddings=" + embeddings +
                ", logitsAll=" + logitsAll +
                ", flashAttention=" + flashAttention +
                ", fusedKernels=" + fusedKernels +
                ", maxWorkspaceBytes=" + maxWorkspaceBytes +
                ", maxKvCacheBytes=" + maxKvCacheBytes +
                '}';
    }
}