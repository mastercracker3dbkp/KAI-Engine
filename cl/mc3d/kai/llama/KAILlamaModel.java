package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Map;
import java.util.Objects;

/**
 * Representa un modelo LLM cargado por KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_model;
 *
 * de llama.cpp.
 *
 * Esta clase NO ejecuta inferencia.
 *
 * Responsabilidades:
 *
 * - representar el modelo cargado
 * - conservar metadata GGUF
 * - conservar información de arquitectura
 * - mantener referencia al almacenamiento de tensores
 * - conocer qué backend está utilizando
 *
 * La ejecución pertenece a:
 *
 *     KAILlamaContext
 *
 * Arquitectura:
 *
 * GGUF
 *   ↓
 * KAILlama.modelLoadFromFile()
 *   ↓
 * KAILlamaModel
 *   │
 *   ├── metadata
 *   ├── vocab
 *   ├── tensor store
 *   └── backend
 *         ↓
 *    KAILlamaContext
 *         ↓
 *       decode()
 */
public final class KAILlamaModel {

    /**
     * Identificador interno del modelo.
     */
    private final long id;

    /**
     * Archivo GGUF origen.
     */
    private final Path path;

    /**
     * Arquitectura declarada por GGUF.
     *
     * Ejemplos:
     *
     * llama
     * mistral
     * qwen2
     * gemma
     * phi
     */
    private final String architecture;

    /**
     * Nombre del modelo declarado en GGUF.
     *
     * general.name
     */
    private final String name;

    /**
     * Metadata GGUF completa.
     */
    private final Map<String, Object> metadata;

    /**
     * Vocabulario/tokenizer asociado al modelo.
     */
    private final KAILlamaVocab vocab;

    /**
     * Número de capas transformer.
     */
    private final int layerCount;

    /**
     * Dimensión del embedding.
     */
    private final int embeddingSize;

    /**
     * Contexto máximo usado durante entrenamiento.
     */
    private final int contextTrain;

    /**
     * Número total de tensores GGUF.
     */
    private final int tensorCount;

    /**
     * Tamaño físico del modelo GGUF.
     */
    private final long sizeBytes;

    /**
     * Backend seleccionado.
     *
     * Ej:
     *
     * CPU
     * CUDA_CPU
     * DISTRIBUTED
     */
    private final KAILlamaBackend backend;

    /**
     * Almacenamiento interno de los tensores.
     *
     * Puede representar:
     *
     * mmap
     * RAM
     * Ignite
     * VRAM cache
     *
     * Se mantiene como interfaz para no acoplar
     * KAILlamaModel a una implementación concreta.
     */
    private final KAITensorStore tensorStore;

    /**
     * Backing GGUF que mantiene accesibles los bytes físicos de los pesos.
     *
     * V6.32.0: el modelo debe conservar este objeto durante toda su vida.
     * Los descriptores de KAITensorStore por sí solos no contienen los bytes
     * necesarios para ejecutar MATVEC durante inferencia.
     */
    private final KAIGGUFModelData ggufData;

    /**
     * Estado de liberación.
     */
    private volatile boolean closed;

    KAILlamaModel(
            long id,
            Path path,
            String architecture,
            String name,
            Map<String, Object> metadata,
            KAILlamaVocab vocab,
            int layerCount,
            int embeddingSize,
            int contextTrain,
            int tensorCount,
            long sizeBytes,
            KAILlamaBackend backend,
            KAITensorStore tensorStore,
            KAIGGUFModelData ggufData) {

        this.id = id;

        this.path =
                Objects.requireNonNull(
                        path,
                        "path");

        this.architecture =
                Objects.requireNonNull(
                        architecture,
                        "architecture");

        this.name =
                name != null
                        ? name
                        : path.getFileName().toString();

        this.metadata =
                metadata != null
                        ? Collections.unmodifiableMap(metadata)
                        : Collections.emptyMap();

        this.vocab =
                Objects.requireNonNull(
                        vocab,
                        "vocab");

        this.layerCount =
                layerCount;

        this.embeddingSize =
                embeddingSize;

        this.contextTrain =
                contextTrain;

        this.tensorCount =
                tensorCount;

        this.sizeBytes =
                sizeBytes;

        this.backend =
                Objects.requireNonNull(
                        backend,
                        "backend");

        this.tensorStore =
                Objects.requireNonNull(
                        tensorStore,
                        "tensorStore");

        this.ggufData =
                Objects.requireNonNull(
                        ggufData,
                        "ggufData");
    }

    // =========================================================
    // IDENTIFICATION
    // =========================================================

    public long id() {
        return id;
    }

    public Path path() {
        ensureOpen();
        return path;
    }

    public String architecture() {
        ensureOpen();
        return architecture;
    }

    public String name() {
        ensureOpen();
        return name;
    }


    // =========================================================
    // MODEL INFORMATION
    // =========================================================

    public int layerCount() {
        ensureOpen();
        return layerCount;
    }

    public int embeddingSize() {
        ensureOpen();
        return embeddingSize;
    }

    public int contextTrain() {
        ensureOpen();
        return contextTrain;
    }

    public int tensorCount() {
        ensureOpen();
        return tensorCount;
    }

    public long sizeBytes() {
        ensureOpen();
        return sizeBytes;
    }

    /** V6.32.0: diagnostics for the interactive GGUF loader. */
    public String ggufStorageKind() {
        ensureOpen();
        return ggufData.storageKind();
    }

    /** V6.32.0: true when the GGUF is accessed through long-addressed windows. */
    public boolean ggufWindowedStorage() {
        ensureOpen();
        return ggufData.windowedStorage();
    }

    /** V6.32.0: true when the GGUF backing is an OS mapped MemorySegment. */
    public boolean ggufMappedStorage() {
        ensureOpen();
        return ggufData.mappedStorage();
    }

    /**
     * V6.32.0: fault mapped GGUF pages into memory without running autotune,
     * prefill, decode, dequantization, or any Q4/Q6 arithmetic kernel.
     */
    public void loadMappedGGUFIntoMemory() {
        ensureOpen();
        ggufData.loadMappedStorageIntoMemory();
    }

    /** V6.32.0 advisory JDK/OS residency state after load(). */
    public boolean ggufMappedStorageLoaded() {
        ensureOpen();
        return ggufData.mappedStorageLoaded();
    }


    // =========================================================
    // VOCAB
    // =========================================================

    public KAILlamaVocab vocab() {
        ensureOpen();
        return vocab;
    }


    // =========================================================
    // METADATA GGUF
    // =========================================================

    public Map<String, Object> metadata() {
        ensureOpen();
        return metadata;
    }

    public Object metadata(
            String key) {

        ensureOpen();

        return metadata.get(key);
    }

    public String metadataString(
            String key) {

        ensureOpen();

        Object value =
                metadata.get(key);

        return value != null
                ? value.toString()
                : null;
    }

    public int metadataInt(
            String key,
            int defaultValue) {

        ensureOpen();

        Object value =
                metadata.get(key);

        if (value instanceof Number number) {
            return number.intValue();
        }

        return defaultValue;
    }

    public long metadataLong(
            String key,
            long defaultValue) {

        ensureOpen();

        Object value =
                metadata.get(key);

        if (value instanceof Number number) {
            return number.longValue();
        }

        return defaultValue;
    }

    public float metadataFloat(
            String key,
            float defaultValue) {

        ensureOpen();

        Object value =
                metadata.get(key);

        if (value instanceof Number number) {
            return number.floatValue();
        }

        return defaultValue;
    }


    // =========================================================
    // BACKEND
    // =========================================================

    public KAILlamaBackend backend() {
        ensureOpen();
        return backend;
    }

    public boolean gpuBacked() {

        ensureOpen();

        return backend ==
                KAILlamaBackend.CUDA_CPU;
    }


    // =========================================================
    // TENSORS
    // =========================================================

    KAITensorStore tensorStore() {
        ensureOpen();
        return tensorStore;
    }

    /** V6.32.0: read-only tensor type histogram for startup/model diagnostics. */
    public java.util.Map<KAITensorType, Integer> tensorTypeCounts() {
        ensureOpen();
        java.util.EnumMap<KAITensorType, Integer> counts =
                new java.util.EnumMap<>(KAITensorType.class);
        for (KAITensor tensor : tensorStore.tensors()) {
            counts.merge(tensor.type(), 1, Integer::sum);
        }
        return java.util.Collections.unmodifiableMap(counts);
    }

    /** V6.32.0: number of tensors currently tagged at a given residence. */
    public int tensorsAt(KAITensorLocation location) {
        ensureOpen();
        int count = 0;
        for (KAITensor tensor : tensorStore.tensors()) {
            if (tensor.location() == location) count++;
        }
        return count;
    }

    /**
     * Vista de sólo lectura de los bytes físicos de un tensor GGUF.
     *
     * Package-private intencionalmente: la API pública del modelo continúa
     * siendo semántica; los motores KAI del mismo paquete pueden consumir
     * pesos sin acoplarse a AWT/OpenGL.
     */
    MemorySegment tensorSegment(String tensorName) {
        ensureOpen();
        return ggufData.tensorSegment(tensorName);
    }

    MemorySegment tensorSegment(KAITensor tensor) {
        ensureOpen();
        Objects.requireNonNull(tensor, "tensor");
        if (!(tensor instanceof KAIGGUFTensor ggufTensor)) {
            throw new IllegalArgumentException(
                    "Tensor is not backed by GGUF data: " + tensor.name());
        }
        return ggufData.tensorSegment(ggufTensor);
    }

    /** Historical compatibility adapter; prefer tensorSegment(). */
    java.nio.ByteBuffer tensorData(String tensorName) {
        ensureOpen();
        return ggufData.tensorData(tensorName);
    }

    java.nio.ByteBuffer tensorData(KAITensor tensor) {
        ensureOpen();
        Objects.requireNonNull(tensor, "tensor");
        if (!(tensor instanceof KAIGGUFTensor ggufTensor)) {
            throw new IllegalArgumentException(
                    "Tensor is not backed by GGUF data: " + tensor.name());
        }
        return ggufData.tensorData(ggufTensor);
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    public boolean isClosed() {
        return closed;
    }

    void close() {

        if (closed) {
            return;
        }

        closed = true;

        tensorStore.close();
        ggufData.close();
    }

    private void ensureOpen() {

        if (closed) {

            throw new IllegalStateException(
                    "KAILlamaModel has already been freed");
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaModel{" +
                "id=" + id +
                ", name='" + name + '\'' +
                ", architecture='" + architecture + '\'' +
                ", layers=" + layerCount +
                ", embedding=" + embeddingSize +
                ", contextTrain=" + contextTrain +
                ", tensors=" + tensorCount +
                ", size=" + sizeBytes +
                ", backend=" + backend +
                '}';
    }
}