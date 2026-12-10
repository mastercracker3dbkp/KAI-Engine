package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Representación parseada de un modelo GGUF.
 *
 * Es el resultado de:
 *
 *     KAIGGUFLoader.load(...)
 *
 * y constituye la etapa intermedia entre:
 *
 *     archivo GGUF
 *
 * y:
 *
 *     KAILlamaModel
 *
 *
 * Arquitectura:
 *
 * modelo.gguf
 *      │
 *      ▼
 * KAIGGUFLoader
 *      │
 *      ▼
 * KAIGGUFModelData
 *      │
 *      ├── metadata
 *      ├── tokenizer metadata
 *      ├── tensor descriptors
 *      ├── tensor data
 *      └── backing storage
 *              │
 *              ▼
 *       KAILlamaModel
 *
 *
 * IMPORTANTE:
 *
 * Esta clase:
 *
 * - NO ejecuta inferencia
 * - NO conoce AWT
 * - NO conoce OpenGL
 * - NO conoce VRAM
 *
 * Sólo representa el contenido GGUF ya interpretado.
 */
public final class KAIGGUFModelData
        implements AutoCloseable {

    // =========================================================
    // SOURCE
    // =========================================================

    /**
     * Archivo GGUF origen.
     *
     * Puede ser null para modelos provenientes,
     * por ejemplo, de Ignite.
     */
    private final Path path;

    /**
     * Modo mediante el cual se cargó el modelo.
     */
    private final KAILlamaLoadMode loadMode;


    // =========================================================
    // GGUF HEADER
    // =========================================================

    /**
     * Versión GGUF.
     */
    private final int ggufVersion;

    /**
     * Offset absoluto donde comienza la sección
     * de datos de tensores.
     */
    private final long tensorDataOffset;

    /**
     * Alineación GGUF utilizada para los tensores.
     */
    private final int alignment;


    // =========================================================
    // MODEL INFORMATION
    // =========================================================

    private final String architecture;

    private final String name;

    private final int layerCount;

    private final int embeddingSize;

    private final int contextTrain;

    private final long sizeBytes;


    // =========================================================
    // METADATA
    // =========================================================

    /**
     * Metadata GGUF completa.
     */
    private final Map<String, Object> metadata;


    // =========================================================
    // TENSORS
    // =========================================================

    /**
     * Tensores conservando el orden del GGUF.
     */
    private final List<KAIGGUFTensor> tensors;

    /**
     * Índice rápido por nombre.
     */
    private final Map<String, KAIGGUFTensor> tensorsByName;


    // =========================================================
    // BACKING STORAGE
    // =========================================================

    /**
     * Storage que contiene los bytes físicos de los tensores.
     *
     * Puede ser:
     *
     * - MappedByteBuffer
     * - ByteBuffer directo
     * - buffer RAM
     *
     * Se guarda como ByteBuffer para no acoplar
     * la API pública a una implementación concreta.
     */
    private KAIGGUFStorage storage;


    // =========================================================
    // STATE
    // =========================================================

    private volatile boolean closed;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    public KAIGGUFModelData(
            Path path,
            KAILlamaLoadMode loadMode,
            int ggufVersion,
            long tensorDataOffset,
            int alignment,
            String architecture,
            String name,
            int layerCount,
            int embeddingSize,
            int contextTrain,
            long sizeBytes,
            Map<String, Object> metadata,
            List<KAIGGUFTensor> tensors,
            ByteBuffer storage) {

        this(path, loadMode, ggufVersion, tensorDataOffset, alignment,
                architecture, name, layerCount, embeddingSize, contextTrain,
                sizeBytes, metadata, tensors,
                new KAIByteBufferGGUFStorage(storage));
    }

    KAIGGUFModelData(
            Path path,
            KAILlamaLoadMode loadMode,
            int ggufVersion,
            long tensorDataOffset,
            int alignment,
            String architecture,
            String name,
            int layerCount,
            int embeddingSize,
            int contextTrain,
            long sizeBytes,
            Map<String, Object> metadata,
            List<KAIGGUFTensor> tensors,
            KAIGGUFStorage storage) {

        if (ggufVersion <= 0) {

            throw new IllegalArgumentException(
                    "ggufVersion must be > 0");
        }

        if (tensorDataOffset < 0) {

            throw new IllegalArgumentException(
                    "tensorDataOffset < 0");
        }

        if (alignment <= 0) {

            throw new IllegalArgumentException(
                    "alignment must be > 0");
        }

        if (layerCount < 0) {

            throw new IllegalArgumentException(
                    "layerCount < 0");
        }

        if (embeddingSize < 0) {

            throw new IllegalArgumentException(
                    "embeddingSize < 0");
        }

        if (contextTrain < 0) {

            throw new IllegalArgumentException(
                    "contextTrain < 0");
        }

        if (sizeBytes < 0) {

            throw new IllegalArgumentException(
                    "sizeBytes < 0");
        }

        this.path =
                path;

        this.loadMode =
                Objects.requireNonNull(
                        loadMode,
                        "loadMode");

        this.ggufVersion =
                ggufVersion;

        this.tensorDataOffset =
                tensorDataOffset;

        this.alignment =
                alignment;

        this.architecture =
                Objects.requireNonNull(
                        architecture,
                        "architecture");

        this.name =
                name != null
                        ? name
                        : architecture;

        this.layerCount =
                layerCount;

        this.embeddingSize =
                embeddingSize;

        this.contextTrain =
                contextTrain;

        this.sizeBytes =
                sizeBytes;

        this.metadata =
                metadata != null
                        ? Collections.unmodifiableMap(
                                new LinkedHashMap<>(
                                        metadata))
                        : Collections.emptyMap();

        this.tensors =
                tensors != null
                        ? Collections.unmodifiableList(
                                new ArrayList<>(
                                        tensors))
                        : Collections.emptyList();

        Map<String, KAIGGUFTensor> index =
                new LinkedHashMap<>();

        for (KAIGGUFTensor tensor :
                this.tensors) {

            KAIGGUFTensor previous =
                    index.put(
                            tensor.name(),
                            tensor);

            if (previous != null) {

                throw new IllegalArgumentException(
                        "Duplicate GGUF tensor: "
                        + tensor.name());
            }
        }

        this.tensorsByName =
                Collections.unmodifiableMap(
                        index);

        this.storage =
                Objects.requireNonNull(
                        storage,
                        "storage");
    }


    // =========================================================
    // SOURCE
    // =========================================================

    public Path path() {

        ensureOpen();

        return path;
    }

    public KAILlamaLoadMode loadMode() {

        ensureOpen();

        return loadMode;
    }


    // =========================================================
    // GGUF INFO
    // =========================================================

    public int ggufVersion() {

        ensureOpen();

        return ggufVersion;
    }

    public long tensorDataOffset() {

        ensureOpen();

        return tensorDataOffset;
    }

    public int alignment() {

        ensureOpen();

        return alignment;
    }


    // =========================================================
    // MODEL INFO
    // =========================================================

    public String architecture() {

        ensureOpen();

        return architecture;
    }

    public String name() {

        ensureOpen();

        return name;
    }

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

    public long sizeBytes() {

        ensureOpen();

        return sizeBytes;
    }


    // =========================================================
    // METADATA
    // =========================================================

    public Map<String, Object> metadata() {

        ensureOpen();

        return metadata;
    }

    public boolean hasMetadata(
            String key) {

        ensureOpen();

        return metadata.containsKey(
                key);
    }

    public Object metadata(
            String key) {

        ensureOpen();

        return metadata.get(
                key);
    }

    public String metadataString(
            String key) {

        ensureOpen();

        Object value =
                metadata.get(
                        key);

        return value != null
                ? value.toString()
                : null;
    }

    public int metadataInt(
            String key,
            int defaultValue) {

        ensureOpen();

        Object value =
                metadata.get(
                        key);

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
                metadata.get(
                        key);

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
                metadata.get(
                        key);

        if (value instanceof Number number) {

            return number.floatValue();
        }

        return defaultValue;
    }

    public boolean metadataBoolean(
            String key,
            boolean defaultValue) {

        ensureOpen();

        Object value =
                metadata.get(
                        key);

        if (value instanceof Boolean bool) {

            return bool;
        }

        return defaultValue;
    }


    // =========================================================
    // TENSORS
    // =========================================================

    public int tensorCount() {

        ensureOpen();

        return tensors.size();
    }

    public List<KAIGGUFTensor> tensors() {

        ensureOpen();

        return tensors;
    }

    public boolean hasTensor(
            String name) {

        ensureOpen();

        return tensorsByName.containsKey(
                name);
    }

    public KAIGGUFTensor tensor(
            String name) {

        ensureOpen();

        KAIGGUFTensor tensor =
                tensorsByName.get(
                        name);

        if (tensor == null) {

            throw new IllegalArgumentException(
                    "GGUF tensor not found: "
                    + name);
        }

        return tensor;
    }


    // =========================================================
    // TENSOR DATA
    // =========================================================

    /**
     * V6.32.0 primary tensor view. The GGUF remains long-addressable end to
     * end and no ByteBuffer is introduced on the Java-25 production path.
     */
    public MemorySegment tensorSegment(
            KAIGGUFTensor tensor) {

        ensureOpen();
        Objects.requireNonNull(tensor, "tensor");

        long absoluteOffset = Math.addExact(tensorDataOffset, tensor.offset());
        long end = Math.addExact(absoluteOffset, tensor.byteSize());

        if (absoluteOffset < 0 || end > storage.size()) {
            throw new IllegalStateException(
                    "Tensor outside GGUF storage: " + tensor.name()
                    + " offset=" + absoluteOffset
                    + " bytes=" + tensor.byteSize()
                    + " storage=" + storage.size());
        }

        return storage.segment(absoluteOffset, tensor.byteSize()).asReadOnly();
    }

    public MemorySegment tensorSegment(String tensorName) {
        return tensorSegment(tensor(tensorName));
    }

    /**
     * Historical ByteBuffer compatibility view. Core KAI code should use
     * tensorSegment(); this method remains for older kernels and probes.
     */
    public ByteBuffer tensorData(
            KAIGGUFTensor tensor) {

        MemorySegment segment = tensorSegment(tensor);
        if (segment.byteSize() > Integer.MAX_VALUE) {
            throw new IllegalStateException(
                    "A single tensor exceeds ByteBuffer compatibility range: "
                    + tensor.name() + " bytes=" + tensor.byteSize()
                    + "; use tensorSegment()");
        }
        return segment.asByteBuffer().asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
    }

    public ByteBuffer tensorData(String tensorName) {
        return tensorData(tensor(tensorName));
    }


    // =========================================================
    // TENSOR STORE
    // =========================================================

    /**
     * Construye el TensorStore correspondiente al modelo.
     *
     * Inicialmente todos los tensores conservan la
     * localización indicada por el descriptor GGUF.
     */
    public KAITensorStore createTensorStore() {

        ensureOpen();

        KAIBasicTensorStore store =
                new KAIBasicTensorStore();

        for (KAIGGUFTensor tensor :
                tensors) {

            store.add(
                    tensor);
        }

        return store;
    }


    // =========================================================
    // MEMORY
    // =========================================================

    /** Primary whole-storage MemorySegment view for internal KAI diagnostics. */
    MemorySegment storageSegment() {
        ensureOpen();
        return storage.segment(0L, storage.size()).asReadOnly();
    }

    /** Historical whole-storage ByteBuffer compatibility view. */
    ByteBuffer storage() {

        ensureOpen();

        if (storage.size() > Integer.MAX_VALUE) {
            throw new IllegalStateException(
                    "Whole-file ByteBuffer view unavailable for multi-GB GGUF; "
                    + "use storageSegment()/tensorSegment()");
        }

        return storageSegment().asByteBuffer()
                .asReadOnlyBuffer()
                .order(ByteOrder.LITTLE_ENDIAN);
    }

    public String storageKind() {
        ensureOpen();
        return storage.kind();
    }

    public boolean windowedStorage() {
        ensureOpen();
        return storage.isWindowed();
    }

    /**
     * V6.32.0 diagnostic/load split: request that all pages of the mapped
     * GGUF are faulted into physical memory before any CPU autotune/warmup.
     * MemorySegment.load() is a best-effort OS residency request; it does not
     * copy or dequantize tensors and it does not execute inference kernels.
     */
    public void loadMappedStorageIntoMemory() {
        ensureOpen();
        MemorySegment segment = storageSegment();
        if (segment.isMapped()) {
            segment.load();
        }
    }

    /** True when the primary whole-file storage is an OS mapped segment. */
    public boolean mappedStorage() {
        ensureOpen();
        return storageSegment().isMapped();
    }

    /**
     * Advisory mapped-page residency state reported by the JDK/OS.
     * Non-mapped storage is already memory backed and therefore reports true.
     */
    public boolean mappedStorageLoaded() {
        ensureOpen();
        MemorySegment segment = storageSegment();
        return !segment.isMapped() || segment.isLoaded();
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    public boolean isClosed() {

        return closed;
    }

    @Override
    public void close() {

        if (closed) {
            return;
        }

        closed = true;

        KAIGGUFStorage current = storage;
        storage = null;
        if (current != null) {
            current.close();
        }
    }

    private void ensureOpen() {

        if (closed) {

            throw new IllegalStateException(
                    "KAIGGUFModelData has already been closed");
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAIGGUFModelData{" +
                "path=" + path +
                ", ggufVersion=" + ggufVersion +
                ", architecture='" +
                architecture + '\'' +
                ", name='" +
                name + '\'' +
                ", layers=" +
                layerCount +
                ", embedding=" +
                embeddingSize +
                ", contextTrain=" +
                contextTrain +
                ", tensors=" +
                tensors.size() +
                ", tensorDataOffset=" +
                tensorDataOffset +
                ", alignment=" +
                alignment +
                ", sizeBytes=" +
                sizeBytes +
                ", loadMode=" +
                loadMode +
                '}';
    }
}