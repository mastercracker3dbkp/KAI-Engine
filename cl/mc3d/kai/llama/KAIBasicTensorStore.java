package cl.mc3d.kai.llama;

import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * Implementación básica en memoria del índice de tensores KAI.
 *
 * No almacena necesariamente los bytes de los tensores.
 * Mantiene:
 *
 * - descriptor lógico KAITensor
 * - ubicación/residencia actual
 *
 * Los bytes reales pueden seguir perteneciendo a:
 *
 * - KAIGGUFModelData
 * - MMAP
 * - RAM
 * - Ignite
 * - VRAM
 *
 *
 * Arquitectura:
 *
 * KAIGGUFModelData
 *      │
 *      ├── backing storage
 *      │
 *      └── KAIGGUFTensor
 *              │
 *              ▼
 *      KAIBasicTensorStore
 *              │
 *              ├── tensor descriptor
 *              └── location state
 *
 *
 * Durante GPU offload:
 *
 * MMAP
 *   ↓
 * PhoenixGpuCompute.uploadTensor(...)
 *   ↓
 * VRAM
 *   ↓
 * markLocation(..., VRAM)
 */
public final class KAIBasicTensorStore
        implements KAITensorStore {

    /**
     * Mantiene orden de registro.
     *
     * Es útil para conservar el orden original de los
     * tensores GGUF durante debug/carga.
     */
    private final Map<String, Entry> entries =
            new LinkedHashMap<>();

    private volatile boolean closed;


    // =========================================================
    // REGISTRATION
    // =========================================================

    /**
     * Registra un tensor.
     *
     * Usado normalmente durante:
     *
     * KAIGGUFModelData.createTensorStore()
     */
    public void add(
            KAITensor tensor) {

        ensureOpen();

        Objects.requireNonNull(
                tensor,
                "tensor");

        String name =
                Objects.requireNonNull(
                        tensor.name(),
                        "tensor.name()");

        if (name.isBlank()) {

            throw new IllegalArgumentException(
                    "Tensor name is blank");
        }

        if (entries.containsKey(name)) {

            throw new IllegalArgumentException(
                    "Tensor already registered: "
                    + name);
        }

        entries.put(
                name,
                new Entry(
                        tensor,
                        tensor.location()));
    }


    /**
     * Registra varios tensores.
     */
    public void addAll(
            Collection<? extends KAITensor> tensors) {

        ensureOpen();

        Objects.requireNonNull(
                tensors,
                "tensors");

        for (KAITensor tensor :
                tensors) {

            add(tensor);
        }
    }


    // =========================================================
    // LOOKUP
    // =========================================================

    @Override
    public boolean contains(
            String tensorName) {

        ensureOpen();

        return tensorName != null
                && entries.containsKey(
                        tensorName);
    }

    @Override
    public KAITensor tensor(
            String tensorName) {

        ensureOpen();

        Entry entry =
                requireEntry(
                        tensorName);

        return entry.tensor;
    }


    // =========================================================
    // COLLECTION
    // =========================================================

    @Override
    public int size() {

        ensureOpen();

        return entries.size();
    }

    @Override
    public Set<String> names() {

        ensureOpen();

        return Collections.unmodifiableSet(
                entries.keySet());
    }

    @Override
    public Collection<KAITensor> tensors() {

        ensureOpen();

        return Collections.unmodifiableList(
                entries.values()
                        .stream()
                        .map(entry -> entry.tensor)
                        .toList());
    }


    // =========================================================
    // LOCATION
    // =========================================================

    @Override
    public KAITensorLocation location(
            String tensorName) {

        ensureOpen();

        return requireEntry(
                tensorName)
                .location;
    }

    @Override
    public void markLocation(
            String tensorName,
            KAITensorLocation location) {

        ensureOpen();

        Objects.requireNonNull(
                location,
                "location");

        Entry entry =
                requireEntry(
                        tensorName);

        entry.location =
                location;
    }


    /**
     * Permite consultar rápidamente todos los tensores
     * que actualmente están registrados en una ubicación.
     */
    public Collection<KAITensor> tensorsAt(
            KAITensorLocation location) {

        ensureOpen();

        Objects.requireNonNull(
                location,
                "location");

        return Collections.unmodifiableList(
                entries.values()
                        .stream()
                        .filter(
                                entry ->
                                        entry.location
                                                == location)
                        .map(
                                entry ->
                                        entry.tensor)
                        .toList());
    }


    // =========================================================
    // MEMORY
    // =========================================================

    @Override
    public long totalBytes() {

        ensureOpen();

        long total = 0;

        for (Entry entry :
                entries.values()) {

            total =
                    Math.addExact(
                            total,
                            entry.tensor.byteSize());
        }

        return total;
    }

    @Override
    public long bytesAt(
            KAITensorLocation location) {

        ensureOpen();

        Objects.requireNonNull(
                location,
                "location");

        long total = 0;

        for (Entry entry :
                entries.values()) {

            if (entry.location
                    == location) {

                total =
                        Math.addExact(
                                total,
                                entry.tensor.byteSize());
            }
        }

        return total;
    }


    /**
     * Número de tensores en una residencia concreta.
     */
    public int countAt(
            KAITensorLocation location) {

        ensureOpen();

        Objects.requireNonNull(
                location,
                "location");

        int count = 0;

        for (Entry entry :
                entries.values()) {

            if (entry.location
                    == location) {

                count++;
            }
        }

        return count;
    }


    // =========================================================
    // MODEL LAYERS
    // =========================================================

    /**
     * Obtiene todos los tensores pertenecientes a un layer.
     */
    public Collection<KAITensor> tensorsForLayer(
            int layerIndex) {

        ensureOpen();

        if (layerIndex < 0) {

            throw new IllegalArgumentException(
                    "layerIndex < 0");
        }

        return Collections.unmodifiableList(
                entries.values()
                        .stream()
                        .map(entry -> entry.tensor)
                        .filter(
                                tensor ->
                                        tensor.layerIndex()
                                                == layerIndex)
                        .toList());
    }


    /**
     * Tensores globales:
     *
     * - embeddings
     * - output
     * - norms globales
     * - otros con layerIndex < 0
     */
    public Collection<KAITensor> globalTensors() {

        ensureOpen();

        return Collections.unmodifiableList(
                entries.values()
                        .stream()
                        .map(entry -> entry.tensor)
                        .filter(KAITensor::isGlobal)
                        .toList());
    }


    // =========================================================
    // TYPE QUERY
    // =========================================================

    /**
     * Obtiene los tensores de un tipo concreto.
     *
     * Ejemplo:
     *
     * Q4_K
     */
    public Collection<KAITensor> tensorsOfType(
            KAITensorType type) {

        ensureOpen();

        Objects.requireNonNull(
                type,
                "type");

        return Collections.unmodifiableList(
                entries.values()
                        .stream()
                        .map(entry -> entry.tensor)
                        .filter(
                                tensor ->
                                        tensor.type()
                                                == type)
                        .toList());
    }


    // =========================================================
    // DEBUG / STATISTICS
    // =========================================================

    /**
     * Estadísticas simples agrupadas por ubicación.
     */
    public Map<KAITensorLocation, Long>
    bytesByLocation() {

        ensureOpen();

        Map<KAITensorLocation, Long> result =
                new LinkedHashMap<>();

        for (KAITensorLocation location :
                KAITensorLocation.values()) {

            result.put(
                    location,
                    bytesAt(location));
        }

        return Collections.unmodifiableMap(
                result);
    }


    /**
     * Estadísticas por tipo físico.
     */
    public Map<KAITensorType, Long>
    bytesByType() {

        ensureOpen();

        Map<KAITensorType, Long> result =
                new LinkedHashMap<>();

        for (Entry entry :
                entries.values()) {

            KAITensor tensor =
                    entry.tensor;

            result.merge(
                    tensor.type(),
                    tensor.byteSize(),
                    Math::addExact);
        }

        return Collections.unmodifiableMap(
                result);
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    @Override
    public boolean isClosed() {

        return closed;
    }

    @Override
    public void close() {

        if (closed) {
            return;
        }

        closed = true;

        /*
         * IMPORTANTE:
         *
         * Este store no es propietario necesariamente
         * del backing storage GGUF ni de los buffers OpenGL.
         *
         * Por eso no intenta:
         *
         * - desmapear GGUF
         * - liberar VRAM
         * - cerrar Ignite
         *
         * Esas responsabilidades corresponden a sus
         * respectivos componentes propietarios.
         */
        entries.clear();
    }


    // =========================================================
    // INTERNAL
    // =========================================================

    private Entry requireEntry(
            String tensorName) {

        Objects.requireNonNull(
                tensorName,
                "tensorName");

        Entry entry =
                entries.get(
                        tensorName);

        if (entry == null) {

            throw new IllegalArgumentException(
                    "Tensor not found: "
                    + tensorName);
        }

        return entry;
    }

    private void ensureOpen() {

        if (closed) {

            throw new IllegalStateException(
                    "KAIBasicTensorStore has been closed");
        }
    }


    // =========================================================
    // ENTRY
    // =========================================================

    /**
     * Separamos:
     *
     * descriptor del tensor
     *
     * de:
     *
     * estado de residencia actual.
     *
     * KAIGGUFTensor puede seguir siendo inmutable.
     */
    private static final class Entry {

        private final KAITensor tensor;

        private KAITensorLocation location;

        private Entry(
                KAITensor tensor,
                KAITensorLocation location) {

            this.tensor =
                    Objects.requireNonNull(
                            tensor,
                            "tensor");

            this.location =
                    Objects.requireNonNull(
                            location,
                            "location");
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        if (closed) {

            return "KAIBasicTensorStore{closed}";
        }

        String locations =
                java.util.Arrays.stream(
                                KAITensorLocation.values())
                        .map(
                                location ->
                                        location
                                        + "="
                                        + countAt(location))
                        .collect(
                                Collectors.joining(", "));

        return "KAIBasicTensorStore{" +
                "tensors=" +
                entries.size() +
                ", bytes=" +
                totalBytes() +
                ", " +
                locations +
                '}';
    }
}