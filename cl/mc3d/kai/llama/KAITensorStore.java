package cl.mc3d.kai.llama;

import java.util.Collection;
import java.util.Set;

/**
 * Almacén de tensores de un KAILlamaModel.
 *
 * Abstrae dónde están físicamente los pesos.
 *
 * Posibles implementaciones:
 *
 *     KAIMmapTensorStore
 *     KAIRamTensorStore
 *     KAIIgniteTensorStore
 *     KAIHybridTensorStore
 *
 *
 * Arquitectura:
 *
 *                   KAILlamaModel
 *                         │
 *                         ▼
 *                   KAITensorStore
 *                         │
 *               ┌─────────┴─────────┐
 *              MMAP                RAM
 *
 * IGNITE y VRAM forman parte del contrato de localización, pero el loader base
 * implementa MMAP/RAM y los runtimes CUDA administran su propia residencia GPU.
 *
 *
 * IMPORTANTE:
 *
 * El TensorStore representa la residencia y acceso a los
 * tensores, pero NO ejecuta operaciones matemáticas.
 *
 * El cálculo pertenece a:
 *
 *     KAILlamaInferenceEngine
 *
 * y:
 *
 *     los runtimes de ejecución CPU/CUDA
 */
public interface KAITensorStore {

    // =========================================================
    // LOOKUP
    // =========================================================

    /**
     * Comprueba si existe un tensor.
     */
    boolean contains(
            String tensorName
    );

    /**
     * Obtiene un tensor por nombre.
     *
     * Ejemplos:
     *
     * token_embd.weight
     * blk.0.attn_q.weight
     * blk.0.attn_k.weight
     * output.weight
     *
     * @throws IllegalArgumentException si no existe
     */
    KAITensor tensor(
            String tensorName
    );


    // =========================================================
    // COLLECTION
    // =========================================================

    /**
     * Número total de tensores registrados.
     */
    int size();

    /**
     * Nombres de todos los tensores.
     */
    Set<String> names();

    /**
     * Vista de los tensores registrados.
     */
    Collection<KAITensor> tensors();


    // =========================================================
    // LOCATION
    // =========================================================

    /**
     * Localización actual de un tensor.
     */
    KAITensorLocation location(
            String tensorName
    );

    /**
     * Actualiza la localización conocida del tensor.
     *
     * Ejemplo:
     *
     * MMAP -> VRAM
     *
     * después de hacer GPU offload.
     *
     * IMPORTANTE:
     *
     * Este método actualiza metadata de residencia.
     * La transferencia real debe haber sido realizada por el runtime de
     * ejecución correspondiente.
     */
    void markLocation(
            String tensorName,
            KAITensorLocation location
    );


    // =========================================================
    // MEMORY INFORMATION
    // =========================================================

    /**
     * Tamaño lógico total de los tensores.
     */
    long totalBytes();

    /**
     * Memoria correspondiente actualmente a una
     * localización concreta.
     *
     * Ejemplo:
     *
     * bytesAt(VRAM)
     * bytesAt(RAM)
     * bytesAt(MMAP)
     */
    long bytesAt(
            KAITensorLocation location
    );


    // =========================================================
    // LIFECYCLE
    // =========================================================

    /**
     * Indica si el store fue cerrado.
     */
    boolean isClosed();

    /**
     * Libera los recursos que sean propiedad del store.
     *
     * Según implementación puede liberar:
     *
     * - mmap
     * - buffers RAM
     * - referencias Ignite
     *
     * Los recursos específicos de un backend de ejecución se liberan en el
     * runtime que los administra, no en este contrato.
     */
    void close();
}