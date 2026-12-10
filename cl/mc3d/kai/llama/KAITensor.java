package cl.mc3d.kai.llama;

/**
 * Tensor perteneciente a un modelo KAI/GGUF.
 *
 * Representa metadata lógica del tensor:
 *
 * - nombre
 * - tipo
 * - dimensiones
 * - tamaño físico
 * - ubicación actual
 *
 * NO ejecuta operaciones matemáticas.
 * NO conoce AWT.
 * NO conoce OpenGL.
 *
 * Arquitectura:
 *
 * GGUF
 *   ↓
 * KAITensor
 *   ↓
 * KAITensorStore
 *   ↓
 * KAILlamaModel
 *
 *
 * Durante la ejecución, el tensor puede ser consumido por una ruta CUDA
 * certificada o por los kernels CPU. El objeto KAITensor no conoce el backend.
 */
public interface KAITensor {

    // =========================================================
    // IDENTIFICATION
    // =========================================================

    /**
     * Nombre GGUF del tensor.
     *
     * Ejemplos:
     *
     * token_embd.weight
     * blk.0.attn_q.weight
     * blk.0.attn_k.weight
     * blk.0.attn_v.weight
     * blk.0.ffn_up.weight
     * output.weight
     */
    String name();


    // =========================================================
    // TYPE
    // =========================================================

    /**
     * Tipo físico del tensor.
     *
     * Ejemplos:
     *
     * F32
     * F16
     * Q4_0
     * Q4_K
     * Q5_K
     * Q6_K
     */
    KAITensorType type();


    // =========================================================
    // SHAPE
    // =========================================================

    /**
     * Dimensiones del tensor.
     *
     * Ejemplo:
     *
     * [4096, 4096]
     *
     * o:
     *
     * [4096]
     */
    long[] shape();


    /**
     * Número de dimensiones.
     */
    default int dimensions() {

        return shape().length;
    }


    /**
     * Tamaño de una dimensión concreta.
     */
    default long dimension(
            int index) {

        long[] shape =
                shape();

        if (index < 0
                || index >= shape.length) {

            throw new IndexOutOfBoundsException(
                    "Invalid tensor dimension: "
                    + index);
        }

        return shape[index];
    }


    // =========================================================
    // ELEMENT COUNT
    // =========================================================

    /**
     * Número lógico total de elementos del tensor.
     *
     * Ejemplo:
     *
     * shape = [4096, 4096]
     *
     * elements = 16.777.216
     */
    default long elementCount() {

        long result = 1;

        for (long dimension :
                shape()) {

            result =
                    Math.multiplyExact(
                            result,
                            dimension);
        }

        return result;
    }


    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Tamaño físico real de la representación almacenada.
     *
     * IMPORTANTE:
     *
     * Para un tensor Q4_K esto corresponde al tamaño
     * cuantizado real, NO al tamaño que tendría como F32.
     */
    long byteSize();


    /**
     * Offset del tensor dentro de su almacenamiento origen.
     *
     * Para GGUF/MMAP:
     *
     * offset dentro de la zona de datos GGUF.
     *
     * Para RAM/VRAM puede ser 0 o un offset dentro de
     * un almacenamiento agregado.
     */
    long offset();


    // =========================================================
    // LOCATION
    // =========================================================

    /**
     * Ubicación principal actualmente registrada.
     *
     * Ejemplos:
     *
     * MMAP
     * RAM
     * IGNITE
     * VRAM
     */
    KAITensorLocation location();


    // =========================================================
    // MODEL LAYER
    // =========================================================

    /**
     * Índice de layer transformer al que pertenece.
     *
     * Ejemplos:
     *
     * blk.0.attn_q.weight -> 0
     * blk.15.ffn_up.weight -> 15
     *
     * -1 significa que el tensor es global:
     *
     * token_embd.weight
     * output.weight
     * output_norm.weight
     */
    int layerIndex();


    /**
     * Indica si es un tensor global del modelo.
     */
    default boolean isGlobal() {

        return layerIndex() < 0;
    }


    // =========================================================
    // QUANTIZATION
    // =========================================================

    /**
     * Indica si el tensor está cuantizado.
     */
    default boolean isQuantized() {

        return type().isQuantized();
    }


    // =========================================================
    // DEBUG
    // =========================================================

    /**
     * Descripción breve del tensor.
     */
    default String description() {

        return name()
                + " "
                + type()
                + " "
                + java.util.Arrays.toString(
                        shape())
                + " "
                + byteSize()
                + " bytes"
                + " @"
                + location();
    }
}