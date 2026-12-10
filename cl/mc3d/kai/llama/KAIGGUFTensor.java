package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;

/**
 * Descriptor de un tensor almacenado dentro de un modelo GGUF.
 *
 * Implementa:
 *
 *     KAITensor
 *
 *
 * Responsabilidades:
 *
 * - nombre del tensor
 * - tipo GGML/GGUF
 * - shape
 * - tamaño físico
 * - offset dentro de la sección de datos GGUF
 * - layer al que pertenece
 * - localización inicial
 *
 *
 * NO contiene los bytes del tensor.
 *
 * Los datos reales pertenecen a:
 *
 *     KAIGGUFModelData
 *
 *
 * Arquitectura:
 *
 * KAIGGUFModelData
 *      │
 *      ├── backing storage
 *      │      GGUF / mmap / RAM
 *      │
 *      └── KAIGGUFTensor
 *             ├── name
 *             ├── type
 *             ├── shape
 *             ├── offset
 *             └── byteSize
 *
 *
 * Para obtener los datos:
 *
 *     gguf.tensorData(tensor)
 */
public final class KAIGGUFTensor
        implements KAITensor {

    // =========================================================
    // IDENTIFICATION
    // =========================================================

    /**
     * Nombre GGUF.
     *
     * Ejemplos:
     *
     * token_embd.weight
     * blk.0.attn_q.weight
     * blk.0.attn_k.weight
     * blk.0.ffn_up.weight
     * output.weight
     */
    private final String name;


    // =========================================================
    // TYPE
    // =========================================================

    /**
     * Tipo físico GGML/GGUF.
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
    private final KAITensorType type;


    // =========================================================
    // SHAPE
    // =========================================================

    /**
     * Dimensiones lógicas.
     */
    private final long[] shape;


    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Tamaño físico real almacenado.
     *
     * Para Q4_K representa Q4_K,
     * no el equivalente F32.
     */
    private final long byteSize;

    /**
     * Offset relativo dentro de la sección de datos
     * de tensores del GGUF.
     *
     * Offset absoluto:
     *
     * gguf.tensorDataOffset()
     *      +
     * tensor.offset()
     */
    private final long offset;


    // =========================================================
    // MODEL STRUCTURE
    // =========================================================

    /**
     * Índice de layer transformer.
     *
     * -1:
     *
     * tensor global.
     */
    private final int layerIndex;


    // =========================================================
    // INITIAL LOCATION
    // =========================================================

    /**
     * Localización inicial del descriptor.
     *
     * Normalmente:
     *
     * MMAP
     *
     * o:
     *
     * RAM
     *
     * La residencia dinámica posterior se mantiene
     * en KAITensorStore.
     */
    private final KAITensorLocation location;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    public KAIGGUFTensor(
            String name,
            KAITensorType type,
            long[] shape,
            long byteSize,
            long offset,
            int layerIndex,
            KAITensorLocation location) {

        this.name =
                Objects.requireNonNull(
                        name,
                        "name");

        if (name.isBlank()) {

            throw new IllegalArgumentException(
                    "Tensor name is blank");
        }

        this.type =
                Objects.requireNonNull(
                        type,
                        "type");

        Objects.requireNonNull(
                shape,
                "shape");

        if (shape.length == 0) {

            throw new IllegalArgumentException(
                    "Tensor shape is empty: "
                    + name);
        }

        this.shape =
                shape.clone();

        for (int i = 0;
             i < this.shape.length;
             i++) {

            if (this.shape[i] <= 0) {

                throw new IllegalArgumentException(
                        "Invalid tensor dimension "
                        + this.shape[i]
                        + " at index "
                        + i
                        + " for "
                        + name);
            }
        }

        if (byteSize < 0) {

            throw new IllegalArgumentException(
                    "byteSize < 0 for "
                    + name);
        }

        if (offset < 0) {

            throw new IllegalArgumentException(
                    "offset < 0 for "
                    + name);
        }

        if (layerIndex < -1) {

            throw new IllegalArgumentException(
                    "layerIndex < -1 for "
                    + name);
        }

        this.byteSize =
                byteSize;

        this.offset =
                offset;

        this.layerIndex =
                layerIndex;

        this.location =
                Objects.requireNonNull(
                        location,
                        "location");
    }


    // =========================================================
    // IDENTIFICATION
    // =========================================================

    @Override
    public String name() {

        return name;
    }


    // =========================================================
    // TYPE
    // =========================================================

    @Override
    public KAITensorType type() {

        return type;
    }


    // =========================================================
    // SHAPE
    // =========================================================

    @Override
    public long[] shape() {

        /*
         * No exponemos el array interno.
         */
        return shape.clone();
    }

    @Override
    public int dimensions() {

        return shape.length;
    }

    @Override
    public long dimension(
            int index) {

        if (index < 0
                || index >= shape.length) {

            throw new IndexOutOfBoundsException(
                    "Invalid dimension "
                    + index
                    + " for tensor "
                    + name);
        }

        return shape[index];
    }

    @Override
    public long elementCount() {

        long count = 1;

        for (long dimension :
                shape) {

            count =
                    Math.multiplyExact(
                            count,
                            dimension);
        }

        return count;
    }


    // =========================================================
    // MEMORY
    // =========================================================

    @Override
    public long byteSize() {

        return byteSize;
    }

    @Override
    public long offset() {

        return offset;
    }


    // =========================================================
    // LOCATION
    // =========================================================

    @Override
    public KAITensorLocation location() {

        return location;
    }


    // =========================================================
    // LAYER
    // =========================================================

    @Override
    public int layerIndex() {

        return layerIndex;
    }

    @Override
    public boolean isGlobal() {

        return layerIndex < 0;
    }


    // =========================================================
    // QUANTIZATION
    // =========================================================

    @Override
    public boolean isQuantized() {

        return type.isQuantized();
    }


    // =========================================================
    // HELPERS
    // =========================================================

    /**
     * Indica si el tensor pertenece al layer indicado.
     */
    public boolean belongsToLayer(
            int layer) {

        return layerIndex == layer;
    }


    /**
     * Indica si el tensor comienza en una posición
     * alineada según la alineación GGUF indicada.
     */
    public boolean isAligned(
            int alignment) {

        if (alignment <= 0) {

            throw new IllegalArgumentException(
                    "alignment must be > 0");
        }

        return offset % alignment == 0;
    }


    /**
     * Offset absoluto dentro del archivo/storage GGUF.
     */
    public long absoluteOffset(
            long tensorDataOffset) {

        if (tensorDataOffset < 0) {

            throw new IllegalArgumentException(
                    "tensorDataOffset < 0");
        }

        return Math.addExact(
                tensorDataOffset,
                offset);
    }


    /**
     * Posición final exclusiva.
     */
    public long endOffset() {

        return Math.addExact(
                offset,
                byteSize);
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String description() {

        return name
                + " "
                + type
                + " "
                + Arrays.toString(shape)
                + " "
                + byteSize
                + " bytes"
                + " offset="
                + offset
                + " layer="
                + layerIndex
                + " @"
                + location;
    }


    @Override
    public String toString() {

        return "KAIGGUFTensor{" +
                "name='" + name + '\'' +
                ", type=" + type +
                ", shape=" +
                Arrays.toString(shape) +
                ", byteSize=" + byteSize +
                ", offset=" + offset +
                ", layerIndex=" + layerIndex +
                ", location=" + location +
                '}';
    }
}