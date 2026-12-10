package cl.mc3d.kai.llama;

import java.util.HashMap;
import java.util.Map;

/**
 * Tipo físico de un tensor KAI/GGUF.
 *
 * Mapea directamente los IDs de:
 *
 *     enum ggml_type
 *
 * utilizados por GGUF / ggml / llama.cpp.
 *
 * IMPORTANTE:
 *
 * No cambiar los IDs.
 * Son parte del formato GGUF.
 */
public enum KAITensorType {

    // =========================================================
    // FLOATING POINT
    // =========================================================

    F32(
            0,
            false,
            1,
            4),

    F16(
            1,
            false,
            1,
            2),


    // =========================================================
    // CLASSIC QUANTIZATION
    // =========================================================

    Q4_0(
            2,
            true,
            32,
            18),

    Q4_1(
            3,
            true,
            32,
            20),

    /*
     * IDs 4 y 5 fueron Q4_2 / Q4_3.
     * Ya no son soportados por GGUF.
     */

    Q5_0(
            6,
            true,
            32,
            22),

    Q5_1(
            7,
            true,
            32,
            24),

    Q8_0(
            8,
            true,
            32,
            34),

    Q8_1(
            9,
            true,
            32,
            36),


    // =========================================================
    // K-QUANTS
    //
    // QK_K = 256
    // =========================================================

    Q2_K(
            10,
            true,
            256,
            84),

    Q3_K(
            11,
            true,
            256,
            110),

    Q4_K(
            12,
            true,
            256,
            144),

    Q5_K(
            13,
            true,
            256,
            176),

    Q6_K(
            14,
            true,
            256,
            210),

    Q8_K(
            15,
            true,
            256,
            292),


    // =========================================================
    // IQ QUANTIZATION
    // =========================================================

    IQ2_XXS(
            16,
            true,
            256,
            -1),

    IQ2_XS(
            17,
            true,
            256,
            -1),

    IQ3_XXS(
            18,
            true,
            256,
            -1),

    IQ1_S(
            19,
            true,
            256,
            -1),

    IQ4_NL(
            20,
            true,
            32,
            18),

    IQ3_S(
            21,
            true,
            256,
            -1),

    IQ2_S(
            22,
            true,
            256,
            -1),

    IQ4_XS(
            23,
            true,
            256,
            136),


    // =========================================================
    // INTEGER TYPES
    // =========================================================

    I8(
            24,
            false,
            1,
            1),

    I16(
            25,
            false,
            1,
            2),

    I32(
            26,
            false,
            1,
            4),

    I64(
            27,
            false,
            1,
            8),


    // =========================================================
    // ADDITIONAL FLOATING POINT
    // =========================================================

    F64(
            28,
            false,
            1,
            8),

    IQ1_M(
            29,
            true,
            256,
            -1),

    BF16(
            30,
            false,
            1,
            2),


    /*
     * IDs 31, 32, 33 correspondieron a layouts internos
     * Q4_0 reorganizados y no deben tratarse como tipos
     * GGUF normales.
     */


    // =========================================================
    // TERNARY QUANTIZATION
    // =========================================================

    TQ1_0(
            34,
            true,
            256,
            -1),

    TQ2_0(
            35,
            true,
            256,
            -1),


    /*
     * IDs 36, 37 y 38 están reservados/no forman parte
     * del conjunto normal GGUF actualmente utilizado.
     */


    // =========================================================
    // MX FLOAT
    // =========================================================

    MXFP4(
            39,
            true,
            32,
            -1),


    // =========================================================
    // FALLBACK KAI
    // =========================================================

    UNKNOWN(
            -1,
            false,
            1,
            -1);


    // =========================================================
    // LOOKUP
    // =========================================================

    private static final Map<Integer, KAITensorType> BY_ID =
            new HashMap<>();

    static {

        for (KAITensorType type : values()) {

            if (type.ggmlId >= 0) {

                BY_ID.put(
                        type.ggmlId,
                        type);
            }
        }
    }


    // =========================================================
    // DATA
    // =========================================================

    /**
     * Valor almacenado en GGUF.
     */
    private final int ggmlId;

    /**
     * Indica si utiliza representación cuantizada.
     */
    private final boolean quantized;

    /**
     * Número de elementos representados por bloque.
     */
    private final int blockSize;

    /**
     * Tamaño físico del bloque cuando es fijo y conocido.
     *
     * -1:
     *
     * debe determinarlo el codec específico.
     */
    private final int blockBytes;


    KAITensorType(
            int ggmlId,
            boolean quantized,
            int blockSize,
            int blockBytes) {

        this.ggmlId =
                ggmlId;

        this.quantized =
                quantized;

        this.blockSize =
                blockSize;

        this.blockBytes =
                blockBytes;
    }


    // =========================================================
    // GGML
    // =========================================================

    public int ggmlId() {

        return ggmlId;
    }


    /**
     * Convierte directamente el uint32 type de GGUF
     * a un KAITensorType.
     */
    public static KAITensorType fromGGML(
            int ggmlId) {

        return BY_ID.getOrDefault(
                ggmlId,
                UNKNOWN);
    }


    // =========================================================
    // TYPE INFORMATION
    // =========================================================

    public boolean isQuantized() {

        return quantized;
    }

    public boolean isFloatingPoint() {

        return this == F32
                || this == F16
                || this == F64
                || this == BF16;
    }

    public boolean isInteger() {

        return this == I8
                || this == I16
                || this == I32
                || this == I64;
    }


    // =========================================================
    // BLOCK INFORMATION
    // =========================================================

    public int blockSize() {

        return blockSize;
    }

    public int blockBytes() {

        return blockBytes;
    }

    public boolean hasFixedBlockBytes() {

        return blockBytes > 0;
    }


    // =========================================================
    // SIZE
    // =========================================================

    /**
     * Calcula el tamaño físico cuando el formato tiene
     * blockBytes conocido.
     *
     * Para codecs cuyo tamaño todavía no hemos implementado,
     * lanza excepción.
     */
    public long byteSize(
            long elements) {

        if (elements < 0) {

            throw new IllegalArgumentException(
                    "elements < 0");
        }

        if (blockBytes <= 0) {

            throw new UnsupportedOperationException(
                    "Physical block size not implemented for "
                    + this);
        }

        if (elements % blockSize != 0) {

            throw new IllegalArgumentException(
                    "Element count "
                    + elements
                    + " is not aligned to block size "
                    + blockSize
                    + " for "
                    + this);
        }

        return Math.multiplyExact(
                elements / blockSize,
                blockBytes);
    }
}