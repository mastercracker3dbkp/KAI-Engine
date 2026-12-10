package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Decoder físico del formato GGML/GGUF Q4_0.
 *
 * Layout por bloque de 32 valores:
 *
 *   fp16 d        : 2 bytes little-endian
 *   uint8 qs[16]  : 16 bytes
 *
 * Cada byte de qs contiene dos cuantizados:
 *   low nibble  -> elemento i      (0..15)
 *   high nibble -> elemento i + 16 (16..31)
 *
 * El valor dequantizado es:
 *
 *   x = d * (q - 8)
 *
 * Esta clase trabaja directamente sobre los bytes GGUF; no expande un tensor
 * completo a F32 salvo cuando el llamador lo solicita explícitamente.
 */
public final class KAIQ4_0Codec {

    public static final int BLOCK_ELEMENTS = 32;
    public static final int BLOCK_BYTES = 18;
    public static final int QUANT_BYTES = 16;

    private KAIQ4_0Codec() {
    }

    public static long rowBytes(int cols) {
        validateCols(cols);
        return Math.multiplyExact((long) cols / BLOCK_ELEMENTS, BLOCK_BYTES);
    }

    public static long matrixBytes(int rows, int cols) {
        if (rows <= 0) {
            throw new IllegalArgumentException("rows must be > 0");
        }
        return Math.multiplyExact((long) rows, rowBytes(cols));
    }

    /** Lee el scale fp16 del bloque. */
    public static float scale(byte[] data, int blockOffset) {
        Objects.requireNonNull(data, "data");
        requireBlock(data, blockOffset);

        int lo = data[blockOffset] & 0xff;
        int hi = data[blockOffset + 1] & 0xff;
        short halfBits = (short) (lo | (hi << 8));
        return Float.float16ToFloat(halfBits);
    }

    /**
     * Retorna el entero Q4_0 lógico en rango [-8, 7].
     */
    public static int quantizedValue(byte[] data, int blockOffset, int elementInBlock) {
        Objects.requireNonNull(data, "data");
        requireBlock(data, blockOffset);
        if (elementInBlock < 0 || elementInBlock >= BLOCK_ELEMENTS) {
            throw new IndexOutOfBoundsException("elementInBlock=" + elementInBlock);
        }

        int pairIndex = elementInBlock & 15;
        int packed = data[blockOffset + 2 + pairIndex] & 0xff;
        int nibble = elementInBlock < 16
                ? (packed & 0x0f)
                : ((packed >>> 4) & 0x0f);
        return nibble - 8;
    }

    public static float value(byte[] data, int blockOffset, int elementInBlock) {
        return scale(data, blockOffset)
                * quantizedValue(data, blockOffset, elementInBlock);
    }

    /**
     * Producto punto de un bloque Q4_0 con 32 valores F32 del vector.
     * Dequantiza en registros/escalares y no crea un bloque F32 temporal.
     */
    public static float dotBlock(
            byte[] data,
            int blockOffset,
            float[] vector,
            int vectorOffset) {

        Objects.requireNonNull(vector, "vector");
        requireBlock(data, blockOffset);
        if (vectorOffset < 0 || vectorOffset + BLOCK_ELEMENTS > vector.length) {
            throw new IndexOutOfBoundsException("vector block does not fit");
        }

        float d = scale(data, blockOffset);
        float sum = 0.0f;
        for (int i = 0; i < 16; i++) {
            int packed = data[blockOffset + 2 + i] & 0xff;
            int q0 = (packed & 0x0f) - 8;
            int q1 = ((packed >>> 4) & 0x0f) - 8;
            sum += (d * q0) * vector[vectorOffset + i];
            sum += (d * q1) * vector[vectorOffset + 16 + i];
        }
        return sum;
    }

    public static void dequantizeBlock(
            byte[] data,
            int blockOffset,
            float[] destination,
            int destinationOffset) {

        Objects.requireNonNull(destination, "destination");
        if (destinationOffset < 0
                || destinationOffset + BLOCK_ELEMENTS > destination.length) {
            throw new IndexOutOfBoundsException("destination block does not fit");
        }

        float d = scale(data, blockOffset);
        for (int i = 0; i < 16; i++) {
            int packed = data[blockOffset + 2 + i] & 0xff;
            destination[destinationOffset + i] = d * ((packed & 0x0f) - 8);
            destination[destinationOffset + 16 + i] = d * (((packed >>> 4) & 0x0f) - 8);
        }
    }

    public static void dequantizeRow(
            byte[] data,
            int rowOffset,
            int cols,
            float[] destination,
            int destinationOffset) {

        Objects.requireNonNull(data, "data");
        Objects.requireNonNull(destination, "destination");
        validateCols(cols);

        long required = rowBytes(cols);
        if (rowOffset < 0 || (long) rowOffset + required > data.length) {
            throw new IndexOutOfBoundsException("Q4_0 row does not fit in source");
        }
        if (destinationOffset < 0 || destinationOffset + cols > destination.length) {
            throw new IndexOutOfBoundsException("dequantized row does not fit in destination");
        }

        int blocks = cols / BLOCK_ELEMENTS;
        for (int block = 0; block < blocks; block++) {
            dequantizeBlock(
                    data,
                    rowOffset + block * BLOCK_BYTES,
                    destination,
                    destinationOffset + block * BLOCK_ELEMENTS);
        }
    }

    private static void validateCols(int cols) {
        if (cols <= 0 || cols % BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException(
                    "Q4_0 cols must be > 0 and aligned to 32: " + cols);
        }
    }

    private static void requireBlock(byte[] data, int blockOffset) {
        if (blockOffset < 0 || blockOffset + BLOCK_BYTES > data.length) {
            throw new IndexOutOfBoundsException("Q4_0 block does not fit in source");
        }
    }
}
