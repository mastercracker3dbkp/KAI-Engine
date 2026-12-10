package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * V6.32.0 - certificación física del producto mixto Q4_0 x Q8_0.
 *
 * Esta ruta representa un paso más cercano a los kernels cuantizados de
 * ggml/llama.cpp: los pesos permanecen en Q4_0 y la activación F32 se cuantiza
 * una sola vez a Q8_0 antes de reutilizarse contra todas las filas.
 *
 * El probe construye una activación exactamente representable en Q8_0 y una
 * referencia packed independiente del router. No expande la matriz Q4_0 a F32.
 */
public final class KAITensorQ4_0Q8_0MatVecProbe {

    private static final int ROWS = 64;
    private static final int COLS = 128;
    private static final int Q4_BLOCK_ELEMENTS = 32;
    private static final int Q4_BLOCK_BYTES = 18;
    private static final int Q8_BLOCK_BYTES = 34;

    private final PhoenixGpuCompute compute;

    public KAITensorQ4_0Q8_0MatVecProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        byte[] matrixQ4 = buildMatrix();
        ActivationFixture activation = buildActivation();

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAITensorExecutionRouter.MixedQuantizedMatVecExecutionResult execution =
                router.executeQ4_0Q8_0MatVec(
                        matrixQ4,
                        ROWS,
                        COLS,
                        activation.f32());

        float[] expected = referencePackedMatVec(
                matrixQ4,
                ROWS,
                COLS,
                activation.q8());
        float[] actual = execution.output();

        int mismatchCount = 0;
        int firstMismatch = -1;
        float maxAbsError = 0.0f;

        for (int i = 0; i < ROWS; i++) {
            float error = Math.abs(expected[i] - actual[i]);
            maxAbsError = Math.max(maxAbsError, error);
            if (Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i])) {
                mismatchCount++;
                if (firstMismatch < 0) {
                    firstMismatch = i;
                }
            }
        }

        long f32MatrixEquivalentBytes = Math.multiplyExact(
                Math.multiplyExact((long) ROWS, COLS),
                Float.BYTES);
        long f32VectorBytes = Math.multiplyExact((long) COLS, Float.BYTES);
        long expectedQ8Bytes = Math.multiplyExact((long) COLS / 32L, 34L);

        double weightCompressionRatio =
                (double) f32MatrixEquivalentBytes / matrixQ4.length;
        double activationCompressionRatio =
                (double) f32VectorBytes / expectedQ8Bytes;

        boolean certified = execution.matrixType() == KAITensorType.Q4_0
                && execution.activationType() == KAITensorType.Q8_0
                && execution.activationQuantizedOnce()
                && execution.packedDotProduct()
                && execution.rows() == ROWS
                && execution.cols() == COLS
                && execution.matrixBytes() == matrixQ4.length
                && execution.vectorF32Bytes() == f32VectorBytes
                && execution.vectorQuantizedBytes() == expectedQ8Bytes
                && execution.outputBytes() == (long) ROWS * Float.BYTES
                && mismatchCount == 0
                && firstMismatch == -1
                && maxAbsError == 0.0f;

        String detail = certified
                ? "Q4_0 x Q8_0 MATVEC certified; one-time Q8_0 activation quantization and packed integer dot-product"
                : "Q4_0 x Q8_0 MATVEC physical execution mismatch";

        return new Result(
                certified,
                execution.decision().mode(),
                execution.decision().gpuGeneralEligible(),
                execution.decision().cpuFallbackRequired(),
                execution.decision().mode() == KAITensorExecutionMode.CPU_FALLBACK,
                execution.activationQuantizedOnce(),
                execution.packedDotProduct(),
                ROWS,
                COLS,
                matrixQ4.length,
                f32MatrixEquivalentBytes,
                weightCompressionRatio,
                f32VectorBytes,
                expectedQ8Bytes,
                activationCompressionRatio,
                execution.outputBytes(),
                mismatchCount,
                firstMismatch,
                maxAbsError,
                execution.elapsedNanos(),
                detail);
    }

    private static byte[] buildMatrix() {
        int blocksPerRow = COLS / Q4_BLOCK_ELEMENTS;
        byte[] data = new byte[Math.multiplyExact(ROWS * blocksPerRow, Q4_BLOCK_BYTES)];

        for (int row = 0; row < ROWS; row++) {
            for (int block = 0; block < blocksPerRow; block++) {
                int offset = (row * blocksPerRow + block) * Q4_BLOCK_BYTES;

                float scale = 0.0625f * (1 + ((row + block) & 3));
                short h = Float.floatToFloat16(scale);
                data[offset] = (byte) (h & 0xff);
                data[offset + 1] = (byte) ((h >>> 8) & 0xff);

                for (int i = 0; i < 16; i++) {
                    int lowSigned = ((row * 3 + block * 5 + i * 7) & 15) - 8;
                    int highSigned = ((row * 11 + block * 3 + i * 5 + 1) & 15) - 8;
                    data[offset + 2 + i] = (byte) (
                            (lowSigned + 8) | ((highSigned + 8) << 4));
                }
            }
        }

        return data;
    }

    /**
     * Construye una activación F32 cuya representación Q8_0 esperada es exacta.
     * Cada bloque contiene +127 y -127 para fijar la escala d sin ambigüedad.
     */
    private static ActivationFixture buildActivation() {
        int blocks = COLS / 32;
        float[] f32 = new float[COLS];
        byte[] q8 = new byte[blocks * Q8_BLOCK_BYTES];

        for (int block = 0; block < blocks; block++) {
            float scale = 0.0078125f * (block + 1); // 1/128, 2/128, ...
            short h = Float.floatToFloat16(scale);
            int byteOffset = block * Q8_BLOCK_BYTES;
            q8[byteOffset] = (byte) (h & 0xff);
            q8[byteOffset + 1] = (byte) ((h >>> 8) & 0xff);

            for (int i = 0; i < 32; i++) {
                int q;
                if (i == 0) {
                    q = 127;
                } else if (i == 1) {
                    q = -127;
                } else {
                    q = ((block * 29 + i * 17 + 5) % 253) - 126;
                }
                q8[byteOffset + 2 + i] = (byte) q;
                f32[block * 32 + i] = scale * q;
            }
        }

        return new ActivationFixture(f32, q8);
    }

    /**
     * Referencia independiente del router: decodifica ambos layouts y efectúa
     * el dot packed mediante suma entera + producto de escalas por bloque.
     */
    private static float[] referencePackedMatVec(
            byte[] matrixQ4,
            int rows,
            int cols,
            byte[] vectorQ8) {

        int blocksPerRow = cols / 32;
        int q4RowBytes = blocksPerRow * 18;
        float[] output = new float[rows];

        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            int rowOffset = row * q4RowBytes;

            for (int block = 0; block < blocksPerRow; block++) {
                int q4Offset = rowOffset + block * 18;
                int q8Offset = block * 34;

                int q4lo = matrixQ4[q4Offset] & 0xff;
                int q4hi = matrixQ4[q4Offset + 1] & 0xff;
                float d4 = Float.float16ToFloat((short) (q4lo | (q4hi << 8)));

                int q8lo = vectorQ8[q8Offset] & 0xff;
                int q8hi = vectorQ8[q8Offset + 1] & 0xff;
                float d8 = Float.float16ToFloat((short) (q8lo | (q8hi << 8)));

                int integerDot = 0;
                for (int i = 0; i < 16; i++) {
                    int packed = matrixQ4[q4Offset + 2 + i] & 0xff;
                    int q40 = (packed & 0x0f) - 8;
                    int q41 = ((packed >>> 4) & 0x0f) - 8;
                    int q80 = vectorQ8[q8Offset + 2 + i];
                    int q81 = vectorQ8[q8Offset + 2 + 16 + i];
                    integerDot += q40 * q80;
                    integerDot += q41 * q81;
                }

                sum += (d4 * d8) * integerDot;
            }

            output[row] = sum;
        }

        return output;
    }

    private record ActivationFixture(float[] f32, byte[] q8) {
        private ActivationFixture {
            f32 = f32.clone();
            q8 = q8.clone();
        }

        @Override
        public float[] f32() {
            return f32.clone();
        }

        @Override
        public byte[] q8() {
            return q8.clone();
        }
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            boolean gpuKernelEligible,
            boolean cpuFallbackRequired,
            boolean cpuFallbackExecuted,
            boolean activationQuantizedOnce,
            boolean packedDotProduct,
            int rows,
            int cols,
            long matrixQ4Bytes,
            long matrixF32EquivalentBytes,
            double weightCompressionRatio,
            long vectorF32Bytes,
            long vectorQ8Bytes,
            double activationCompressionRatio,
            long outputBytes,
            int mismatchCount,
            int firstMismatch,
            float maxAbsError,
            long elapsedNanos,
            String detail) {

        public Result {
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(detail, "detail");
        }
    }
}
