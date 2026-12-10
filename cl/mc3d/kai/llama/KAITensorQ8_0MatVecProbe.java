package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * V6.32.0 - certificación física Q8_0 MATVEC.
 *
 * Verifica que KAI puede consumir directamente una matriz GGUF Q8_0 y
 * ejecutar y=M*x dequantizando cada bloque de 32 valores al vuelo.
 *
 * Q8_0 es especialmente relevante como formato intermedio/activación en
 * kernels cuantizados estilo ggml/llama.cpp, por lo que esta iteración deja
 * certificado el layout físico y el dot-product CPU portable antes de
 * habilitar cualquier kernel GPU futuro.
 */
public final class KAITensorQ8_0MatVecProbe {

    private static final int ROWS = 64;
    private static final int COLS = 128;
    private static final int BLOCK_ELEMENTS = 32;
    private static final int BLOCK_BYTES = 34;

    private final PhoenixGpuCompute compute;

    public KAITensorQ8_0MatVecProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        byte[] matrix = buildMatrix();
        float[] vector = buildVector();

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAITensorExecutionRouter.QuantizedMatVecExecutionResult execution =
                router.executeQ8_0MatVec(matrix, ROWS, COLS, vector);

        float[] expected = referenceMatVec(matrix, ROWS, COLS, vector);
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

        long f32EquivalentBytes = Math.multiplyExact(
                Math.multiplyExact((long) ROWS, COLS),
                Float.BYTES);

        double compressionRatio = (double) f32EquivalentBytes / matrix.length;

        boolean certified = execution.dequantizeOnTheFly()
                && execution.matrixType() == KAITensorType.Q8_0
                && execution.rows() == ROWS
                && execution.cols() == COLS
                && execution.matrixBytes() == matrix.length
                && execution.vectorBytes() == (long) COLS * Float.BYTES
                && execution.outputBytes() == (long) ROWS * Float.BYTES
                && mismatchCount == 0
                && firstMismatch == -1
                && maxAbsError == 0.0f;

        String detail = certified
                ? "Q8_0 MATVEC physical execution certified; direct GGUF int8 block decode, no full F32 matrix expansion"
                : "Q8_0 MATVEC physical execution mismatch";

        return new Result(
                certified,
                execution.decision().mode(),
                execution.decision().gpuGeneralEligible(),
                execution.decision().cpuFallbackRequired(),
                execution.decision().mode() == KAITensorExecutionMode.CPU_FALLBACK,
                execution.dequantizeOnTheFly(),
                ROWS,
                COLS,
                matrix.length,
                f32EquivalentBytes,
                compressionRatio,
                execution.vectorBytes(),
                execution.outputBytes(),
                mismatchCount,
                firstMismatch,
                maxAbsError,
                execution.elapsedNanos(),
                detail);
    }

    private static byte[] buildMatrix() {
        int blocksPerRow = COLS / BLOCK_ELEMENTS;
        byte[] data = new byte[Math.multiplyExact(ROWS * (COLS / BLOCK_ELEMENTS), BLOCK_BYTES)];

        for (int row = 0; row < ROWS; row++) {
            for (int block = 0; block < blocksPerRow; block++) {
                int offset = (row * blocksPerRow + block) * BLOCK_BYTES;

                // Escalas exactamente representables en fp16.
                float scale = 0.015625f * (1 + ((row + block) & 7));
                short h = Float.floatToFloat16(scale);
                data[offset] = (byte) (h & 0xff);
                data[offset + 1] = (byte) ((h >>> 8) & 0xff);

                for (int i = 0; i < BLOCK_ELEMENTS; i++) {
                    int q = ((row * 13 + block * 17 + i * 19 + 7) & 0xff) - 128;
                    data[offset + 2 + i] = (byte) q;
                }
            }
        }

        return data;
    }

    private static float[] buildVector() {
        float[] vector = new float[COLS];
        for (int col = 0; col < COLS; col++) {
            vector[col] = ((col % 23) - 11) * 0.015625f;
        }
        return vector;
    }

    /**
     * Referencia independiente del decoder Q8_0 embebido en el router para evitar autocertificación.
     */
    private static float[] referenceMatVec(
            byte[] matrix,
            int rows,
            int cols,
            float[] vector) {

        int blocksPerRow = cols / 32;
        int rowBytes = blocksPerRow * 34;
        float[] output = new float[rows];

        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            int rowOffset = row * rowBytes;

            for (int block = 0; block < blocksPerRow; block++) {
                int blockOffset = rowOffset + block * 34;
                int lo = matrix[blockOffset] & 0xff;
                int hi = matrix[blockOffset + 1] & 0xff;
                float d = Float.float16ToFloat((short) (lo | (hi << 8)));
                int colBase = block * 32;

                for (int i = 0; i < 32; i++) {
                    int q = matrix[blockOffset + 2 + i];
                    sum += (d * q) * vector[colBase + i];
                }
            }

            output[row] = sum;
        }

        return output;
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            boolean gpuGeneralEligible,
            boolean cpuFallbackRequired,
            boolean cpuFallbackExecuted,
            boolean dequantizeOnTheFly,
            int rows,
            int cols,
            long matrixBytes,
            long f32EquivalentBytes,
            double compressionRatio,
            long vectorBytes,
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
