package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * V6.32.0 - certificación física Q4_0 MATVEC.
 *
 * Verifica que KAI puede consumir directamente una matriz GGUF Q4_0 y
 * ejecutar y=M*x sin expandir previamente toda la matriz a F32.
 *
 * En una JVM donde Phoenix no publica general-compute/SSBO, la ejecución
 * física ocurre por CPU_FALLBACK. El router conserva un único camino futuro
 * GPU: PhoenixGpuCompute.
 */
public final class KAITensorQ4_0MatVecProbe {

    private static final int ROWS = 64;
    private static final int COLS = 128;

    private final PhoenixGpuCompute compute;

    public KAITensorQ4_0MatVecProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        byte[] matrix = buildMatrix();
        float[] vector = buildVector();

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAITensorExecutionRouter.QuantizedMatVecExecutionResult execution =
                router.executeQ4_0MatVec(matrix, ROWS, COLS, vector);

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
                && execution.matrixType() == KAITensorType.Q4_0
                && execution.rows() == ROWS
                && execution.cols() == COLS
                && execution.matrixBytes() == matrix.length
                && execution.vectorBytes() == (long) COLS * Float.BYTES
                && execution.outputBytes() == (long) ROWS * Float.BYTES
                && mismatchCount == 0
                && firstMismatch == -1
                && maxAbsError == 0.0f;

        String detail = certified
                ? "Q4_0 MATVEC physical execution certified; direct GGUF block decode, no full F32 matrix expansion"
                : "Q4_0 MATVEC physical execution mismatch";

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
        int blocksPerRow = COLS / KAIQ4_0Codec.BLOCK_ELEMENTS;
        byte[] data = new byte[Math.toIntExact(KAIQ4_0Codec.matrixBytes(ROWS, COLS))];

        for (int row = 0; row < ROWS; row++) {
            for (int block = 0; block < blocksPerRow; block++) {
                int offset = (row * blocksPerRow + block) * KAIQ4_0Codec.BLOCK_BYTES;

                // Escalas exactamente representables en fp16.
                float scale = 0.0625f * (1 + ((row + block) & 3));
                short h = Float.floatToFloat16(scale);
                data[offset] = (byte) (h & 0xff);
                data[offset + 1] = (byte) ((h >>> 8) & 0xff);

                for (int i = 0; i < 16; i++) {
                    int lowSigned = ((row * 3 + block * 5 + i * 7) & 15) - 8;
                    int highSigned = ((row * 11 + block * 3 + i * 5 + 1) & 15) - 8;
                    int lowNibble = lowSigned + 8;
                    int highNibble = highSigned + 8;
                    data[offset + 2 + i] = (byte) (lowNibble | (highNibble << 4));
                }
            }
        }

        return data;
    }

    private static float[] buildVector() {
        float[] vector = new float[COLS];
        for (int col = 0; col < COLS; col++) {
            vector[col] = ((col % 17) - 8) * 0.03125f;
        }
        return vector;
    }

    /**
     * Referencia deliberadamente independiente de KAIQ4_0Codec para que el
     * probe compruebe el decoder de producción y no se compare consigo mismo.
     */
    private static float[] referenceMatVec(
            byte[] matrix,
            int rows,
            int cols,
            float[] vector) {

        int blocksPerRow = cols / 32;
        int rowBytes = blocksPerRow * 18;
        float[] output = new float[rows];

        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            int rowOffset = row * rowBytes;

            for (int block = 0; block < blocksPerRow; block++) {
                int blockOffset = rowOffset + block * 18;
                int lo = matrix[blockOffset] & 0xff;
                int hi = matrix[blockOffset + 1] & 0xff;
                float d = Float.float16ToFloat((short) (lo | (hi << 8)));
                int colBase = block * 32;

                for (int i = 0; i < 16; i++) {
                    int packed = matrix[blockOffset + 2 + i] & 0xff;
                    int q0 = (packed & 0x0f) - 8;
                    int q1 = ((packed >>> 4) & 0x0f) - 8;
                    sum += (d * q0) * vector[colBase + i];
                    sum += (d * q1) * vector[colBase + 16 + i];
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
