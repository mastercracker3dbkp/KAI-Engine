package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * Certificación V6.32.0 de una primitiva física directamente útil para LLM:
 *
 *     y = M*x
 *
 * con M F32 row-major [64][128], x F32[128] e y F32[64].
 *
 * Los datos de prueba usan enteros exactamente representables en F32 para que
 * el resultado esperado pueda compararse bit a bit. En la JVM stock actual el
 * router debe seleccionar CPU_FALLBACK; si Phoenix publica compute general +
 * storage buffers en otra plataforma/JVM, el mismo contrato puede ejecutar por
 * PhoenixGpuCompute sin cambiar esta prueba.
 */
public final class KAITensorF32MatVecProbe {

    private static final int ROWS = 64;
    private static final int COLS = 128;

    private final KAITensorExecutionRouter router;

    public KAITensorF32MatVecProbe(PhoenixGpuCompute compute) {
        this.router = new KAITensorExecutionRouter(
                Objects.requireNonNull(compute, "compute"));
    }

    public Result certify() {
        float[] matrix = new float[ROWS * COLS];
        float[] vector = new float[COLS];
        float[] expected = new float[ROWS];

        for (int col = 0; col < COLS; col++) {
            vector[col] = (col % 3) - 1; // -1, 0, 1
        }

        for (int row = 0; row < ROWS; row++) {
            int base = row * COLS;
            int exactSum = 0;
            for (int col = 0; col < COLS; col++) {
                int m = ((row * 3 + col * 5) % 5) - 2; // -2..2
                int x = (col % 3) - 1;
                matrix[base + col] = m;
                exactSum += m * x;
            }
            expected[row] = exactSum;
        }

        KAITensorExecutionRouter.MatVecExecutionResult execution =
                router.executeF32MatVec(matrix, ROWS, COLS, vector);

        float[] actual = execution.output();
        int mismatchCount = 0;
        int firstMismatch = -1;
        float maxAbsError = 0.0f;

        for (int row = 0; row < ROWS; row++) {
            float error = Math.abs(expected[row] - actual[row]);
            if (error > maxAbsError) {
                maxAbsError = error;
            }
            if (Float.floatToIntBits(expected[row])
                    != Float.floatToIntBits(actual[row])) {
                mismatchCount++;
                if (firstMismatch < 0) {
                    firstMismatch = row;
                }
            }
        }

        boolean certified = mismatchCount == 0
                && actual.length == ROWS
                && execution.matrixBytes() == (long) ROWS * COLS * Float.BYTES
                && execution.vectorBytes() == (long) COLS * Float.BYTES
                && execution.outputBytes() == (long) ROWS * Float.BYTES;

        return new Result(
                certified,
                execution.decision().mode(),
                execution.decision().gpuGeneralEligible(),
                execution.decision().cpuFallbackRequired(),
                execution.decision().mode() == KAITensorExecutionMode.CPU_FALLBACK,
                ROWS,
                COLS,
                execution.matrixBytes(),
                execution.vectorBytes(),
                execution.outputBytes(),
                mismatchCount,
                firstMismatch,
                maxAbsError,
                execution.elapsedNanos(),
                execution.decision().detail());
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            boolean gpuGeneralEligible,
            boolean cpuFallbackRequired,
            boolean cpuFallbackExecuted,
            int rows,
            int cols,
            long matrixBytes,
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
