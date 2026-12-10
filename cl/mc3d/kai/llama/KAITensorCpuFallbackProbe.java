package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * Certificación V6.32.0 del fallback físico KAI para compute general.
 *
 * Usa exactamente la operación contractual de V6.4-V6.6:
 * C[i] = A[i] + B[i], 256 elementos F32.
 *
 * En una JVM donde Phoenix no publique compute general/SSBO, la operación
 * debe ejecutarse realmente en CPU y producir el resultado exacto. Si en el
 * futuro Phoenix publica esas capacidades, el mismo router seleccionará la
 * ruta PhoenixGpuCompute sin cambiar KAI.
 */
public final class KAITensorCpuFallbackProbe {

    private static final int ELEMENTS = 256;

    private final KAITensorExecutionRouter router;

    public KAITensorCpuFallbackProbe(PhoenixGpuCompute compute) {
        this.router = new KAITensorExecutionRouter(
                Objects.requireNonNull(compute, "compute"));
    }

    public Result certify() {
        float[] a = new float[ELEMENTS];
        float[] b = new float[ELEMENTS];
        float[] expected = new float[ELEMENTS];

        for (int i = 0; i < ELEMENTS; i++) {
            a[i] = 0.25f * i;
            b[i] = 1.0f + 0.5f * i;
            expected[i] = a[i] + b[i];
        }

        KAITensorExecutionRouter.ExecutionResult execution =
                router.executeF32VectorAdd(a, b);

        float[] actual = execution.output();
        int mismatchCount = 0;
        int firstMismatch = -1;
        float maxAbsError = 0.0f;

        for (int i = 0; i < expected.length; i++) {
            float error = Math.abs(expected[i] - actual[i]);
            if (error > maxAbsError) {
                maxAbsError = error;
            }
            if (Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i])) {
                mismatchCount++;
                if (firstMismatch < 0) {
                    firstMismatch = i;
                }
            }
        }

        KAITensorExecutionRouter.Decision decision = execution.decision();
        boolean currentStockFallback = decision.mode() == KAITensorExecutionMode.CPU_FALLBACK;
        boolean outputExact = mismatchCount == 0 && maxAbsError == 0.0f;
        boolean certified = outputExact
                && execution.tensorType() == KAITensorType.F32
                && execution.elements() == ELEMENTS
                && execution.bytesPerTensor() == ELEMENTS * 4L
                && (!decision.cpuFallbackRequired() || currentStockFallback);

        String detail = certified
                ? (currentStockFallback
                        ? "KAI F32 vector add physically executed and verified on CPU fallback"
                        : "KAI F32 vector add physically executed and verified through Phoenix general GPU compute")
                : "KAI F32 vector add execution verification failed";

        return new Result(
                certified,
                decision.mode(),
                decision.gpuGeneralEligible(),
                decision.cpuFallbackRequired(),
                currentStockFallback,
                execution.elements(),
                execution.bytesPerTensor(),
                mismatchCount,
                firstMismatch,
                maxAbsError,
                execution.elapsedNanos(),
                detail);
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            boolean gpuGeneralEligible,
            boolean cpuFallbackRequired,
            boolean cpuFallbackExecuted,
            int elements,
            long bytesPerTensor,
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
