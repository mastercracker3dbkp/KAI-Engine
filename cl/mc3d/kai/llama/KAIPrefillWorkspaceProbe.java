package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.Objects;

/** V6.32.0 certification of reusable prefill transpose/output/worker scratch. */
public final class KAIPrefillWorkspaceProbe {

    private final PhoenixGpuCompute compute;

    public KAIPrefillWorkspaceProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        final int rows = 256;
        final int cols = 1024;
        final int batch = 9;
        float[] weights = new float[rows * cols];
        float[][] vectors = new float[batch][cols];
        for (int i = 0; i < weights.length; i++) {
            weights[i] = (i % 17 - 8) * 0.01f;
        }
        for (int b = 0; b < batch; b++) {
            for (int col = 0; col < cols; col++) {
                vectors[b][col] = (b + 1) * (col % 13 - 6) * 0.001f;
            }
        }

        KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.f32(
                "prefill.workspace.probe", rows, cols, weights);
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAIPrefillWorkspace workspace = new KAIPrefillWorkspace();
        float maxAbsError = 0.0f;

        for (int pass = 0; pass < 3; pass++) {
            try (KAILlamaWeightMatrix.BatchProjectionResult projected =
                         matrix.matBatchMeasured(router, vectors, workspace)) {
                if (pass == 0) {
                    float[][] actual = projected.output();
                    for (int b = 0; b < batch; b++) {
                        float[] expected = matrix.matVec(router, vectors[b]);
                        for (int row = 0; row < rows; row++) {
                            maxAbsError = Math.max(
                                    maxAbsError,
                                    Math.abs(expected[row] - actual[b][row]));
                        }
                    }
                }
            }
        }

        KAIPrefillWorkspace.Snapshot snapshot = workspace.snapshot();
        boolean certified = maxAbsError == 0.0f
                && snapshot.transposeCalls() == 3
                && snapshot.transposeReuseHits() >= 2
                && snapshot.outputAcquires() == 3
                && snapshot.outputAllocations() == 1
                && snapshot.outputReuseHits() >= 2
                && snapshot.outputReleases() == 3
                && snapshot.pooledMatrices() == 1;

        return new Result(
                certified,
                maxAbsError,
                snapshot,
                certified
                        ? "Reusable prefill workspace preserves F32 projection results and reuses transpose/output buffers"
                        : "Reusable prefill workspace mismatch or reuse accounting failure");
    }

    public record Result(
            boolean certified,
            float maxAbsError,
            KAIPrefillWorkspace.Snapshot snapshot,
            String detail) {
        public Result {
            Objects.requireNonNull(snapshot, "snapshot");
            Objects.requireNonNull(detail, "detail");
        }
    }
}
