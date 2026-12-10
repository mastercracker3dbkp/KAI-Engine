package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.Arrays;
import java.util.Objects;

/** V6.32.0 equivalence probe for the allocation-free interactive decode block. */
public final class KAIDecodeWorkspaceProbe {

    private final PhoenixGpuCompute compute;

    public KAIDecodeWorkspaceProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        final int embd = 32;
        final int heads = 4;
        final int kvHeads = 2;
        final int headDim = embd / heads;
        final int kv = kvHeads * headDim;
        final int ffn = 64;
        final int positions = 3;
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAILlamaTransformerBlockWeights weights = weights(embd, heads, kvHeads, ffn);
        KAILlamaTransformerBlock legacy = new KAILlamaTransformerBlock(router);
        KAILlamaTransformerBlock reusable = new KAILlamaTransformerBlock(router);
        KAILlamaBlockKVCache legacyCache = new KAILlamaBlockKVCache(positions + 1, kvHeads, headDim);
        KAILlamaBlockKVCache reusableCache = new KAILlamaBlockKVCache(positions + 1, kvHeads, headDim);
        KAIDecodeWorkspace workspace = new KAIDecodeWorkspace();
        workspace.ensure(embd, kv, ffn, 17, positions + 1);

        float maxError = 0.0f;
        int mismatches = 0;
        long start = System.nanoTime();
        for (int position = 0; position < positions; position++) {
            float[] input = vector(embd, 0.11f + position * 0.03f);
            float[] expected = legacy.forward(input, position, weights, legacyCache).outputInternal();
            workspace.ensure(embd, kv, ffn, 17, positions + 1);
            workspace.beginToken();
            float[] actual = new float[embd];
            reusable.forwardReusable(input, actual, position, weights, reusableCache, workspace);
            for (int i = 0; i < embd; i++) {
                float error = Math.abs(expected[i] - actual[i]);
                maxError = Math.max(maxError, error);
                if (Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i])) {
                    mismatches++;
                }
            }
        }
        KAIDecodeWorkspace.Snapshot snapshot = workspace.snapshot();
        boolean certified = mismatches == 0
                && maxError == 0.0f
                && legacyCache.usedPositions() == reusableCache.usedPositions()
                && snapshot.reuseHits() >= 2
                && snapshot.kernelProfile().calls() == 21;
        // Three tokens x seven projections in one Transformer block.
        return new Result(
                certified,
                mismatches,
                maxError,
                snapshot.ensureCalls(),
                snapshot.reuseHits(),
                snapshot.allocations(),
                snapshot.retainedBytes(),
                snapshot.kernelProfile().calls(),
                System.nanoTime() - start);
    }

    private static KAILlamaTransformerBlockWeights weights(
            int embd, int heads, int kvHeads, int ffn) {
        int kv = kvHeads * (embd / heads);
        float[] one = new float[embd];
        Arrays.fill(one, 1.0f);
        return new KAILlamaTransformerBlockWeights(
                0, embd, heads, kvHeads, embd / heads, 1.0e-5f, 10000.0f,
                one,
                matrix("q", embd, embd, 0.013f),
                matrix("k", kv, embd, 0.017f),
                matrix("v", kv, embd, 0.019f),
                vector(embd, 0.051f), vector(kv, 0.061f), vector(kv, 0.071f), true,
                matrix("o", embd, embd, 0.023f),
                one,
                matrix("gate", ffn, embd, 0.029f),
                matrix("up", ffn, embd, 0.031f),
                matrix("down", embd, ffn, 0.037f));
    }

    private static KAILlamaWeightMatrix matrix(String name, int rows, int cols, float seed) {
        float[] values = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                values[r * cols + c] = (float) Math.sin((r + 1) * seed + (c + 1) * 0.007d) * 0.08f;
            }
        }
        return KAILlamaWeightMatrix.f32(name, rows, cols, values);
    }

    private static float[] vector(int length, float seed) {
        float[] out = new float[length];
        for (int i = 0; i < length; i++) {
            out[i] = (float) Math.cos(seed + i * 0.041d) * 0.4f;
        }
        return out;
    }

    public record Result(
            boolean certified,
            int mismatches,
            float maxAbsError,
            long ensureCalls,
            long reuseHits,
            long allocations,
            long retainedBytes,
            long lastTokenKernelCalls,
            long elapsedNanos) { }
}
