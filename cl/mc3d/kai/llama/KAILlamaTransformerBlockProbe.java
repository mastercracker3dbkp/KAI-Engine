package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.util.Objects;

/**
 * Certificación V6.32.0 del primer bloque Transformer Llama completo.
 *
 * Ejecuta dos posiciones consecutivas para demostrar que:
 * - el segundo token consume KV histórico + KV actual;
 * - GQA asigna múltiples Q heads a cada KV head;
 * - las probabilidades de atención suman 1;
 * - el resultado coincide con una referencia Java independiente.
 */
public final class KAILlamaTransformerBlockProbe {

    private static final float TOLERANCE = 2.0e-5f;

    private final PhoenixGpuCompute compute;

    public KAILlamaTransformerBlockProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        final int nEmbd = 32;
        final int nHead = 4;
        final int nHeadKv = 2;
        final int headDim = nEmbd / nHead;
        final int nFfn = 64;
        final int ropeDims = headDim;
        final float epsilon = 1.0e-5f;
        final float freqBase = 10000.0f;

        Fixture fixture = fixture(nEmbd, nHead, nHeadKv, nFfn, ropeDims,
                epsilon, freqBase);

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAILlamaTransformerBlock block = new KAILlamaTransformerBlock(router);
        KAILlamaBlockKVCache cache = new KAILlamaBlockKVCache(4, nHeadKv, headDim);
        ReferenceCache referenceCache = new ReferenceCache(4, nHeadKv, headDim);

        long start = System.nanoTime();

        KAILlamaTransformerBlock.Result actual0 = block.forward(
                fixture.input0(), 0, fixture.weights(), cache);
        float[] expected0 = referenceForward(
                fixture.input0(), 0, fixture, referenceCache);

        KAILlamaTransformerBlock.Result actual1 = block.forward(
                fixture.input1(), 1, fixture.weights(), cache);
        float[] expected1 = referenceForward(
                fixture.input1(), 1, fixture, referenceCache);

        long elapsed = System.nanoTime() - start;

        ErrorStats e0 = compare(actual0.output(), expected0);
        ErrorStats e1 = compare(actual1.output(), expected1);
        int mismatchCount = e0.mismatchCount() + e1.mismatchCount();
        int firstMismatch = e0.firstMismatch() >= 0
                ? e0.firstMismatch()
                : (e1.firstMismatch() >= 0 ? nEmbd + e1.firstMismatch() : -1);
        float maxAbsError = Math.max(e0.maxAbsError(), e1.maxAbsError());
        double attentionSumError = Math.max(
                actual0.maxProbabilitySumError(),
                actual1.maxProbabilitySumError());

        boolean finite = allFinite(actual0.output()) && allFinite(actual1.output());
        boolean certified = mismatchCount == 0
                && maxAbsError <= TOLERANCE
                && attentionSumError <= 1.0e-6
                && cache.usedPositions() == 2
                && referenceCache.used == 2
                && actual1.attentionPositions() == 2
                && finite;

        String detail = certified
                ? "First Llama Transformer block certified: weighted RMSNorm + Q/K/V + per-head RoPE + causal GQA attention + O residual + SwiGLU FFN residual"
                : "Transformer block mismatch: mismatches=" + mismatchCount
                + " maxAbsError=" + maxAbsError
                + " attentionSumError=" + attentionSumError
                + " cachePositions=" + cache.usedPositions();

        return new Result(
                certified,
                actual1.selectedMode(),
                nEmbd,
                nHead,
                nHeadKv,
                headDim,
                nFfn,
                2,
                cache.usedPositions(),
                mismatchCount,
                firstMismatch,
                maxAbsError,
                attentionSumError,
                checksum(actual1.output()),
                elapsed,
                detail);
    }

    private static Fixture fixture(
            int nEmbd,
            int nHead,
            int nHeadKv,
            int nFfn,
            int ropeDims,
            float epsilon,
            float freqBase) {

        int headDim = nEmbd / nHead;
        int qSize = nHead * headDim;
        int kvSize = nHeadKv * headDim;

        float[] attnNorm = vector(nEmbd, 1.0f, 0.025f, 0.37f);
        float[] ffnNorm = vector(nEmbd, 0.95f, 0.035f, 0.61f);
        float[] wq = matrix(qSize, nEmbd, 0.055f, 0.11f);
        float[] wk = matrix(kvSize, nEmbd, 0.050f, 0.23f);
        float[] wv = matrix(kvSize, nEmbd, 0.060f, 0.31f);
        float[] wo = matrix(nEmbd, qSize, 0.045f, 0.43f);
        float[] gate = matrix(nFfn, nEmbd, 0.052f, 0.53f);
        float[] up = matrix(nFfn, nEmbd, 0.048f, 0.67f);
        float[] down = matrix(nEmbd, nFfn, 0.038f, 0.79f);

        KAILlamaTransformerBlockWeights weights = new KAILlamaTransformerBlockWeights(
                0,
                nEmbd,
                nHead,
                nHeadKv,
                ropeDims,
                epsilon,
                freqBase,
                attnNorm,
                KAILlamaWeightMatrix.f32("blk.0.attn_q.weight", qSize, nEmbd, wq),
                KAILlamaWeightMatrix.f32("blk.0.attn_k.weight", kvSize, nEmbd, wk),
                KAILlamaWeightMatrix.f32("blk.0.attn_v.weight", kvSize, nEmbd, wv),
                KAILlamaWeightMatrix.f32("blk.0.attn_output.weight", nEmbd, qSize, wo),
                ffnNorm,
                KAILlamaWeightMatrix.f32("blk.0.ffn_gate.weight", nFfn, nEmbd, gate),
                KAILlamaWeightMatrix.f32("blk.0.ffn_up.weight", nFfn, nEmbd, up),
                KAILlamaWeightMatrix.f32("blk.0.ffn_down.weight", nEmbd, nFfn, down));

        float[] input0 = vector(nEmbd, 0.0f, 0.72f, 0.17f);
        float[] input1 = vector(nEmbd, 0.0f, 0.68f, 1.03f);

        return new Fixture(weights, input0, input1, attnNorm, ffnNorm,
                wq, wk, wv, wo, gate, up, down,
                nEmbd, nHead, nHeadKv, headDim, nFfn, ropeDims,
                epsilon, freqBase);
    }

    private static float[] referenceForward(
            float[] input,
            int position,
            Fixture f,
            ReferenceCache cache) {

        float[] attnNorm = weightedRmsNorm(input, f.attnNorm(), f.epsilon());
        float[] q = matVec(f.wq(), f.nHead() * f.headDim(), f.nEmbd(), attnNorm);
        float[] k = matVec(f.wk(), f.nHeadKv() * f.headDim(), f.nEmbd(), attnNorm);
        float[] v = matVec(f.wv(), f.nHeadKv() * f.headDim(), f.nEmbd(), attnNorm);

        ropeHeads(q, f.nHead(), f.headDim(), f.ropeDims(), position, f.freqBase());
        ropeHeads(k, f.nHeadKv(), f.headDim(), f.ropeDims(), position, f.freqBase());
        cache.append(position, k, v);

        float[] attention = new float[f.nHead() * f.headDim()];
        int queriesPerKv = f.nHead() / f.nHeadKv();
        float scale = (float) (1.0 / Math.sqrt(f.headDim()));

        for (int qh = 0; qh < f.nHead(); qh++) {
            int kvh = qh / queriesPerKv;
            float[] scores = new float[position + 1];
            for (int t = 0; t <= position; t++) {
                double dot = 0.0;
                for (int d = 0; d < f.headDim(); d++) {
                    dot += (double) q[qh * f.headDim() + d] * cache.key(t, kvh, d);
                }
                scores[t] = (float) (dot * scale);
            }
            float[] probs = softmax(scores);
            for (int d = 0; d < f.headDim(); d++) {
                double sum = 0.0;
                for (int t = 0; t <= position; t++) {
                    sum += (double) probs[t] * cache.value(t, kvh, d);
                }
                attention[qh * f.headDim() + d] = (float) sum;
            }
        }

        float[] attnOut = matVec(f.wo(), f.nEmbd(), f.nHead() * f.headDim(), attention);
        float[] residual = add(input, attnOut);
        float[] ffnNorm = weightedRmsNorm(residual, f.ffnNorm(), f.epsilon());
        float[] gate = matVec(f.gate(), f.nFfn(), f.nEmbd(), ffnNorm);
        float[] up = matVec(f.up(), f.nFfn(), f.nEmbd(), ffnNorm);
        float[] swiglu = new float[f.nFfn()];
        for (int i = 0; i < swiglu.length; i++) {
            float silu = (float) (gate[i] / (1.0 + Math.exp(-(double) gate[i])));
            swiglu[i] = silu * up[i];
        }
        float[] down = matVec(f.down(), f.nEmbd(), f.nFfn(), swiglu);
        return add(residual, down);
    }

    private static float[] weightedRmsNorm(float[] input, float[] weight, float epsilon) {
        double sum = 0.0;
        for (float v : input) sum += (double) v * v;
        double inv = 1.0 / Math.sqrt(sum / input.length + epsilon);
        float[] out = new float[input.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) (input[i] * inv);
            out[i] *= weight[i];
        }
        return out;
    }

    private static float[] matVec(float[] matrix, int rows, int cols, float[] vector) {
        float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            float sum = 0.0f;
            int base = r * cols;
            for (int c = 0; c < cols; c++) sum += matrix[base + c] * vector[c];
            out[r] = sum;
        }
        return out;
    }

    private static void ropeHeads(
            float[] vector, int heads, int headDim, int ropeDims,
            int position, float freqBase) {
        double thetaScale = Math.pow((double) freqBase, -2.0 / ropeDims);
        for (int h = 0; h < heads; h++) {
            int base = h * headDim;
            float[] original = new float[ropeDims];
            System.arraycopy(vector, base, original, 0, ropeDims);
            for (int i0 = 0; i0 < ropeDims; i0 += 2) {
                int pair = i0 / 2;
                double theta = position * Math.pow(thetaScale, pair);
                double cos = Math.cos(theta);
                double sin = Math.sin(theta);
                float x0 = original[i0];
                float x1 = original[i0 + 1];
                vector[base + i0] = (float) (x0 * cos - x1 * sin);
                vector[base + i0 + 1] = (float) (x0 * sin + x1 * cos);
            }
        }
    }

    private static float[] softmax(float[] input) {
        float max = Float.NEGATIVE_INFINITY;
        for (float v : input) max = Math.max(max, v);
        double sum = 0.0;
        double[] exps = new double[input.length];
        for (int i = 0; i < input.length; i++) {
            exps[i] = Math.exp((double) input[i] - max);
            sum += exps[i];
        }
        float[] out = new float[input.length];
        for (int i = 0; i < out.length; i++) out[i] = (float) (exps[i] / sum);
        return out;
    }

    private static float[] add(float[] a, float[] b) {
        float[] out = new float[a.length];
        for (int i = 0; i < out.length; i++) out[i] = a[i] + b[i];
        return out;
    }

    private static float[] vector(int n, float center, float amplitude, float phase) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = center + amplitude * (float) Math.sin((i + 1) * 0.31 + phase);
        }
        return out;
    }

    private static float[] matrix(int rows, int cols, float scale, float phase) {
        float[] out = new float[Math.multiplyExact(rows, cols)];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double a = Math.sin((r + 1) * 0.173 + (c + 1) * 0.117 + phase);
                double b = Math.cos((r + 1) * (c + 1) * 0.013 + phase * 0.7);
                out[r * cols + c] = (float) ((0.72 * a + 0.28 * b) * scale);
            }
        }
        return out;
    }

    private static ErrorStats compare(float[] actual, float[] expected) {
        int mismatch = 0;
        int first = -1;
        float max = 0.0f;
        for (int i = 0; i < actual.length; i++) {
            float delta = Math.abs(actual[i] - expected[i]);
            max = Math.max(max, delta);
            if (delta > TOLERANCE) {
                if (first < 0) first = i;
                mismatch++;
            }
        }
        return new ErrorStats(mismatch, first, max);
    }

    private static boolean allFinite(float[] values) {
        for (float v : values) if (!Float.isFinite(v)) return false;
        return true;
    }

    private static double checksum(float[] values) {
        double sum = 0.0;
        for (int i = 0; i < values.length; i++) sum += values[i] * (i + 1.0);
        return sum;
    }

    private record ErrorStats(int mismatchCount, int firstMismatch, float maxAbsError) {}

    private record Fixture(
            KAILlamaTransformerBlockWeights weights,
            float[] input0,
            float[] input1,
            float[] attnNorm,
            float[] ffnNorm,
            float[] wq,
            float[] wk,
            float[] wv,
            float[] wo,
            float[] gate,
            float[] up,
            float[] down,
            int nEmbd,
            int nHead,
            int nHeadKv,
            int headDim,
            int nFfn,
            int ropeDims,
            float epsilon,
            float freqBase) {}

    private static final class ReferenceCache {
        final int kvHeads;
        final int headDim;
        final int kvSize;
        final float[] keys;
        final float[] values;
        int used;

        ReferenceCache(int capacity, int kvHeads, int headDim) {
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.kvSize = kvHeads * headDim;
            this.keys = new float[capacity * kvSize];
            this.values = new float[capacity * kvSize];
        }

        void append(int position, float[] key, float[] value) {
            if (position != used) throw new IllegalStateException("reference cache position mismatch");
            System.arraycopy(key, 0, keys, position * kvSize, kvSize);
            System.arraycopy(value, 0, values, position * kvSize, kvSize);
            used++;
        }

        float key(int p, int h, int d) {
            return keys[p * kvSize + h * headDim + d];
        }

        float value(int p, int h, int d) {
            return values[p * kvSize + h * headDim + d];
        }
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int headDim,
            int ffnSize,
            int executedPositions,
            int cachePositions,
            int mismatchCount,
            int firstMismatch,
            float maxAbsError,
            double attentionProbabilitySumError,
            double outputChecksum,
            long elapsedNanos,
            String detail) {

        public Result {
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(detail, "detail");
        }
    }
}
