package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Certificación V6.32.0 del decoder Llama multi-layer.
 *
 * Ejecuta tres capas distintas y tres posiciones consecutivas. Compara el
 * resultado contra una referencia independiente y verifica el KV cache de
 * cada layer para demostrar persistencia e independencia de estado.
 */
public final class KAILlamaDecoderProbe {

    private static final float TOLERANCE = 1.0e-5f;
    private final PhoenixGpuCompute compute;

    public KAILlamaDecoderProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        final int nLayer = 3;
        final int nPositions = 3;
        final int nEmbd = 32;
        final int nHead = 4;
        final int nHeadKv = 2;
        final int headDim = nEmbd / nHead;
        final int nFfn = 64;
        final int ropeDims = headDim;
        final float epsilon = 1.0e-5f;
        final float freqBase = 10000.0f;

        Fixture fixture = fixture(
                nLayer, nPositions, nEmbd, nHead, nHeadKv,
                nFfn, ropeDims, epsilon, freqBase);

        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAILlamaDecoder decoder = new KAILlamaDecoder(router);
        KAILlamaDecoderKVCache cache = KAILlamaDecoderKVCache.forWeights(
                fixture.weights(), nPositions + 1);

        ReferenceCache[] references = new ReferenceCache[nLayer];
        for (int layer = 0; layer < nLayer; layer++) {
            references[layer] = new ReferenceCache(nPositions + 1, nHeadKv, headDim);
        }

        int mismatchCount = 0;
        int firstMismatch = -1;
        float maxAbsError = 0.0f;
        double probabilitySumError = 0.0;
        double finalChecksum = 0.0;
        KAITensorExecutionMode selectedMode = null;
        boolean finite = true;

        long start = System.nanoTime();
        for (int position = 0; position < nPositions; position++) {
            float[] input = fixture.inputs()[position];
            KAILlamaDecoder.Result actual = decoder.forward(
                    input, position, fixture.weights(), cache);
            float[] expected = referenceDecoderForward(
                    input, position, fixture, references);

            ErrorStats error = compare(actual.output(), expected);
            if (firstMismatch < 0 && error.firstMismatch() >= 0) {
                firstMismatch = position * nEmbd + error.firstMismatch();
            }
            mismatchCount += error.mismatchCount();
            maxAbsError = Math.max(maxAbsError, error.maxAbsError());
            probabilitySumError = Math.max(
                    probabilitySumError,
                    actual.maxProbabilitySumError());
            selectedMode = actual.selectedMode();
            finite &= allFinite(actual.output());
            if (position == nPositions - 1) {
                finalChecksum = checksum(actual.output());
            }
        }
        long elapsed = System.nanoTime() - start;

        int[] usedByLayer = cache.usedPositionsByLayer();
        boolean aligned = true;
        for (int used : usedByLayer) {
            aligned &= used == nPositions;
        }

        float cacheMaxAbsError = 0.0f;
        boolean cacheMatchesReference = true;
        double[] cacheFingerprints = new double[nLayer];
        for (int layer = 0; layer < nLayer; layer++) {
            CacheStats stats = compareCache(cache.layer(layer), references[layer], nPositions);
            cacheMaxAbsError = Math.max(cacheMaxAbsError, stats.maxAbsError());
            cacheMatchesReference &= stats.mismatchCount() == 0;
            cacheFingerprints[layer] = cacheFingerprint(cache.layer(layer), nPositions);
        }

        boolean isolated = true;
        for (int a = 0; a < nLayer; a++) {
            for (int b = a + 1; b < nLayer; b++) {
                if (Math.abs(cacheFingerprints[a] - cacheFingerprints[b]) <= 1.0e-9) {
                    isolated = false;
                }
            }
        }

        boolean certified = mismatchCount == 0
                && maxAbsError <= TOLERANCE
                && probabilitySumError <= 1.0e-6
                && aligned
                && cacheMatchesReference
                && cacheMaxAbsError <= TOLERANCE
                && isolated
                && finite;

        String detail = certified
                ? "N-layer Llama decoder certified: 3 Transformer layers x 3 positions with independent per-layer KV cache"
                : "N-layer decoder mismatch: mismatches=" + mismatchCount
                + " maxAbsError=" + maxAbsError
                + " attentionSumError=" + probabilitySumError
                + " cacheMaxAbsError=" + cacheMaxAbsError
                + " cacheAligned=" + aligned
                + " cacheIsolated=" + isolated;

        return new Result(
                certified,
                selectedMode == null ? router.decideF32MatVec(nEmbd, nEmbd).mode() : selectedMode,
                nLayer,
                nPositions,
                nEmbd,
                nHead,
                nHeadKv,
                headDim,
                nFfn,
                usedByLayer,
                mismatchCount,
                firstMismatch,
                maxAbsError,
                cacheMaxAbsError,
                probabilitySumError,
                isolated,
                finalChecksum,
                elapsed,
                detail);
    }

    private static Fixture fixture(
            int nLayer,
            int nPositions,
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
        ArrayList<KAILlamaTransformerBlockWeights> layers = new ArrayList<>(nLayer);
        ArrayList<LayerFixture> referenceLayers = new ArrayList<>(nLayer);

        for (int layer = 0; layer < nLayer; layer++) {
            float offset = layer * 0.41f;
            float[] attnNorm = vector(nEmbd, 1.0f, 0.020f + layer * 0.003f, 0.37f + offset);
            float[] ffnNorm = vector(nEmbd, 0.96f, 0.030f + layer * 0.002f, 0.61f + offset);
            float[] wq = matrix(qSize, nEmbd, 0.052f + layer * 0.002f, 0.11f + offset);
            float[] wk = matrix(kvSize, nEmbd, 0.047f + layer * 0.002f, 0.23f + offset);
            float[] wv = matrix(kvSize, nEmbd, 0.057f + layer * 0.002f, 0.31f + offset);
            float[] wo = matrix(nEmbd, qSize, 0.043f + layer * 0.001f, 0.43f + offset);
            float[] gate = matrix(nFfn, nEmbd, 0.049f + layer * 0.0015f, 0.53f + offset);
            float[] up = matrix(nFfn, nEmbd, 0.046f + layer * 0.0015f, 0.67f + offset);
            float[] down = matrix(nEmbd, nFfn, 0.036f + layer * 0.001f, 0.79f + offset);

            String prefix = "blk." + layer + ".";
            layers.add(new KAILlamaTransformerBlockWeights(
                    layer,
                    nEmbd,
                    nHead,
                    nHeadKv,
                    ropeDims,
                    epsilon,
                    freqBase,
                    attnNorm,
                    KAILlamaWeightMatrix.f32(prefix + "attn_q.weight", qSize, nEmbd, wq),
                    KAILlamaWeightMatrix.f32(prefix + "attn_k.weight", kvSize, nEmbd, wk),
                    KAILlamaWeightMatrix.f32(prefix + "attn_v.weight", kvSize, nEmbd, wv),
                    KAILlamaWeightMatrix.f32(prefix + "attn_output.weight", nEmbd, qSize, wo),
                    ffnNorm,
                    KAILlamaWeightMatrix.f32(prefix + "ffn_gate.weight", nFfn, nEmbd, gate),
                    KAILlamaWeightMatrix.f32(prefix + "ffn_up.weight", nFfn, nEmbd, up),
                    KAILlamaWeightMatrix.f32(prefix + "ffn_down.weight", nEmbd, nFfn, down)));

            referenceLayers.add(new LayerFixture(
                    attnNorm, ffnNorm, wq, wk, wv, wo, gate, up, down));
        }

        float[][] inputs = new float[nPositions][];
        for (int position = 0; position < nPositions; position++) {
            inputs[position] = vector(
                    nEmbd, 0.0f,
                    0.72f - position * 0.045f,
                    0.17f + position * 0.73f);
        }

        return new Fixture(
                new KAILlamaDecoderWeights(layers),
                referenceLayers,
                inputs,
                nEmbd, nHead, nHeadKv, headDim, nFfn,
                ropeDims, epsilon, freqBase);
    }

    private static float[] referenceDecoderForward(
            float[] input,
            int position,
            Fixture fixture,
            ReferenceCache[] caches) {
        float[] hidden = input.clone();
        for (int layer = 0; layer < fixture.weights().layerCount(); layer++) {
            hidden = referenceBlockForward(
                    hidden, position, fixture, fixture.layers().get(layer), caches[layer]);
        }
        return hidden;
    }

    private static float[] referenceBlockForward(
            float[] input,
            int position,
            Fixture f,
            LayerFixture layer,
            ReferenceCache cache) {

        float[] attnNorm = weightedRmsNorm(input, layer.attnNorm(), f.epsilon());
        float[] q = matVec(layer.wq(), f.nHead() * f.headDim(), f.nEmbd(), attnNorm);
        float[] k = matVec(layer.wk(), f.nHeadKv() * f.headDim(), f.nEmbd(), attnNorm);
        float[] v = matVec(layer.wv(), f.nHeadKv() * f.headDim(), f.nEmbd(), attnNorm);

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

        float[] attnOut = matVec(layer.wo(), f.nEmbd(), f.nHead() * f.headDim(), attention);
        float[] residual = add(input, attnOut);
        float[] ffnNorm = weightedRmsNorm(residual, layer.ffnNorm(), f.epsilon());
        float[] gate = matVec(layer.gate(), f.nFfn(), f.nEmbd(), ffnNorm);
        float[] up = matVec(layer.up(), f.nFfn(), f.nEmbd(), ffnNorm);
        float[] swiglu = new float[f.nFfn()];
        for (int i = 0; i < swiglu.length; i++) {
            float silu = (float) (gate[i] / (1.0 + Math.exp(-(double) gate[i])));
            swiglu[i] = silu * up[i];
        }
        float[] down = matVec(layer.down(), f.nEmbd(), f.nFfn(), swiglu);
        return add(residual, down);
    }

    private static CacheStats compareCache(
            KAILlamaBlockKVCache actual,
            ReferenceCache expected,
            int positions) {
        int mismatch = 0;
        float max = 0.0f;
        for (int p = 0; p < positions; p++) {
            for (int h = 0; h < actual.kvHeadCount(); h++) {
                for (int d = 0; d < actual.headDim(); d++) {
                    float dk = Math.abs(actual.key(p, h, d) - expected.key(p, h, d));
                    float dv = Math.abs(actual.value(p, h, d) - expected.value(p, h, d));
                    max = Math.max(max, Math.max(dk, dv));
                    if (dk > TOLERANCE) mismatch++;
                    if (dv > TOLERANCE) mismatch++;
                }
            }
        }
        return new CacheStats(mismatch, max);
    }

    private static double cacheFingerprint(KAILlamaBlockKVCache cache, int positions) {
        double sum = 0.0;
        int ordinal = 1;
        for (int p = 0; p < positions; p++) {
            for (int h = 0; h < cache.kvHeadCount(); h++) {
                for (int d = 0; d < cache.headDim(); d++) {
                    sum += cache.key(p, h, d) * ordinal++;
                    sum += cache.value(p, h, d) * ordinal++;
                }
            }
        }
        return sum;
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
            float[] original = Arrays.copyOfRange(vector, base, base + ropeDims);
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
        for (float value : values) if (!Float.isFinite(value)) return false;
        return true;
    }

    private static double checksum(float[] values) {
        double sum = 0.0;
        for (int i = 0; i < values.length; i++) sum += values[i] * (i + 1.0);
        return sum;
    }

    private record ErrorStats(int mismatchCount, int firstMismatch, float maxAbsError) {}
    private record CacheStats(int mismatchCount, float maxAbsError) {}
    private record LayerFixture(
            float[] attnNorm,
            float[] ffnNorm,
            float[] wq,
            float[] wk,
            float[] wv,
            float[] wo,
            float[] gate,
            float[] up,
            float[] down) {}
    private record Fixture(
            KAILlamaDecoderWeights weights,
            List<LayerFixture> layers,
            float[][] inputs,
            int nEmbd,
            int nHead,
            int nHeadKv,
            int headDim,
            int nFfn,
            int ropeDims,
            float epsilon,
            float freqBase) {}

    private static final class ReferenceCache {
        private final int kvHeads;
        private final int headDim;
        private final int kvSize;
        private final float[] keys;
        private final float[] values;
        private int used;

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

        float key(int position, int head, int d) {
            return keys[position * kvSize + head * headDim + d];
        }

        float value(int position, int head, int d) {
            return values[position * kvSize + head * headDim + d];
        }
    }

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            int layerCount,
            int executedPositions,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int headDim,
            int ffnSize,
            int[] cachePositionsByLayer,
            int mismatchCount,
            int firstMismatch,
            float maxAbsError,
            float cacheMaxAbsError,
            double attentionProbabilitySumError,
            boolean perLayerCacheIsolated,
            double outputChecksum,
            long elapsedNanos,
            String detail) {

        public Result {
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(cachePositionsByLayer, "cachePositionsByLayer");
            Objects.requireNonNull(detail, "detail");
            cachePositionsByLayer = cachePositionsByLayer.clone();
        }

        @Override
        public int[] cachePositionsByLayer() {
            return cachePositionsByLayer.clone();
        }
    }
}
