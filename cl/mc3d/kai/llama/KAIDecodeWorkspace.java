package cl.mc3d.kai.llama;

import java.util.Arrays;

/**
 * V6.32.0 reusable CPU workspace for interactive one-token decode.
 *
 * The previous decode path created dozens of float[]/double[] objects per
 * Transformer layer. This workspace keeps shape-stable activations alive for
 * the context and overwrites them on every token. It is CPU-only scratch and
 * does not affect Phoenix/AWT/OpenGL routing.
 */
public final class KAIDecodeWorkspace implements AutoCloseable {

    private final KAIMoEWorkspace moeScratch = new KAIMoEWorkspace();
    KAIMoEWorkspace moeScratch() { ensureOpen(); return moeScratch; }
    private float[] embedding = new float[0];
    private float[] hiddenA = new float[0];
    private float[] hiddenB = new float[0];
    private float[] attnNorm = new float[0];
    private float[] query = new float[0];
    private float[] key = new float[0];
    private float[] keyReference = new float[0];
    private float[] value = new float[0];
    private float[] attention = new float[0];
    private float[] attentionProjection = new float[0];
    private float[] residual = new float[0];
    private float[] ffnNorm = new float[0];
    private float[] gate = new float[0];
    private float[] up = new float[0];
    private float[] swiglu = new float[0];
    private float[] down = new float[0];
    private float[] normalized = new float[0];
    private float[] logits = new float[0];
    private float[] scores = new float[0];
    private float[] probabilities = new float[0];
    private double[] expValues = new double[0];

    private final KAICpuKernelProfile kernelProfile = new KAICpuKernelProfile();

    private long ensureCalls;
    private long reuseHits;
    private long allocations;
    private long allocatedBytes;
    private long tokens;
    private boolean closed;

    public void ensure(
            int embeddingSize,
            int kvSize,
            int ffnSize,
            int vocabSize,
            int contextCapacity) {
        ensure(embeddingSize, embeddingSize, kvSize, ffnSize, vocabSize, contextCapacity);
    }

    /** V6.54.18: Qwen3-MoE Q-head output may be wider than embedding. */
    public void ensure(
            int embeddingSize,
            int querySize,
            int kvSize,
            int ffnSize,
            int vocabSize,
            int contextCapacity) {
        ensureOpen();
        if (embeddingSize <= 0 || querySize <= 0 || kvSize <= 0 || ffnSize <= 0
                || vocabSize <= 0 || contextCapacity <= 0) {
            throw new IllegalArgumentException("invalid decode workspace shape");
        }
        ensureCalls++;
        long before = allocations;
        embedding = ensureFloat(embedding, embeddingSize);
        hiddenA = ensureFloat(hiddenA, embeddingSize);
        hiddenB = ensureFloat(hiddenB, embeddingSize);
        attnNorm = ensureFloat(attnNorm, embeddingSize);
        query = ensureFloat(query, querySize);
        key = ensureFloat(key, kvSize);
        keyReference = ensureFloat(keyReference, kvSize);
        value = ensureFloat(value, kvSize);
        attention = ensureFloat(attention, querySize);
        attentionProjection = ensureFloat(attentionProjection, embeddingSize);
        residual = ensureFloat(residual, embeddingSize);
        ffnNorm = ensureFloat(ffnNorm, embeddingSize);
        gate = ensureFloat(gate, ffnSize);
        up = ensureFloat(up, ffnSize);
        swiglu = ensureFloat(swiglu, ffnSize);
        down = ensureFloat(down, embeddingSize);
        normalized = ensureFloat(normalized, embeddingSize);
        logits = ensureFloat(logits, vocabSize);
        scores = ensureFloat(scores, contextCapacity);
        probabilities = ensureFloat(probabilities, contextCapacity);
        expValues = ensureDouble(expValues, contextCapacity);
        if (allocations == before) reuseHits++;
    }

    private float[] ensureFloat(float[] current, int required) {
        if (current.length == required) return current;
        allocations++;
        allocatedBytes += (long) required * Float.BYTES;
        return new float[required];
    }

    private double[] ensureDouble(double[] current, int required) {
        if (current.length == required) return current;
        allocations++;
        allocatedBytes += (long) required * Double.BYTES;
        return new double[required];
    }

    public void beginToken() {
        ensureOpen();
        tokens++;
    }

    public float[] embedding() { ensureOpen(); return embedding; }
    public float[] hiddenA() { ensureOpen(); return hiddenA; }
    public float[] hiddenB() { ensureOpen(); return hiddenB; }
    public float[] attnNorm() { ensureOpen(); return attnNorm; }
    public float[] query() { ensureOpen(); return query; }
    public float[] key() { ensureOpen(); return key; }
    public float[] keyReference() { ensureOpen(); return keyReference; }
    public float[] value() { ensureOpen(); return value; }
    public float[] attention() { ensureOpen(); return attention; }
    public float[] attentionProjection() { ensureOpen(); return attentionProjection; }
    public float[] residual() { ensureOpen(); return residual; }
    public float[] ffnNorm() { ensureOpen(); return ffnNorm; }
    public float[] gate() { ensureOpen(); return gate; }
    public float[] up() { ensureOpen(); return up; }
    public float[] swiglu() { ensureOpen(); return swiglu; }
    public float[] down() { ensureOpen(); return down; }
    public float[] normalized() { ensureOpen(); return normalized; }
    public float[] logits() { ensureOpen(); return logits; }
    public float[] scores() { ensureOpen(); return scores; }
    public float[] probabilities() { ensureOpen(); return probabilities; }
    public double[] expValues() { ensureOpen(); return expValues; }
    public KAICpuKernelProfile kernelProfile() { ensureOpen(); return kernelProfile; }

    public Snapshot snapshot() {
        ensureOpen();
        return new Snapshot(ensureCalls, reuseHits, allocations, allocatedBytes, tokens,
                retainedBytes(), kernelProfile.snapshot());
    }

    public long retainedBytes() {
        ensureOpen();
        return floatBytes(embedding, hiddenA, hiddenB, attnNorm, query, key, keyReference, value,
                attention, attentionProjection, residual, ffnNorm, gate, up, swiglu,
                down, normalized, logits, scores, probabilities)
                + (long) expValues.length * Double.BYTES;
    }

    private static long floatBytes(float[]... arrays) {
        long elements = 0L;
        for (float[] array : arrays) elements += array.length;
        return elements * Float.BYTES;
    }

    /** Exact CPU RMSNorm arithmetic followed by the layer weight multiply. */
    public static void rmsNormWeightedInto(
            float[] input, float[] weight, float epsilon, float[] out) {
        if (input.length != weight.length || out.length != input.length) {
            throw new IllegalArgumentException("RMSNorm workspace length mismatch");
        }
        double sumSquares = 0.0d;
        for (float value : input) sumSquares += (double) value * value;
        double inverseRms = 1.0d / Math.sqrt(sumSquares / input.length + epsilon);
        for (int i = 0; i < input.length; i++) {
            float normalized = (float) (input[i] * inverseRms);
            out[i] = normalized * weight[i];
        }
    }

    public static void addInto(float[] a, float[] b, float[] out) {
        if (a.length != b.length || out.length != a.length) {
            throw new IllegalArgumentException("vector add workspace length mismatch");
        }
        for (int i = 0; i < a.length; i++) out[i] = a[i] + b[i];
    }

    public static void siluMulInto(float[] gate, float[] up, float[] out) {
        if (gate.length != up.length || out.length != gate.length) {
            throw new IllegalArgumentException("SwiGLU workspace length mismatch");
        }
        for (int i = 0; i < gate.length; i++) {
            float value = gate[i];
            out[i] = (float) (value / (1.0d + Math.exp(-(double) value))) * up[i];
        }
    }

    /** Stable softmax preserving the V6.15 double-exp accumulation order. */
    public static double softmaxInto(
            float[] scores,
            int length,
            float[] probabilities,
            double[] expValues) {
        if (length <= 0 || length > scores.length || length > probabilities.length
                || length > expValues.length) {
            throw new IllegalArgumentException("softmax workspace length mismatch");
        }
        float maxInput = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < length; i++) {
            float value = scores[i];
            if (!Float.isFinite(value)) throw new IllegalArgumentException("non-finite score");
            if (value > maxInput) maxInput = value;
        }
        double expSum = 0.0d;
        for (int i = 0; i < length; i++) {
            double e = Math.exp((double) scores[i] - maxInput);
            expValues[i] = e;
            expSum += e;
        }
        if (!(expSum > 0.0d) || !Double.isFinite(expSum)) {
            throw new IllegalStateException("SOFTMAX exponential sum is invalid");
        }
        double outputSum = 0.0d;
        for (int i = 0; i < length; i++) {
            probabilities[i] = (float) (expValues[i] / expSum);
            outputSum += probabilities[i];
        }
        return outputSum;
    }

    /** In-place per-head RoPE matching the prior slice/router CPU formulas. */
    public static void ropeByHeadInPlace(
            float[] vector,
            int headCount,
            int headDim,
            int ropeDims,
            int position,
            float freqBase,
            boolean neox) {
        if (vector.length != headCount * headDim) {
            throw new IllegalArgumentException("RoPE vector/head mismatch");
        }
        for (int head = 0; head < headCount; head++) {
            int base = head * headDim;
            if (neox) {
                int half = ropeDims / 2;
                for (int i = 0; i < half; i++) {
                    double theta = position * Math.pow((double) freqBase, -2.0d * i / ropeDims);
                    double c = Math.cos(theta), sn = Math.sin(theta);
                    int i0 = base + i;
                    int i1 = base + i + half;
                    float x0 = vector[i0], x1 = vector[i1];
                    vector[i0] = (float) (x0 * c - x1 * sn);
                    vector[i1] = (float) (x0 * sn + x1 * c);
                }
            } else {
                double thetaScale = Math.pow((double) freqBase, -2.0d / ropeDims);
                for (int i0 = 0; i0 < ropeDims; i0 += 2) {
                    int pair = i0 / 2;
                    double theta = position * Math.pow(thetaScale, pair);
                    double c = Math.cos(theta), sn = Math.sin(theta);
                    int a = base + i0, b = a + 1;
                    float x0 = vector[a], x1 = vector[b];
                    vector[a] = (float) (x0 * c - x1 * sn);
                    vector[b] = (float) (x0 * sn + x1 * c);
                }
            }
        }
    }

    @Override
    public void close() {
        if (closed) return;
        embedding = hiddenA = hiddenB = attnNorm = query = key = keyReference = value = attention =
                attentionProjection = residual = ffnNorm = gate = up = swiglu = down =
                normalized = logits = scores = probabilities = new float[0];
        expValues = new double[0];
        kernelProfile.reset();
        closed = true;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("decode workspace closed");
    }

    public record Snapshot(
            long ensureCalls,
            long reuseHits,
            long allocations,
            long allocatedBytes,
            long tokens,
            long retainedBytes,
            KAICpuKernelProfile.Snapshot kernelProfile) {
        public static Snapshot zero() {
            return new Snapshot(0, 0, 0, 0, 0, 0, KAICpuKernelProfile.Snapshot.zero());
        }
        public double reuseRatio() {
            return ensureCalls == 0 ? 0.0 : (double) reuseHits / ensureCalls;
        }
    }
}
