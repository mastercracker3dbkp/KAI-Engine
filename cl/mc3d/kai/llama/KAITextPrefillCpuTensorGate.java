package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.concurrent.CancellationException;

/**
 * Numerically gated re-use of the existing vectorized CPU GQA for long text
 * Planner prompts. No CUDA opt-in, no changes to non-Planner LLM/CSF/vision.
 * Validation is deliberately a synthetic gate, NOT model-level certification.
 * The experimental path is OPT-IN until full-model correctness and speed are
 * measured on the target hardware; a numerical-only PASS cannot prove speed.
 */
final class KAITextPrefillCpuTensorGate {
    private static volatile Boolean numericalPass;
    private static final int MIN_BATCH = 64;
    private KAITextPrefillCpuTensorGate() { }

    static boolean eligible(int tokens) {
        if (tokens < Math.max(MIN_BATCH, Integer.getInteger(
                "kai.taskbuilder.prefill.cpuTensor.minTokens", MIN_BATCH))) return false;
        if (!Boolean.parseBoolean(System.getProperty(
                "kai.taskbuilder.prefill.cpuTensor.enabled", "false"))) return false;
        if (!KAIPlannerPrefillCancel.active()) return false;
        Boolean result = numericalPass;
        if (result == null) {
            synchronized (KAITextPrefillCpuTensorGate.class) {
                result = numericalPass;
                if (result == null) {
                    result = runNumericalGate();
                    numericalPass = result;
                }
            }
        }
        return result;
    }

    static void disableAfterFailure() {
        numericalPass = false;
    }

    static boolean runNumericalGate() {
        try {
            double maxAbs = 0.0;
            long tensorNanos = 0, referenceNanos = 0;
            for (int n : new int[]{12, 64, 128}) {
                int qHeads = 8, kvHeads = 2, headDim = 32;
                KAIKVCacheProvider provider = KAIKVCacheProvider.heapF32();
                try (KAILlamaBlockKVCache cache = new KAILlamaBlockKVCache(n + 2,
                        kvHeads, headDim, provider)) {
                    float[][] q = new float[n][qHeads * headDim];
                    for (int t = 0; t < n; t++) {
                        float[] keys = new float[kvHeads * headDim];
                        float[] values = new float[kvHeads * headDim];
                        for (int i = 0; i < keys.length; i++) {
                            keys[i] = (float) Math.sin((t + 1) * .17 + i * .071);
                            values[i] = (float) Math.cos((t + 1) * .13 + i * .052);
                        }
                        cache.append(t, keys, values);
                        for (int i = 0; i < q[t].length; i++)
                            q[t][i] = (float) Math.sin((t + 7) * .11 + i * .034);
                    }
                    long before = System.nanoTime();
                    float[][] reference = scalar(q, cache, qHeads, kvHeads, headDim);
                    referenceNanos += System.nanoTime() - before;
                    before = System.nanoTime();
                    var actual = KAILlamaCausalGqaCpuTensorEngine.execute(
                            q, 0, cache, qHeads, kvHeads, headDim);
                    tensorNanos += System.nanoTime() - before;
                    for (int i = 0; i < n; i++) {
                        for (int j = 0; j < reference[i].length; j++) {
                            float a = reference[i][j], b = actual.output()[i][j];
                            if (!Float.isFinite(b)) return reject("NONFINITE", Double.NaN);
                            maxAbs = Math.max(maxAbs, Math.abs(a - b));
                        }
                    }
                } finally { provider.close(); }
            }
            boolean passed = maxAbs <= 0.0008;
            System.out.printf(Locale.ROOT,
                    "[KAI-TEXT-PREFILL-CPU-TENSOR] gate=%s maxAbs=%.9g bound=0.0008 referenceMs=%.3f tensorMs=%.3f speedup=%.3fx authority=SYNTHETIC_ONLY%n",
                    passed ? "NUMERICAL_PASS" : "NUMERICAL_REJECT", maxAbs,
                    referenceNanos / 1e6, tensorNanos / 1e6,
                    (double) referenceNanos / Math.max(1L, tensorNanos));
            return passed;
        } catch (CancellationException cancellation) { throw cancellation; }
        catch (RuntimeException | LinkageError failure) {
            System.err.println("[KAI-TEXT-PREFILL-CPU-TENSOR] gate=REJECT error=" + failure);
            return false;
        }
    }

    private static boolean reject(String reason, double value) {
        System.err.println("[KAI-TEXT-PREFILL-CPU-TENSOR] gate=REJECT reason=" + reason + " value=" + value);
        return false;
    }

    private static float[][] scalar(float[][] q, KAILlamaBlockKVCache cache,
            int qHeads, int kvHeads, int headDim) {
        int batch = q.length, qPerKv = qHeads / kvHeads;
        float inv = (float) (1.0 / Math.sqrt(headDim));
        float[][] result = new float[batch][qHeads * headDim];
        for (int t = 0; t < batch; t++) {
            for (int qh = 0; qh < qHeads; qh++) {
                int kh = qh / qPerKv, offset = qh * headDim;
                float[] scores = new float[t + 1];
                float max = -Float.MAX_VALUE;
                for (int p = 0; p <= t; p++) {
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++)
                        dot += (double) q[t][offset + d] * cache.key(p, kh, d);
                    scores[p] = (float) (dot * inv);
                    max = Math.max(max, scores[p]);
                }
                double den = 0;
                for (int p = 0; p <= t; p++) {
                    scores[p] = (float) Math.exp(scores[p] - max);
                    den += scores[p];
                }
                for (int d = 0; d < headDim; d++) {
                    double sum = 0;
                    for (int p = 0; p <= t; p++)
                        sum += (double) (scores[p] / den) * cache.value(p, kh, d);
                    result[t][offset + d] = (float) sum;
                }
            }
        }
        return result;
    }
}
