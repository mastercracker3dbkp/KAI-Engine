package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * V6.54.11: deterministic Top-K router in F32. No expert FFN is invoked here.
 * MIXTRAL_NORMALIZED selects Top-K by score, then normalizes selected weights.
 * GLOBAL_SOFTMAX retains the preselection softmax mass for future architectures.
 */
public final class KAIMoERouter {
    public enum WeightMode { MIXTRAL_NORMALIZED, GLOBAL_SOFTMAX }
    private KAIMoERouter() { }

    public static Selection select(float[] logits, int k) {
        return select(logits, k, WeightMode.MIXTRAL_NORMALIZED);
    }

    public static Selection select(float[] logits, int k, WeightMode mode) {
        Objects.requireNonNull(logits, "logits");
        Objects.requireNonNull(mode, "mode");
        if (logits.length == 0 || k <= 0 || k > logits.length) {
            throw new IllegalArgumentException("Invalid MoE expert count/topK");
        }
        float max = -Float.MAX_VALUE;
        for (float score : logits) {
            if (!Float.isFinite(score)) throw new IllegalArgumentException("Nonfinite MoE router logit");
            if (score > max) max = score;
        }
        int[] ids = new int[k];
        float[] weights = new float[k];
        boolean[] selected = new boolean[logits.length];
        double denom = 0.0;
        if (mode == WeightMode.GLOBAL_SOFTMAX) {
            for (float score : logits) denom += Math.exp((double) score - max);
        }
        // Deterministic tie break: lower expert id wins.
        for (int i = 0; i < k; i++) {
            int best = -1;
            for (int expert = 0; expert < logits.length; expert++) {
                if (selected[expert]) continue;
                if (best == -1 || logits[expert] > logits[best]) best = expert;
            }
            ids[i] = best;
            selected[best] = true;
        }
        if (mode == WeightMode.MIXTRAL_NORMALIZED) {
            denom = 0.0;
            for (int id : ids) denom += Math.exp((double) logits[id] - max);
        }
        for (int i = 0; i < k; i++) {
            weights[i] = (float) (Math.exp((double) logits[ids[i]] - max) / denom);
        }
        return new Selection(ids, weights);
    }

    public record Selection(int[] expertIds, float[] weights) {
        public Selection {
            expertIds = expertIds.clone();
            weights = weights.clone();
            if (expertIds.length != weights.length) throw new IllegalArgumentException("mismatched route");
        }
        @Override public int[] expertIds() { return expertIds.clone(); }
        @Override public float[] weights() { return weights.clone(); }
    }
}
