package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * V6.32.0 - sampling CPU compatible con la cadena de samplers de llama.cpp.
 */
public final class KAIBasicSamplingEngine implements KAILlamaSamplingEngine {

    @Override
    public int sample(KAILlamaSampler sampler, float[] logits) {
        Objects.requireNonNull(sampler, "sampler");
        Objects.requireNonNull(logits, "logits");
        if (logits.length == 0) throw new IllegalArgumentException("logits is empty");
        float[] work = logits.clone();
        return sampleInto(sampler, work, true);
    }

    private int sampleInto(KAILlamaSampler sampler, float[] logits, boolean terminalFallback) {
        return switch (sampler.type()) {
            case CHAIN -> sampleChain(sampler, logits);
            case GREEDY -> argmax(logits);
            case DIST -> sampleDistribution(logits, sampler.state(KAIDistSamplerState.class));
            case TOP_K -> { applyTopK(logits, sampler.state(KAITopKSamplerState.class).k()); yield terminalFallback ? argmax(logits) : KAILlama.TOKEN_NULL; }
            case TOP_P -> { var s = sampler.state(KAITopPSamplerState.class); applyTopP(logits, s.probability(), s.minKeep()); yield terminalFallback ? argmax(logits) : KAILlama.TOKEN_NULL; }
            case TEMPERATURE -> { float t = sampler.state(KAITemperatureSamplerState.class).temperature(); if (t == 0.0f) yield argmax(logits); applyTemperature(logits, t); yield terminalFallback ? argmax(logits) : KAILlama.TOKEN_NULL; }
            case PENALTIES -> { applyRepeatPenalty(logits, sampler.state(KAIPenaltiesSamplerState.class)); yield terminalFallback ? argmax(logits) : KAILlama.TOKEN_NULL; }
            default -> throw new UnsupportedOperationException("Sampler not implemented in V6.19: " + sampler.type());
        };
    }

    private int sampleChain(KAILlamaSampler chain, float[] logits) {
        List<KAILlamaSampler> children = chain.children();
        if (children.isEmpty()) return argmax(logits);
        for (int i = 0; i < children.size(); i++) {
            KAILlamaSampler child = children.get(i);
            boolean last = i == children.size() - 1;
            int selected = sampleInto(child, logits, last);
            if (selected != KAILlama.TOKEN_NULL) return selected;
        }
        return argmax(logits);
    }

    private static void applyTemperature(float[] logits, float temperature) {
        if (temperature == 1.0f) return;
        if (temperature <= 0.0f) return;
        for (int i = 0; i < logits.length; i++) logits[i] /= temperature;
    }

    private static void applyTopK(float[] logits, int k) {
        if (k >= logits.length) return;
        Integer[] order = new Integer[logits.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble((Integer i) -> logits[i]).reversed());
        boolean[] keep = new boolean[logits.length];
        for (int i = 0; i < Math.min(k, order.length); i++) keep[order[i]] = true;
        for (int i = 0; i < logits.length; i++) if (!keep[i]) logits[i] = Float.NEGATIVE_INFINITY;
    }

    private static void applyTopP(float[] logits, float p, int minKeep) {
        double[] probabilities = softmax(logits);
        Integer[] order = new Integer[logits.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble((Integer i) -> probabilities[i]).reversed());
        boolean[] keep = new boolean[logits.length];
        double cumulative = 0.0;
        int kept = 0;
        for (int id : order) {
            if (!Double.isFinite(probabilities[id]) || probabilities[id] <= 0.0) continue;
            keep[id] = true;
            kept++;
            cumulative += probabilities[id];
            if (kept >= minKeep && cumulative >= p) break;
        }
        for (int i = 0; i < logits.length; i++) if (!keep[i]) logits[i] = Float.NEGATIVE_INFINITY;
    }

    private static void applyRepeatPenalty(float[] logits, KAIPenaltiesSamplerState state) {
        if (state.repeatPenalty() == 1.0f || state.history().isEmpty()) return;
        Set<Integer> seen = new HashSet<>(state.history());
        float penalty = state.repeatPenalty();
        for (int token : seen) {
            if (token < 0 || token >= logits.length) continue;
            float value = logits[token];
            logits[token] = value <= 0.0f ? value * penalty : value / penalty;
        }
    }

    private static int sampleDistribution(float[] logits, KAIDistSamplerState state) {
        double[] probabilities = softmax(logits);
        double r = state.nextDouble();
        double cumulative = 0.0;
        int last = argmax(logits);
        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (r < cumulative) return i;
            if (probabilities[i] > 0) last = i;
        }
        return last;
    }

    private static double[] softmax(float[] logits) {
        float max = Float.NEGATIVE_INFINITY;
        for (float value : logits) if (Float.isFinite(value) && value > max) max = value;
        double[] p = new double[logits.length];
        if (!Float.isFinite(max)) return p;
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            if (Float.isFinite(logits[i])) {
                p[i] = Math.exp((double) logits[i] - max);
                sum += p[i];
            }
        }
        if (sum == 0.0) return p;
        for (int i = 0; i < p.length; i++) p[i] /= sum;
        return p;
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
}
