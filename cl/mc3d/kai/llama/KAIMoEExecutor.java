package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;

/**
 * V6.54.12-15. Mixtral-style SwiGLU experts (router -> topK -> weighted sum).
 * CPU is the default authority. Direct CUDA Q4_K/Q6_K is opt-in and uses only
 * existing independently gated KAI kernels. No OpenGL or dense FFN substitution.
 */
public final class KAIMoEExecutor {
    private KAIMoEExecutor() { }

    public static float[] execute(KAITensorExecutionRouter router, KAIMoEWeights weights,
                                  float[] input) {
        float[] result = new float[weights.config().embeddingSize()];
        executeInto(router, weights, input, result, new KAIMoEWorkspace());
        return result;
    }

    static void executeInto(KAITensorExecutionRouter router, KAIMoEWeights weights,
                            float[] input, float[] output, KAIMoEWorkspace scratch) {
        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(scratch, "scratch");
        KAIMoEConfig config = weights.config();
        if (!config.mixtralLayout()) throw new UnsupportedOperationException("Only Mixtral-style MoE FFN");
        int hidden = config.embeddingSize(), ffn = weights.gateExperts().rows();
        if (input.length != hidden || output.length != hidden)
            throw new IllegalArgumentException("MoE FFN hidden size mismatch");
        scratch.ensure(config.expertCount(), ffn, hidden);
        float[] scores = scratch.logits();
        weights.router().moeMatVecInto(router, input, scores);
        KAIMoERouter.Selection selection = KAIMoERouter.select(scores, config.expertUsedCount());
        int[] experts = selection.expertIds();
        float[] mixWeights = selection.weights();
        Arrays.fill(output, 0f);
        for (int picked = 0; picked < experts.length; picked++) {
            int expert = experts[picked];
            float weight = mixWeights[picked] * config.expertWeightsScale();
            weights.gate(expert).moeMatVecInto(router, input, scratch.gate());
            weights.up(expert).moeMatVecInto(router, input, scratch.up());
            float[] activation = scratch.activation();
            for (int i = 0; i < ffn; i++) {
                float gate = scratch.gate()[i];
                activation[i] = (float) (gate / (1.0 + Math.exp(-(double) gate))) * scratch.up()[i];
            }
            weights.down(expert).moeMatVecInto(router, activation, scratch.contribution());
            for (int i = 0; i < hidden; i++) output[i] += weight * scratch.contribution()[i];
        }
    }

    /**
     * V6.54.15 prefill: first route every token, then group by expert so that
     * only the selected matrices are opened. Preserves token and expert order
     * for deterministic accumulated outputs. CPU-authoritative by default.
     */
    static float[][] executeBatch(KAITensorExecutionRouter router, KAIMoEWeights weights,
                                  float[][] inputs) {
        Objects.requireNonNull(inputs, "inputs");
        if (inputs.length == 0) throw new IllegalArgumentException("Empty MoE prefill");
        KAIMoEConfig config = weights.config();
        int hidden = config.embeddingSize(), count = config.expertCount();
        int k = config.expertUsedCount();
        int[][] ids = new int[inputs.length][];
        float[][] scales = new float[inputs.length][];
        float[][] output = new float[inputs.length][hidden];
        float[][][] contributions = new float[inputs.length][k][hidden];
        KAIMoEWorkspace scratch = new KAIMoEWorkspace();
        scratch.ensure(count, weights.gateExperts().rows(), hidden);
        for (int token = 0; token < inputs.length; token++) {
            if (inputs[token] == null || inputs[token].length != hidden)
                throw new IllegalArgumentException("MoE batch hidden mismatch at token " + token);
            weights.router().moeMatVecInto(router, inputs[token], scratch.logits());
            KAIMoERouter.Selection selection = KAIMoERouter.select(scratch.logits(), k);
            ids[token] = selection.expertIds();
            scales[token] = selection.weights();
        }
        // Group without duplicating token activations or expanding all expert tensors.
        for (int expert = 0; expert < count; expert++) {
            for (int token = 0; token < inputs.length; token++) {
                for (int pick = 0; pick < k; pick++) {
                    if (ids[token][pick] != expert) continue;
                    float[] in = inputs[token];
                    weights.gate(expert).moeMatVecInto(router, in, scratch.gate());
                    weights.up(expert).moeMatVecInto(router, in, scratch.up());
                    for (int i = 0; i < scratch.activation().length; i++) {
                        float g = scratch.gate()[i];
                        scratch.activation()[i] = (float) (g / (1.0 + Math.exp(-(double) g))) * scratch.up()[i];
                    }
                    weights.down(expert).moeMatVecInto(router, scratch.activation(), scratch.contribution());
                    for (int i = 0; i < hidden; i++)
                        contributions[token][pick][i] = scales[token][pick]
                                * config.expertWeightsScale() * scratch.contribution()[i];
                }
            }
        }
        for (int token = 0; token < inputs.length; token++) {
            for (int pick = 0; pick < k; pick++) {
                for (int i = 0; i < hidden; i++) output[token][i] += contributions[token][pick][i];
            }
        }
        return output;
    }
}
