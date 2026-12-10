package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;

/**
 * V6.54.0 real text-embedding inference for Llama-compatible GGUF models.
 *
 * <p>The vector is derived from the model's final-normalized decoder hidden
 * states. No synthetic/hash embedding is used. Semantic quality remains a
 * property of the selected model and its expected query/document prefixes.</p>
 */
final class KAILlamaTextEmbedding {
    private KAILlamaTextEmbedding() { }

    static KAISharedLlamaRuntime.EmbeddingResult embed(
            KAILlamaRuntime llama,
            KAILlamaModel model,
            String text,
            KAISharedLlamaRuntime.EmbeddingOptions options) {
        Objects.requireNonNull(llama, "llama");
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        if (text == null || text.isBlank()) throw new IllegalArgumentException("embedding text is blank");

        long started = System.nanoTime();
        KAILlamaVocab vocab = llama.modelGetVocab(model);
        int[] raw = llama.tokenize(vocab, text, options.addSpecial(), true);
        if (raw.length == 0) throw new IllegalArgumentException("embedding text tokenized to zero tokens");

        int trained = Math.max(1, llama.modelContextTrain(model));
        int max = Math.max(1, Math.min(options.maxTokens(), trained));
        boolean truncated = raw.length > max;
        int[] tokens = truncated ? Arrays.copyOf(raw, max) : raw;

        KAILlamaForwardWeights weights = KAIBasicForwardInferenceEngine.sharedWeightsForCudaPreload(model);
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(new KAICpuFallbackCompute());
        KAILlamaForwardEngine forward = new KAILlamaForwardEngine(router);
        try (KAILlamaDecoderKVCache cache = KAILlamaDecoderKVCache.forWeights(weights.decoder(), tokens.length)) {
            KAILlamaForwardEngine.HiddenBatchResult hidden =
                    forward.forwardHiddenBatch(tokens, 0, weights, cache);
            float[][] rows = hidden.normalizedHiddenStatesInternal();
            int width = rows[0].length;
            float[] vector = new float[width];
            if (options.pooling() == KAISharedLlamaRuntime.EmbeddingPooling.LAST) {
                System.arraycopy(rows[rows.length - 1], 0, vector, 0, width);
            } else {
                double inv = 1.0d / rows.length;
                for (float[] row : rows) {
                    for (int d = 0; d < width; d++) vector[d] += (float) (row[d] * inv);
                }
            }
            if (options.normalize()) l2Normalize(vector);
            return new KAISharedLlamaRuntime.EmbeddingResult(
                    vector, tokens.length, width, truncated,
                    options.pooling(), options.normalize(), System.nanoTime() - started);
        }
    }

    private static void l2Normalize(float[] vector) {
        double sum = 0.0d;
        for (float v : vector) sum += (double) v * (double) v;
        double norm = Math.sqrt(sum);
        if (!(norm > 0.0d) || !Double.isFinite(norm)) {
            throw new IllegalStateException("embedding has invalid L2 norm " + norm);
        }
        float inv = (float) (1.0d / norm);
        for (int i = 0; i < vector.length; i++) vector[i] *= inv;
    }
}
