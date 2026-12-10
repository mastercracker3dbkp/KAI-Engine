package cl.mc3d.kai.llama.runtime;

import java.util.Arrays;
import java.util.Objects;

/**
 * Opt-in, architecture-neutral autoregressive scheduler. The registered graph
 * remains the only decoder; embedding, final norm/logits and sampling are
 * supplied by the model-specific adapters. It DOES NOT certify an architecture,
 * load weights, or alter the production decode/prefill/resident CUDA scheduler.
 *
 * Crucially, a chosen next token is not evaluated until it becomes the input
 * for the following sampling step. The session position counts EVALUATED input
 * tokens, rather than returned tokens.
 */
public final class KAITextGenerationRuntime {
    private KAITextGenerationRuntime() { }

    public interface ModelOutput {
        int vocabularySize();
        float[] embedding(int tokenId);
        /** Includes the model's final normalization and output projection. */
        float[] logits(float[] finalHidden);
    }
    public interface Sampler {
        int select(float[] logits);
        /** Called only for a valid selected token, at most once per step. */
        default void accept(int tokenId) { }
    }
    public interface StopPolicy { boolean isStopToken(int tokenId); }

    /** Shared decoder entry, allows the existing KAILlamaDecoder graph method
     * to own execution without duplicating token scheduling. */
    @FunctionalInterface
    public interface TokenExecutor {
        float[] execute(KAIExecutionGraph graph, float[] input, int position,
                KAIExecutionGraphExecutor.KernelBinding kernels, KAIExecutionSession session);
    }

    public record Result(int[] promptTokens, int[] generatedTokens,
                         boolean endedByStopToken, int evaluatedTokens, int finalPosition) {
        public Result {
            promptTokens = promptTokens.clone();
            generatedTokens = generatedTokens.clone();
        }
        @Override public int[] promptTokens() { return promptTokens.clone(); }
        @Override public int[] generatedTokens() { return generatedTokens.clone(); }
    }

    /**
     * Each graph execution is a stateful transaction through KAIExecutionSession;
     * an exception after any kernel runs taints the session rather than silently
     * replaying potentially mutated CPU/CUDA states. The caller owns session,
     * sampler lifetime and any model-specific tokens for BOS/EOS.
     */
    public static Result generate(KAIExecutionGraph graph, KAIExecutionSession session,
            KAIExecutionGraphExecutor.KernelBinding kernels, ModelOutput model,
            Sampler sampler, StopPolicy stops, int[] prompt,
            int maxNewTokens, int maxEvaluatedTokens) {
        return generate(graph, session, kernels, model, sampler, stops,
                prompt, maxNewTokens, maxEvaluatedTokens, KAIExecutionGraphExecutor::execute);
    }

    public static Result generate(KAIExecutionGraph graph, KAIExecutionSession session,
            KAIExecutionGraphExecutor.KernelBinding kernels, ModelOutput model,
            Sampler sampler, StopPolicy stops, int[] prompt,
            int maxNewTokens, int maxEvaluatedTokens, TokenExecutor decoder) {
        Objects.requireNonNull(decoder, "decoder");
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(kernels, "kernels");
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(sampler, "sampler");
        Objects.requireNonNull(stops, "stops");
        Objects.requireNonNull(prompt, "prompt");
        if (prompt.length == 0 || maxNewTokens < 0 || maxEvaluatedTokens <= 0
                || session.position() != 0 || session.failed())
            throw new IllegalArgumentException("GRAPH_GENERATION_INVALID_CONFIGURATION");
        if (model.vocabularySize() <= 0)
            throw new IllegalArgumentException("GRAPH_GENERATION_VOCAB_INVALID");
        // Prompt preflight is independent of mutable state. Last selected token
        // is returned without evaluation, so total evaluated <= prompt+new-1.
        long required = (long) prompt.length + Math.max(0, maxNewTokens - 1);
        if (required > maxEvaluatedTokens)
            throw new IllegalArgumentException("GRAPH_GENERATION_CONTEXT_EXCEEDED");
        for (int token : prompt) validateToken(token, model.vocabularySize());
        if (maxNewTokens == 0)
            return new Result(prompt, new int[0], false, 0, session.position());
        try {
            float[] hidden = null;
            for (int i = 0; i < prompt.length; i++) {
                hidden = evaluate(graph, session, kernels, model, prompt[i], decoder);
            }
            int[] generated = new int[maxNewTokens];
            int count = 0;
            boolean stopped = false;
            while (count < maxNewTokens) {
                float[] logits = Objects.requireNonNull(model.logits(hidden.clone()),
                        "GRAPH_GENERATION_LOGITS_NULL");
                if (logits.length != model.vocabularySize())
                    throw new IllegalStateException("GRAPH_GENERATION_LOGITS_WIDTH_MISMATCH");
                finite(logits, "GRAPH_GENERATION_LOGITS_NONFINITE");
                int token = sampler.select(logits.clone());
                validateToken(token, model.vocabularySize());
                generated[count++] = token;
                sampler.accept(token);
                if (stops.isStopToken(token)) { stopped = true; break; }
                if (count < maxNewTokens)
                    hidden = evaluate(graph, session, kernels, model, token, decoder);
            }
            return new Result(prompt, Arrays.copyOf(generated, count),
                    stopped, session.position(), session.position());
        } catch (RuntimeException | Error ex) {
            // Unlike the graph kernels, model logits and samplers execute outside
            // session.commit(). They must not leave a reusable partial request.
            session.invalidate();
            throw ex;
        }
    }

    private static float[] evaluate(KAIExecutionGraph graph, KAIExecutionSession session,
            KAIExecutionGraphExecutor.KernelBinding kernels, ModelOutput model,
            int tokenId, TokenExecutor decoder) {
        float[] embedding = Objects.requireNonNull(model.embedding(tokenId),
                "GRAPH_GENERATION_EMBEDDING_NULL");
        if (embedding.length != graph.embeddingSize())
            throw new IllegalStateException("GRAPH_GENERATION_EMBEDDING_WIDTH_MISMATCH");
        finite(embedding, "GRAPH_GENERATION_EMBEDDING_NONFINITE");
        return decoder.execute(graph, embedding.clone(),
                session.position(), kernels, session);
    }
    private static void validateToken(int token, int vocabSize) {
        if (token < 0 || token >= vocabSize)
            throw new IllegalArgumentException("GRAPH_GENERATION_TOKEN_OUT_OF_VOCAB " + token);
    }
    private static void finite(float[] values, String message) {
        for (float v : values) if (!Float.isFinite(v))
            throw new IllegalArgumentException(message);
    }
}
