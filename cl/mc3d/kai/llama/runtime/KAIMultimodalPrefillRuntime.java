package cl.mc3d.kai.llama.runtime;

import java.util.Objects;

/**
 * Opt-in orchestrator for tokenized text and ALREADY-PROJECTED visual tokens.
 * The kernel adapter is responsible for true model-specific M-RoPE/DeepStack,
 * tensor ops and state management. It MUST NOT silently use 1D RoPE for vision.
 * Not a visual encoder and not a replacement for the existing VL production path.
 */
public final class KAIMultimodalPrefillRuntime {
    private KAIMultimodalPrefillRuntime() { }

    public interface Kernel {
        /** Must verify the actually loaded text model and projector, not their filenames. */
        boolean acceptsModel(String modelId);
        boolean supportsMultiaxisPositions();
        boolean acceptsProjector(String modelId, String projectorId);
        float[] embedText(int tokenId);
        /** Calls the shared decoder with the required positional semantics. */
        float[] evaluate(float[] embedding, int physicalPosition,
                KAIMultimodalInputPlan.Position axes);
        /** Discard or poison all sequence state after a partially executed prefill. */
        void abortPartialSequence();
    }
    public record Result(int evaluatedTokens, float[] finalHidden) {
        public Result { finalHidden = finalHidden.clone(); }
        @Override public float[] finalHidden() { return finalHidden.clone(); }
    }

    public static Result prefill(KAIMultimodalInputPlan plan, Kernel kernel) {
        Objects.requireNonNull(plan, "plan");
        Objects.requireNonNull(kernel, "kernel");
        if (!kernel.acceptsModel(plan.modelId()))
            throw new UnsupportedOperationException("MEDIA_MODEL_NOT_BOUND");
        // Fail closed on incomplete positional or projector adapters BEFORE
        // any partial KV/recurrent state can be changed.
        if (plan.requiresMultiaxisPositions() && !kernel.supportsMultiaxisPositions())
            throw new UnsupportedOperationException("MEDIA_MULTIAxis_POSITION_KERNEL_REQUIRED");
        for (var span : plan.spans())
            if (span instanceof KAIMultimodalInputPlan.ProjectedVision vision
                    && !kernel.acceptsProjector(plan.modelId(), vision.projectorId()))
                throw new UnsupportedOperationException("MEDIA_PROJECTOR_NOT_BOUND " + vision.projectorId());
        float[] hidden = null;
        int position = 0;
        boolean touched = false;
        try {
            for (var span : plan.spans()) {
                if (span instanceof KAIMultimodalInputPlan.Text text) {
                    for (int token : text.tokenIds()) {
                        float[] embedding = kernel.embedText(token);
                        touched = true;
                        hidden = evaluate(kernel, embedding, position++, null, plan.embeddingSize());
                    }
                } else if (span instanceof KAIMultimodalInputPlan.ProjectedVision vision) {
                    float[][] projections = vision.embeddings();
                    var axes = vision.positions();
                    for (int i = 0; i < projections.length; i++) {
                        touched = true;
                        hidden = evaluate(kernel, projections[i], position++, axes[i], plan.embeddingSize());
                    }
                }
            }
            return new Result(position, Objects.requireNonNull(hidden, "MEDIA_NO_OUTPUT"));
        } catch (RuntimeException | Error error) {
            if (touched) {
                try { kernel.abortPartialSequence(); }
                catch (RuntimeException | Error abortFailure) { error.addSuppressed(abortFailure); }
            }
            throw error;
        }
    }

    private static float[] evaluate(Kernel kernel, float[] input, int physicalPosition,
            KAIMultimodalInputPlan.Position axes, int expectedWidth) {
        if (input == null || input.length != expectedWidth)
            throw new IllegalArgumentException("MEDIA_EMBEDDING_WIDTH_MISMATCH");
        for (float x : input) if (!Float.isFinite(x))
            throw new IllegalArgumentException("MEDIA_NONFINITE_INPUT");
        float[] result = Objects.requireNonNull(kernel.evaluate(input.clone(), physicalPosition, axes),
                "MEDIA_KERNEL_OUTPUT_NULL");
        if (result.length != expectedWidth)
            throw new IllegalStateException("MEDIA_KERNEL_OUTPUT_WIDTH_MISMATCH");
        for (float x : result) if (!Float.isFinite(x))
            throw new IllegalStateException("MEDIA_NONFINITE_OUTPUT");
        return result.clone();
    }
}
