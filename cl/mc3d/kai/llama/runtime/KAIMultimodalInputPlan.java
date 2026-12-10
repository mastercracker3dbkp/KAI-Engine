package cl.mc3d.kai.llama.runtime;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Immutable, architecture-neutral *prefill contract*. A visual span contains
 * PROJECTED language-width embeddings returned by a real, model-matched visual
 * encoder. No pixel-to-embedding calculation is fabricated here. Positional
 * coordinates are carried without pretending a 1D-token graph applies M-RoPE.
 */
public final class KAIMultimodalInputPlan {
    public enum VisualKind { IMAGE, VIDEO_FRAME }
    public record Position(int temporal, int height, int width) {
        public Position {
            if (temporal < 0 || height < 0 || width < 0)
                throw new IllegalArgumentException("MEDIA_POSITION_NEGATIVE");
        }
    }
    public sealed interface Span permits Text, ProjectedVision { int tokenCount(); }
    public record Text(int[] tokenIds) implements Span {
        public Text {
            Objects.requireNonNull(tokenIds, "tokenIds");
            if (tokenIds.length == 0) throw new IllegalArgumentException("MEDIA_EMPTY_TEXT");
            tokenIds = tokenIds.clone();
            for (int t : tokenIds) if (t < 0)
                throw new IllegalArgumentException("MEDIA_INVALID_TOKEN");
        }
        @Override public int[] tokenIds() { return tokenIds.clone(); }
        @Override public int tokenCount() { return tokenIds.length; }
    }
    public record ProjectedVision(VisualKind kind, String assetId, String projectorId,
            String modelId, long timestampUs, float[][] embeddings, Position[] positions)
            implements Span {
        public ProjectedVision {
            Objects.requireNonNull(kind, "kind");
            if (assetId == null || assetId.isBlank() || projectorId == null || projectorId.isBlank()
                    || modelId == null || modelId.isBlank())
                throw new IllegalArgumentException("MEDIA_PROJECTION_ID_MISSING");
            if (timestampUs < 0 || (kind == VisualKind.IMAGE && timestampUs != 0))
                throw new IllegalArgumentException("MEDIA_TIMESTAMP_INVALID");
            Objects.requireNonNull(embeddings, "embeddings");
            Objects.requireNonNull(positions, "positions");
            if (embeddings.length == 0 || embeddings.length != positions.length)
                throw new IllegalArgumentException("MEDIA_TOKENS_OR_POSITION_MISMATCH");
            embeddings = deepCopy(embeddings);
            positions = positions.clone();
            for (int i = 0; i < positions.length; i++) {
                Objects.requireNonNull(positions[i], "media position");
                if (embeddings[i] == null || embeddings[i].length == 0)
                    throw new IllegalArgumentException("MEDIA_EMBEDDING_EMPTY");
                for (float value : embeddings[i]) if (!Float.isFinite(value))
                    throw new IllegalArgumentException("MEDIA_EMBEDDING_NONFINITE");
            }
        }
        @Override public int tokenCount() { return embeddings.length; }
        @Override public float[][] embeddings() { return deepCopy(embeddings); }
        @Override public Position[] positions() { return positions.clone(); }
    }
    private final String modelId;
    private final int embeddingSize;
    private final List<Span> spans;
    private final int totalTokens;

    /**
     * The model identity is a caller-controlled ID for the loaded GGUF; the
     * projector/encoder must be authenticated separately by the real loader.
     */
    public KAIMultimodalInputPlan(String modelId, int embeddingSize, List<? extends Span> spans,
            int maxPrefillTokens) {
        if (modelId == null || modelId.isBlank() || embeddingSize <= 0
                || maxPrefillTokens <= 0 || spans == null || spans.isEmpty())
            throw new IllegalArgumentException("MEDIA_PLAN_INVALID");
        this.modelId = modelId;
        this.embeddingSize = embeddingSize;
        ArrayList<Span> copied = new ArrayList<>();
        int count = 0;
        java.util.Map<String, Long> lastVideoTimestamp = new java.util.HashMap<>();
        for (Span span : spans) {
            Objects.requireNonNull(span, "span");
            if (span instanceof ProjectedVision visual) {
                if (!modelId.equals(visual.modelId()))
                    throw new IllegalArgumentException("MEDIA_MODEL_ID_MISMATCH");
                for (float[] vector : visual.embeddings()) if (vector.length != embeddingSize)
                    throw new IllegalArgumentException("MEDIA_PROJECTION_WIDTH_MISMATCH");
                if (visual.kind() == VisualKind.VIDEO_FRAME) {
                    Long previous = lastVideoTimestamp.put(visual.assetId(), visual.timestampUs());
                    if (previous != null && visual.timestampUs() <= previous)
                        throw new IllegalArgumentException("MEDIA_VIDEO_PTS_NOT_ASCENDING");
                }
            }
            count = Math.addExact(count, span.tokenCount());
            if (count > maxPrefillTokens)
                throw new IllegalArgumentException("MEDIA_PREFILL_BUDGET_EXCEEDED");
            copied.add(span);
        }
        this.totalTokens = count;
        this.spans = List.copyOf(copied);
    }
    public String modelId() { return modelId; }
    public int embeddingSize() { return embeddingSize; }
    public int totalTokens() { return totalTokens; }
    public List<Span> spans() { return spans; }
    public boolean hasVisualTokens() {
        return spans.stream().anyMatch(s -> s instanceof ProjectedVision);
    }
    public boolean requiresMultiaxisPositions() { return hasVisualTokens(); }
    private static float[][] deepCopy(float[][] data) {
        float[][] out = new float[data.length][];
        for (int i = 0; i < data.length; i++)
            out[i] = Objects.requireNonNull(data[i], "embedding").clone();
        return out;
    }
}
