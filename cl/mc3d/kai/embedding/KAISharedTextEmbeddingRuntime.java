package cl.mc3d.kai.embedding;

import cl.mc3d.kai.llama.KAISharedLlamaRuntime;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Dedicated retrieval-only GGUF embedding runtime.
 *
 * <p>This API deliberately exposes no generation method. It uses an independent
 * TEXT_EMBEDDING_GGUF residency identity even though the underlying GGUF forward
 * implementation is shared with KAI's decoder stack. Opening this runtime never
 * opens or selects a General LLM profile.</p>
 */
public final class KAISharedTextEmbeddingRuntime implements AutoCloseable {
    public static final String MODEL_KIND = KAISharedLlamaRuntime.EMBEDDING_MODEL_KIND;
    public static final String VERSION = "v6.54.4";

    public enum Pooling { MEAN, LAST }

    public record Options(int maxTokens, Pooling pooling, boolean normalize, boolean addSpecial) {
        public Options {
            if (maxTokens <= 0) maxTokens = 512;
            pooling = pooling == null ? Pooling.MEAN : pooling;
        }
        public static Options defaults() { return new Options(512, Pooling.MEAN, true, true); }
    }

    public record Result(float[] vector, int tokenCount, int dimensions,
            boolean truncated, Pooling pooling, boolean normalized, long elapsedNanos) {
        public Result {
            if (vector == null || vector.length == 0) throw new IllegalArgumentException("embedding vector is empty");
            vector = vector.clone();
        }
        @Override public float[] vector() { return vector.clone(); }
    }

    private final KAISharedLlamaRuntime delegate;

    private KAISharedTextEmbeddingRuntime(KAISharedLlamaRuntime delegate) {
        this.delegate = Objects.requireNonNull(delegate, "delegate");
    }

    public static KAISharedTextEmbeddingRuntime open(Path gguf) {
        return new KAISharedTextEmbeddingRuntime(KAISharedLlamaRuntime.openEmbedding(gguf));
    }

    public Result embed(String text, Options options) {
        Options o = options == null ? Options.defaults() : options;
        KAISharedLlamaRuntime.EmbeddingPooling p = o.pooling() == Pooling.LAST
                ? KAISharedLlamaRuntime.EmbeddingPooling.LAST
                : KAISharedLlamaRuntime.EmbeddingPooling.MEAN;
        KAISharedLlamaRuntime.EmbeddingResult r = delegate.embed(text,
                new KAISharedLlamaRuntime.EmbeddingOptions(o.maxTokens(), p, o.normalize(), o.addSpecial()));
        return new Result(r.vector(), r.tokenCount(), r.dimensions(), r.truncated(),
                r.pooling() == KAISharedLlamaRuntime.EmbeddingPooling.LAST ? Pooling.LAST : Pooling.MEAN,
                r.normalized(), r.elapsedNanos());
    }

    public boolean evictIfIdle() { return delegate.evictIfIdle(); }

    @Override public void close() { delegate.close(); }
}
