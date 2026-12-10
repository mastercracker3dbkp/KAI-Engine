package cl.mc3d.kai.llama;

import java.util.Objects;
import java.util.function.ToIntFunction;

/**
 * Architecture-independent causal prefill splitter. Invoked only for a
 * context whose architecture adapter explicitly supports continuing logits,
 * KV state and non-KV recurrent state across successive decode() calls.
 *
 * <p>Each sub-batch is decoded through the same KAILlamaRuntime and the same
 * context, never through a second decoder. All input metadata is copied
 * exactly by KAILlamaBatch.slice(). Legacy architectures need not opt in.</p>
 */
public final class KAIPrefillBatchScheduler {
    private KAIPrefillBatchScheduler() { }

    /** A stateful architecture opts in only when it can preserve its session. */
    public interface Continuation {
        /** Begin an isolated logical prefill, accumulating requested logits. */
        void beginChunkedPrefill();
        /** On error, discard partial logits and invalidate an unfinished session. */
        void endChunkedPrefill(boolean success);
    }

    /** Pure arithmetic for portable tests and admission telemetry. */
    public static int chunkCount(int entries, int perCallCapacity) {
        if (entries <= 0 || perCallCapacity <= 0)
            throw new IllegalArgumentException("KAI_PREFILL_INVALID_CHUNK_GEOMETRY");
        return 1 + (entries - 1) / perCallCapacity;
    }

    /**
     * Prevalidate the entire input before the first stateful decode. This
     * guarantees that invalid positions/embeddings in late chunks cannot
     * partially consume a recurrent state or KV cache.
     */
    public static void validate(KAILlamaBatch source, long initialPosition,
            int contextCapacity, int maxSequences, int vocabularySize) {
        Objects.requireNonNull(source, "source");
        int total = source.tokenCount();
        if (total < 1 || initialPosition < 0 || contextCapacity < 1
                || (long) total > (long) contextCapacity - initialPosition)
            throw new IllegalArgumentException("KAI_PREFILL_CONTEXT_EXCEEDED");
        if (maxSequences <= 0 || vocabularySize <= 0)
            throw new IllegalArgumentException("KAI_PREFILL_INVALID_CONTEXT_GEOMETRY");
        int[] axes = source.hasCustomRopePositions() ? new int[4] : null;
        for (int i = 0; i < total; i++) {
            if (source.position(i) != initialPosition + i)
                throw new IllegalArgumentException("KAI_PREFILL_NONCONTIGUOUS_POSITION index=" + i);
            int sequences = source.sequenceCount(i);
            if (sequences < 1 || sequences > maxSequences)
                throw new IllegalArgumentException("KAI_PREFILL_INVALID_SEQUENCE_COUNT index=" + i);
            for (int j = 0; j < sequences; j++) {
                int id = source.sequenceId(i, j);
                if (id < 0 || id >= maxSequences)
                    throw new IllegalArgumentException("KAI_PREFILL_INVALID_SEQUENCE_ID index=" + i);
            }
            if (axes != null) {
                source.copyRopePosition(i, axes);
                for (int v : axes) if (v < 0)
                    throw new IllegalArgumentException("KAI_PREFILL_NEGATIVE_MROPE index=" + i);
            }
            if (source.usesTokens()) {
                int id = source.token(i);
                if (id < 0 || id >= vocabularySize)
                    throw new IllegalArgumentException("KAI_PREFILL_TOKEN_OUT_OF_RANGE index=" + i);
            } else {
                for (int d = 0; d < source.embeddingSize(); d++) {
                    if (!Float.isFinite(source.embedding(i, d)))
                        throw new IllegalArgumentException("KAI_PREFILL_NONFINITE_EMBEDDING index=" + i);
                }
            }
        }
    }

    /** Decode an oversized prompt without replacing or resetting the context. */
    public static int decode(KAILlama runtime, KAILlamaContext context,
            KAILlamaBatch source, Continuation continuation) {
        Objects.requireNonNull(runtime, "runtime");
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(continuation, "continuation");
        int chunkSize = context.batchSize();
        int total = source.tokenCount();
        if (total <= chunkSize)
            throw new IllegalArgumentException("KAI_PREFILL_SPLIT_NOT_NEEDED");
        validate(source, context.position(), context.contextSize(),
                context.maxSequences(), context.model().vocab().size());
        return executeChunks(source, chunkSize, continuation, piece -> {
            try { return runtime.decode(context, piece); }
            finally { runtime.batchFree(piece); }
        });
    }

    /**
     * Transactional, reusable core for all opt-in architecture adapters.
     * Purely splits source metadata and dispatches the same prefill context.
     * Also usable in isolated tests with a deterministic simulated decoder.
     */
    public static int executeChunks(KAILlamaBatch source, int chunkSize,
            Continuation continuation, ToIntFunction<KAILlamaBatch> decoder) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(continuation, "continuation");
        Objects.requireNonNull(decoder, "decoder");
        int total = source.tokenCount();
        int chunks = chunkCount(total, chunkSize);
        boolean success = false;
        Throwable primaryFailure = null;
        System.out.println("[KAI-PREFILL-CHUNKS] stage=BEGIN entries=" + total
                + " capacity=" + chunkSize + " chunks=" + chunks
                + " session=SHARED preserve=MROPE_KV_RECURRENT_LOGITS");
        continuation.beginChunkedPrefill();
        try {
            for (int offset = 0, index = 0; offset < total; index++) {
                int length = Math.min(chunkSize, total - offset);
                // A decoder is allowed to release/clear its slice in a finally
                // block before returning. Derive telemetry from the original,
                // still-live input BEFORE dispatch, never from a freed slice.
                long nextPhysicalPosition = (long) source.position(offset + length - 1) + 1L;
                KAILlamaBatch piece = source.slice(offset, length);
                int result = decoder.applyAsInt(piece);
                if (result != 0) {
                    System.out.println("[KAI-PREFILL-CHUNKS] stage=FAILED chunk="
                            + (index + 1) + "/" + chunks + " code=" + result);
                    return result;
                }
                offset += length;
                System.out.println("[KAI-PREFILL-CHUNKS] stage=CHUNK chunk=" + (index + 1)
                        + "/" + chunks + " entries=" + length + " completed=" + offset
                        + " nextPhysicalPosition=" + nextPhysicalPosition);
            }
            success = true;
            System.out.println("[KAI-PREFILL-CHUNKS] stage=COMPLETE entries=" + total
                    + " chunks=" + chunks);
            return 0;
        } catch (RuntimeException | Error failure) {
            primaryFailure = failure;
            System.out.println("[KAI-PREFILL-CHUNKS] stage=FAILED type="
                    + failure.getClass().getSimpleName() + " reason=" + failure.getMessage());
            throw failure;
        } finally {
            try {
                continuation.endChunkedPrefill(success);
            } catch (RuntimeException | Error cleanup) {
                if (primaryFailure != null) primaryFailure.addSuppressed(cleanup);
                else throw cleanup;
            }
        }
    }
}
