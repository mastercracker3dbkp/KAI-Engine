package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Architecture adapter installed in the existing KAILlamaRuntime lifecycle.
 * This is NOT a second decoder: each evaluated token is executed by
 * KAILlamaDecoder.forwardArchitectureGraph through the common graph scheduler.
 *
 * Scope: one-sequence causal execution, 4-axis M-RoPE, layer-major Batch-N
 * with certified per-tensor CUDA admission and CPU-only composite operators.
 * End-to-end GGUF logits, real video and fused recurrent CUDA are NOT certified.
 * Any unrecognized tensor/operation fails during bind/preflight;
 * no conventional KV-only fallback may run for a hybrid model.
 */
public final class KAIQwen35HybridInferenceEngine implements KAILlamaInferenceEngine {
    private KAIQwen35HybridInferenceEngine() { }
    private static final KAIQwen35HybridInferenceEngine INSTANCE = new KAIQwen35HybridInferenceEngine();

    /** Factory used by the GGUF architecture context registry. */
    public static KAIArchitectureContextRegistry.Resources create(KAILlamaModel model,
            KAILlamaContextParams params, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(params, "params");
        Objects.requireNonNull(compute, "compute");
        if (params.maxSequences != 1)
            throw new UnsupportedOperationException("QWEN35_TEXT_ONLY_ONE_SEQUENCE");
        if (params.contextSize < 1 || params.batchSize < 1 || params.microBatchSize < 1)
            throw new IllegalArgumentException("QWEN35_INVALID_CONTEXT_PARAMS");
        KAIExecutionGraph graph = KAILlamaModelGraphBridge.compile(model);
        long recurrence = graph.nodes().stream().filter(
                node -> node.state() == KAIExecutionGraph.StateKind.RECURRENT).count();
        long attention = graph.nodes().stream().filter(
                node -> node.state() == KAIExecutionGraph.StateKind.KV_CACHE).count();
        if (recurrence == 0 || attention == 0)
            throw new UnsupportedOperationException("QWEN35_HYBRID_LAYER_TOPOLOGY_INVALID");
        // Binding all GGUF tensors happens before opening any context or
        // creating an execution state visible to the caller.
        KAIQwen35TextGraphRuntime text = KAIQwen35TextGraphRuntime.bind(model,
                new KAITensorExecutionRouter(compute), params.contextSize);
        if (text.graph().nodes().size() != graph.nodes().size())
            throw new IllegalStateException("QWEN35_GRAPH_BINDING_TOPOLOGY_MISMATCH");
        var cache = new HybridMemory(text, params.contextSize, model, graph);
        var state = new HybridState(text);
        System.out.println("[KAI-ARCH-CONTEXT] route=SHARED_GRAPH architecture=" + model.architecture()
                + " layers=" + graph.nodes().size() + " recurrent=" + recurrence
                + " attention=" + attention + " context=" + params.contextSize
                + " graphBackend=CPU_REFERENCE realModelNumericalCertification=PENDING");
        return new KAIArchitectureContextRegistry.Resources(cache, state);
    }

    /** Immutable GGUF/graph-based memory geometry for context admission. */
    public record MemoryGeometry(int fullAttentionLayers, int kvHeads,
            int headDim, long recurrentFixedBytes) { }

    public static MemoryGeometry memoryGeometry(KAILlamaModel model) {
        var graph = KAILlamaModelGraphBridge.compile(model);
        var profile = KAIQwen35HybridProfile.inspect(model.architecture(), model.metadata());
        int full = 0, recurrent = 0;
        for (var node : graph.nodes()) {
            if (node.state() == KAIExecutionGraph.StateKind.KV_CACHE) full++;
            else if (node.state() == KAIExecutionGraph.StateKind.RECURRENT) recurrent++;
        }
        if (full == 0 || recurrent == 0 || profile.innerSize() % profile.timeStepRank() != 0)
            throw new IllegalArgumentException("QWEN35_MEMORY_GRAPH_GEOMETRY");
        int heads = model.metadataInt("qwen35.attention.head_count_kv",
                model.metadataInt("qwen35.attention.head_count", 0));
        int keyDim = model.metadataInt("qwen35.attention.key_length", 0);
        int valueDim = model.metadataInt("qwen35.attention.value_length", keyDim);
        if (heads <= 0 || keyDim <= 0 || valueDim != keyDim)
            throw new UnsupportedOperationException("QWEN35_MEMORY_ATTENTION_GEOMETRY_UNSUPPORTED");
        // Persistent DeltaNet state [value heads,key dim,value dim] plus causal
        // convolution history. It does NOT grow with prompt token count.
        long valueHeadDim = profile.innerSize() / profile.timeStepRank();
        long recurrentMatrix = Math.multiplyExact(Math.multiplyExact(
                (long) profile.timeStepRank(), (long) profile.stateSize()), valueHeadDim);
        long convChannels = Math.addExact(2L * profile.groups() * profile.stateSize(),
                (long) profile.innerSize());
        long perLayerFloats = Math.addExact(recurrentMatrix,
                Math.multiplyExact(convChannels, (long) profile.convolutionKernel()));
        long recurrentBytes = Math.multiplyExact(Math.multiplyExact(
                (long) recurrent, perLayerFloats), (long) Float.BYTES);
        return new MemoryGeometry(full, heads, keyDim, recurrentBytes);
    }

    @Override public KAIKVCache createKVCache(KAILlamaModel model,
            KAILlamaContextParams params, PhoenixGpuCompute compute) {
        throw new UnsupportedOperationException("QWEN35_CREATE_CONTEXT_THROUGH_ARCH_REGISTRY");
    }
    @Override public KAIContextState createContextState(KAILlamaModel model,
            KAILlamaContextParams params, PhoenixGpuCompute compute) {
        throw new UnsupportedOperationException("QWEN35_CREATE_CONTEXT_THROUGH_ARCH_REGISTRY");
    }
    @Override public int encode(KAILlamaContext context, KAILlamaBatch batch,
            PhoenixGpuCompute compute) { return -1; }

    @Override public int decode(KAILlamaContext context, KAILlamaBatch batch,
            PhoenixGpuCompute compute) {
        Objects.requireNonNull(context); Objects.requireNonNull(batch);
        HybridState state = requireState(context);
        HybridMemory cache = requireCache(context);
        // Validate the WHOLE batch before any stateful recurrent operation.
        if (state.closed || cache.closed || state.text.failed())
            throw new IllegalStateException("QWEN35_CONTEXT_REQUIRES_RESET_OR_IS_CLOSED");
        int count = batch.tokenCount();
        if (count < 1 || count > context.batchSize()
                || (long) state.text.position() + count > cache.capacity())
            throw new IllegalArgumentException("QWEN35_BATCH_CAPACITY_EXCEEDED");
        if (batch.usesEmbeddings() && batch.embeddingSize() != context.model().embeddingSize())
            throw new IllegalArgumentException("QWEN35_BATCH_EMBEDDING_WIDTH");
        int start = state.text.position();
        for (int i = 0; i < count; i++) {
            if (batch.position(i) != start + i)
                throw new IllegalArgumentException("QWEN35_BATCH_NONCONTIGUOUS_POSITION " + i);
            if (batch.sequenceCount(i) != 1 || batch.sequenceId(i, 0) != 0)
                throw new UnsupportedOperationException("QWEN35_TEXT_ONLY_SINGLE_SEQUENCE_ID_0");
            if (batch.hasCustomRopePositions()) {
                int[] axes=new int[4];
                batch.copyRopePosition(i,axes);
                for(int axis:axes) if(axis<0)
                    throw new IllegalArgumentException("QWEN35_BATCH_MROPE_NEGATIVE");
            }
            if (batch.usesTokens()) {
                int token = batch.token(i);
                if (token < 0 || token >= state.text.vocabularySize())
                    throw new IllegalArgumentException("QWEN35_BATCH_TOKEN_OUT_OF_RANGE " + token);
            } else {
                for (int d = 0; d < batch.embeddingSize(); d++)
                    if (!Float.isFinite(batch.embedding(i, d)))
                        throw new IllegalArgumentException("QWEN35_BATCH_NONFINITE_EMBEDDING");
            }
        }
        // A prefill continuation can contain nonterminal chunks without any
        // logits requests. Retain requested logits across those chunks and
        // expose them only after the whole logical prompt is complete.
        if (!state.chunkedPrefill) state.logits.clear();
        state.markPending();
        try {
            final long prefillStartedNs = System.nanoTime();
            if (count > 1)
                System.out.println("[KAI-QWEN35-DECODER] stage=BATCH_BEGIN entries=" + count
                        + " startPhysical=" + start + " architecture=HYBRID_LAYER_MAJOR_BATCH_N");
            if (count > 1) {
                float[][] embeddings=new float[count][];
                int[][] allAxes=new int[count][];
                for(int i=0;i<count;i++) {
                    if(batch.hasCustomRopePositions()) {
                        allAxes[i]=new int[4];
                        batch.copyRopePosition(i,allAxes[i]);
                    }
                    if(batch.usesTokens()) embeddings[i]=state.text.embedding(batch.token(i));
                    else {
                        embeddings[i]=new float[batch.embeddingSize()];
                        batch.copyEmbedding(i,embeddings[i]);
                    }
                }
                System.out.println("[KAI-QWEN35-DECODER] stage=LAYER_MAJOR_BEGIN rows="+count
                        +" layers="+state.text.graph().nodes().size()
                        +" fusedDeltaCuda=false tensorBatchKernels=GGUF_BATCH_N_PER_TYPE");
                float[][] outputs=state.text.evaluateBatch(embeddings,allAxes);
                for(int i=0;i<count;i++)if(batch.outputLogits(i))
                    state.logits.add(state.text.logits(outputs[i]));
                System.out.println("[KAI-QWEN35-DECODER] stage=LAYER_MAJOR_COMPLETE rows="+count
                        +" physical="+state.text.position()
                        +" elapsedMs="+((System.nanoTime()-prefillStartedNs)/1_000_000L));
                return 0;
            }
            for (int i = 0; i < count; i++) {
                float[] hidden;
                int[] axes=null;
                if(batch.hasCustomRopePositions()) {
                    axes=new int[4];
                    batch.copyRopePosition(i,axes);
                }
                if (batch.usesTokens()) {
                    hidden = state.text.evaluateToken(batch.token(i),axes);
                } else {
                    float[] input = new float[batch.embeddingSize()];
                    batch.copyEmbedding(i, input);
                    hidden = state.text.evaluateEmbedding(input,axes);
                }
                if (batch.outputLogits(i)) state.logits.add(state.text.logits(hidden));
                if (count > 1 && (i == 0 || (i + 1) % 16 == 0 || i + 1 == count))
                    System.out.println("[KAI-QWEN35-DECODER] stage=BATCH_PROGRESS processed="
                            + (i + 1) + "/" + count + " physical=" + (start + i + 1)
                            + " elapsedMs=" + ((System.nanoTime()-prefillStartedNs)/1_000_000L));
            }
            return 0;
        } catch (RuntimeException | Error failed) {
            state.text.invalidate();
            state.logits.clear();
            throw failed;
        } finally {
            state.markCompleted();
        }
    }

    @Override public float[] getLogits(KAILlamaContext context) {
        return requireState(context).lastLogits();
    }
    @Override public float[] getLogits(KAILlamaContext context, int index) {
        HybridState state = requireState(context);
        return index < 0 ? state.lastLogits() : state.logits(index);
    }
    @Override public void synchronize(KAILlamaContext context, PhoenixGpuCompute compute) {
        // The graph currently owns CPU reference operators. Do not call the
        // graphics/GPU compatibility object or infer CUDA certification.
        requireState(context).markCompleted();
    }
    @Override public boolean supportsEncode() { return false; }
    @Override public boolean supportsDecode() { return true; }
    @Override public boolean usesGpu() { return false; }

    private static HybridState requireState(KAILlamaContext context) {
        if (!(context.state() instanceof HybridState state))
            throw new IllegalArgumentException("QWEN35_CONTEXT_STATE_MISMATCH");
        if (state.closed) throw new IllegalStateException("QWEN35_CONTEXT_CLOSED");
        return state;
    }
    private static HybridMemory requireCache(KAILlamaContext context) {
        if (!(context.kvCache() instanceof HybridMemory cache))
            throw new IllegalArgumentException("QWEN35_CONTEXT_MEMORY_MISMATCH");
        if (cache.closed) throw new IllegalStateException("QWEN35_CONTEXT_CLOSED");
        return cache;
    }

    /** A compatibility surface for KAIKVCache; physical KV exists only in
     * full-attention nodes while recurrent state is held by the same session. */
    private static final class HybridMemory implements KAIKVCache {
        private final KAIQwen35TextGraphRuntime text;
        private final int capacity, heads, dim, fullAttentionLayers;
        private boolean closed;
        private HybridMemory(KAIQwen35TextGraphRuntime text, int cap,
                KAILlamaModel model, KAIExecutionGraph graph) {
            this.text = text; capacity = cap;
            fullAttentionLayers = (int) graph.nodes().stream().filter(
                    n -> n.state() == KAIExecutionGraph.StateKind.KV_CACHE).count();
            heads = model.metadataInt("qwen35.attention.head_count_kv",
                    model.metadataInt("qwen35.attention.head_count", 1));
            dim = model.metadataInt("qwen35.attention.value_length",
                    model.metadataInt("qwen35.attention.key_length", 128));
        }
        private void check() { if (closed) throw new IllegalStateException("QWEN35_KV_CLOSED"); }
        @Override public KAIKVType keyType() { return KAIKVType.F32; }
        @Override public KAIKVType valueType() { return KAIKVType.F32; }
        @Override public long capacity() { return capacity; }
        @Override public int maxSequences() { return 1; }
        @Override public long usedPositions() { check(); return text.position(); }
        @Override public long usedPositions(int sequenceId) { checkSequence(sequenceId); return usedPositions(); }
        @Override public KAITensorLocation location() { return KAITensorLocation.RAM; }
        @Override public long keyBytes() {
            check(); return (long) fullAttentionLayers * heads * dim * 4L * text.position();
        }
        @Override public long valueBytes() { return keyBytes(); }
        @Override public void reserve(int sequenceId, long position, int count) {
            checkSequence(sequenceId); check();
            if (count <= 0 || position != text.position() || position + count > capacity)
                throw new IllegalArgumentException("QWEN35_MEMORY_RESERVATION_INVALID");
        }
        @Override public void commit(int sequenceId, long position, int count) {
            checkSequence(sequenceId); check();
            // Position is advanced atomically by the shared graph session.
            // A separate KV commit would desynchronize recurrent and KV layers.
            if (count < 1 || position < 0 || position + count != text.position())
                throw new IllegalStateException("QWEN35_MEMORY_GRAPH_COMMIT_REQUIRED");
        }
        @Override public void clearSequence(int sequenceId) { checkSequence(sequenceId); clear(); }
        @Override public void remove(int sequenceId, long from, long to) {
            checkSequence(sequenceId);
            throw new UnsupportedOperationException("QWEN35_RECURRENT_STATE_CANNOT_PARTIALLY_ROLLBACK");
        }
        @Override public void copySequence(int fromSeq,int toSeq,long from,long to) {
            throw new UnsupportedOperationException("QWEN35_RECURRENT_STATE_BRANCH_NOT_IMPLEMENTED");
        }
        @Override public void clear() { check(); text.reset(); }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() { closed = true; }
        private static void checkSequence(int seq) {
            if (seq != 0) throw new UnsupportedOperationException("QWEN35_SINGLE_SEQUENCE_ONLY");
        }
    }

    private static final class HybridState implements KAIArchitectureBoundState,
            KAIPrefillBatchScheduler.Continuation {
        private final KAIQwen35TextGraphRuntime text;
        private final List<float[]> logits = new ArrayList<>();
        private boolean pending, closed, chunkedPrefill;
        private HybridState(KAIQwen35TextGraphRuntime text) { this.text = text; }
        @Override public void beginChunkedPrefill() {
            check();
            if (chunkedPrefill || pending || text.failed())
                throw new IllegalStateException("QWEN35_CHUNKED_PREFILL_STATE_UNAVAILABLE");
            logits.clear();
            chunkedPrefill = true;
        }
        @Override public void endChunkedPrefill(boolean success) {
            if (!chunkedPrefill) return;
            chunkedPrefill = false;
            if (!success) {
                logits.clear();
                text.invalidate();
            }
        }
        private void check() { if(closed)throw new IllegalStateException("QWEN35_STATE_CLOSED"); }
        @Override public KAILlamaInferenceEngine inferenceEngine() { return INSTANCE; }
        @Override public long usedBytes() {
            check();long size=0;for(float[] row:logits)size+=(long)row.length*4L;return size;
        }
        @Override public long capacityBytes() { return usedBytes(); }
        @Override public int logitsCount() { check(); return logits.size(); }
        @Override public int logitsSize() { check(); return text.vocabularySize(); }
        @Override public float[] logits(int index) { check(); return logits.get(index).clone(); }
        @Override public boolean hasPendingWork() { check(); return pending; }
        @Override public void markPending() { check(); pending = true; }
        @Override public void markCompleted() { check(); pending = false; }
        @Override public void reset() { check(); logits.clear(); pending = false; chunkedPrefill = false; }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() { logits.clear(); pending = false; chunkedPrefill = false; closed = true; }
    }
}
