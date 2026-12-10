package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIBackendKernelBinding;
import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIExecutionSession;
import cl.mc3d.kai.llama.runtime.KAIExecutionBackendCoverage;
import cl.mc3d.kai.llama.runtime.KAITextGenerationRuntime;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * EXPLICIT, CPU-only experimental binding of actual Qwen3.5 text GGUF tensors
 * to the SAME KAILlamaDecoder graph entry and shared generation scheduler.
 * This is selected through the architecture-specific context factory in the
 * existing KAILlamaRuntime. Qwen3-VL, model residency and production CUDA
 * remain unchanged. Unsupported layouts still fail closed.
 *
 * Binding all layers and validating terminal weights happens BEFORE any
 * token is executed. Unsupported layouts throw a specific exception rather
 * than masquerading as Qwen3-VL. Real IQ4_XS 9B numerical certification is
 * still required before this can become a production decoder.
 */
public final class KAIQwen35TextGraphRuntime {
    private static final ValueLayout.OfFloat F32 =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfShort F16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final KAIExecutionGraph graph;
    private final KAIExecutionSession session;
    private final KAIBackendKernelBinding kernels;
    private final KAITextGenerationRuntime.ModelOutput modelOutput;
    private final KAILlamaDecoder sharedDecoder;
    private final int contextSize;
    private final KAIQwen35RopeSchedule ropeSchedule;

    private KAIQwen35TextGraphRuntime(KAIExecutionGraph graph,
            KAIExecutionSession session, KAIBackendKernelBinding kernels,
            KAITextGenerationRuntime.ModelOutput output,
            KAILlamaDecoder decoder, int contextSize, KAIQwen35RopeSchedule ropeSchedule) {
        this.graph=graph;this.session=session;this.kernels=kernels;
        this.modelOutput=output;this.sharedDecoder=decoder;this.contextSize=contextSize;
        this.ropeSchedule=Objects.requireNonNull(ropeSchedule);
    }

    public static KAIQwen35TextGraphRuntime bind(KAILlamaModel model,
            KAITensorExecutionRouter router, int contextSize) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(router, "router");
        if (!KAIQwen35HybridProfile.matches(model.architecture()) || contextSize < 1)
            throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_WRONG_ARCHITECTURE_OR_CONTEXT");
        if (model.contextTrain() > 0 && contextSize > model.contextTrain())
            throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_EXCEEDS_TRAINED_CONTEXT");
        KAIExecutionGraph graph=KAILlamaModelGraphBridge.compile(model);
        KAIQwen35HybridProfile profile=KAIQwen35HybridProfile.inspect(
                model.architecture(),model.metadata());
        KAILlamaWeightMatrix embedding=KAILlamaWeightMatrix.fromModel(model,"token_embd.weight");
        String outputName=model.tensorStore().contains("output.weight")
                ? "output.weight" : "token_embd.weight";
        KAILlamaWeightMatrix output=KAILlamaWeightMatrix.fromModel(model,outputName);
        if (embedding.cols()!=graph.embeddingSize() || output.cols()!=graph.embeddingSize()
                || output.rows()!=embedding.rows() || embedding.rows()!=model.vocab().size())
            throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_EMBEDDING_LOGITS_SHAPE");
        float[] outputNorm=readFinalNorm(model,"output_norm.weight",graph.embeddingSize());
        float epsilon=model.metadataFloat("qwen35.attention.layer_norm_rms_epsilon",1e-6f);
        if (!(epsilon>0f) || !Float.isFinite(epsilon))
            throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_NORM_EPSILON");

        Map<Integer,KAIQwen35DeltaLayer> recurrence=new HashMap<>();
        Map<Integer,KAIQwen35GatedAttentionCpu.KVState> attention=new HashMap<>();
        var recurrentBlocks=KAIQwen35GraphBindings.recurrentFromGGUF(
                model,router,graph,profile,recurrence);
        KAIQwen35RopeSchedule ropeSchedule=new KAIQwen35RopeSchedule();
        var attentionBlocks=KAIQwen35GraphBindings.fullAttentionFromGGUF(
                model,router,graph,contextSize,attention,ropeSchedule);
        KAIExecutionSession session=KAIQwen35GraphBindings.session(graph,recurrence,attention);
        KAIBackendKernelBinding kernels=KAIQwen35GraphBindings.cpu(
                graph,recurrentBlocks,attentionBlocks);
        var coverage=KAIExecutionBackendCoverage.inspect(graph,kernels);
        System.out.println("[KAI-QWEN35-BACKEND] operatorCount="+coverage.operators()
                +" cpu="+coverage.cpuOperators()+" cuda="+coverage.cudaOperators()
                +" selected="+coverage.label()+" realGpuCertification=PENDING");
        KAITextGenerationRuntime.ModelOutput modelOutput=new KAITextGenerationRuntime.ModelOutput() {
            @Override public int vocabularySize() { return embedding.rows(); }
            @Override public float[] embedding(int tokenId) { return embedding.row(tokenId); }
            @Override public float[] logits(float[] finalHidden) {
                if (finalHidden==null || finalHidden.length!=outputNorm.length)
                    throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_HIDDEN_WIDTH");
                double sum=0;
                for(float x:finalHidden) {
                    if(!Float.isFinite(x))throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_NONFINITE_HIDDEN");
                    sum+=(double)x*x;
                }
                float scale=(float)(1.0/Math.sqrt(sum/finalHidden.length+epsilon));
                float[] normalized=new float[finalHidden.length];
                for(int i=0;i<normalized.length;i++)normalized[i]=finalHidden[i]*scale*outputNorm[i];
                return output.matVec(router,normalized);
            }
        };
        // The existing decoder, not a second Qwen3.5-specific token loop.
        return new KAIQwen35TextGraphRuntime(graph,session,kernels,modelOutput,
                new KAILlamaDecoder(router),contextSize,ropeSchedule);
    }

    public KAITextGenerationRuntime.Result generate(int[] prompt, int maxNewTokens,
            KAITextGenerationRuntime.Sampler sampler,
            KAITextGenerationRuntime.StopPolicy stops) {
        return KAITextGenerationRuntime.generate(graph,session,kernels,modelOutput,
                sampler,stops,prompt,maxNewTokens,contextSize,
                (g, input, position, binding, execution) -> {
                    if(position!=session.position())
                        throw new IllegalStateException("QWEN35_TOKEN_POSITION_CHANGED");
                    return evaluateEmbedding(input);
                });
    }
    /** One input token through the SAME graph decoder used by generate(). */
    public float[] evaluateToken(int tokenId) {
        return evaluateToken(tokenId,null);
    }
    public float[] evaluateToken(int tokenId, int[] axes) {
        if (tokenId < 0 || tokenId >= modelOutput.vocabularySize())
            throw new IllegalArgumentException("QWEN35_TOKEN_OUT_OF_VOCAB " + tokenId);
        return evaluateEmbedding(modelOutput.embedding(tokenId),axes);
    }

    /** Qwen3.5 physical position and optional [T,W,H,Z] M-RoPE coordinates. */
    public float[] evaluateEmbedding(float[] embedding) {
        return evaluateEmbedding(embedding,null);
    }
    public float[] evaluateEmbedding(float[] embedding, int[] axes) {
        Objects.requireNonNull(embedding, "embedding");
        if (session.failed()) throw new IllegalStateException("QWEN35_SESSION_REQUIRES_RESET");
        if (session.position() >= contextSize) throw new IllegalArgumentException("QWEN35_CONTEXT_EXCEEDED");
        if (embedding.length != graph.embeddingSize())
            throw new IllegalArgumentException("QWEN35_EMBEDDING_SHAPE");
        for (float v : embedding) if (!Float.isFinite(v))
            throw new IllegalArgumentException("QWEN35_EMBEDDING_NONFINITE");
        int physical=session.position();
        ropeSchedule.prepare(physical,axes);
        try {
            float[] hidden=sharedDecoder.forwardArchitectureGraph(embedding.clone(),physical,
                    graph, session, kernels);
            ropeSchedule.commit(physical);
            return hidden;
        } catch (RuntimeException | Error failure) {
            ropeSchedule.abort();
            session.invalidate();
            throw failure;
        }
    }

    /** Stateful causal layer-major prefill for an architecture-registered
     * linear graph. Preserves all individual physical and 4-axis RoPE slots.
     * No tensor/CUDA fusion is claimed by this scheduler. */
    public float[][] evaluateBatch(float[][] embeddings, int[][] axes) {
        Objects.requireNonNull(embeddings,"embeddings");
        if (embeddings.length<1 || axes==null || axes.length!=embeddings.length
                || session.failed() || (long)session.position()+embeddings.length>contextSize)
            throw new IllegalArgumentException("QWEN35_BATCH_CONTEXT_OR_AXES");
        for (float[] row:embeddings) {
            if(row==null || row.length!=graph.embeddingSize())
                throw new IllegalArgumentException("QWEN35_BATCH_EMBEDDING_SHAPE");
            for(float v:row) if(!Float.isFinite(v))
                throw new IllegalArgumentException("QWEN35_BATCH_EMBEDDING_NONFINITE");
        }
        int start=session.position();
        ropeSchedule.prepareBatch(start,axes);
        try {
            float[][] out=sharedDecoder.forwardArchitectureGraphBatch(embeddings,start,
                    graph,session,kernels);
            ropeSchedule.commitBatch(start,embeddings.length);
            return out;
        } catch(RuntimeException | Error failure) {
            ropeSchedule.abort();
            if (!session.failed()) session.invalidate();
            throw failure;
        }
    }

    /** Shared GGUF token embedding used by batch prefill, not a second decoder. */
    public float[] embedding(int tokenId) {
        if(tokenId<0 || tokenId>=modelOutput.vocabularySize())
            throw new IllegalArgumentException("QWEN35_TOKEN_OUT_OF_VOCAB "+tokenId);
        return modelOutput.embedding(tokenId);
    }

    /** Final norm/output projection; fail-safe if projection fails. */
    public float[] logits(float[] hidden) {
        try {
            float[] output = modelOutput.logits(Objects.requireNonNull(hidden).clone());
            if (output.length != modelOutput.vocabularySize())
                throw new IllegalStateException("QWEN35_LOGITS_SHAPE");
            for (float v : output) if (!Float.isFinite(v))
                throw new IllegalStateException("QWEN35_LOGITS_NONFINITE");
            return output;
        } catch (RuntimeException | Error failure) {
            session.invalidate();
            throw failure;
        }
    }

    public void invalidate() { ropeSchedule.abort(); session.invalidate(); }
    public boolean failed() { return session.failed(); }
    public int vocabularySize() { return modelOutput.vocabularySize(); }
    public void reset() { session.clear(); ropeSchedule.clear(); }
    public int position() { return session.position(); }
    public KAIExecutionGraph graph() { return graph; }

    private static float[] readFinalNorm(KAILlamaModel model,String name,int size) {
        KAITensor tensor=model.tensorStore().tensor(name);
        if(tensor.dimensions()!=1 || tensor.elementCount()!=size)
            throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_OUTPUT_NORM_SHAPE");
        MemorySegment segment=model.tensorSegment(tensor);
        float[] out=new float[size];
        for(int i=0;i<size;i++) {
            out[i]=switch(tensor.type()) {
                case F32 -> segment.get(F32,(long)i*4);
                case F16 -> Float.float16ToFloat(segment.get(F16,(long)i*2));
                case BF16 -> Float.intBitsToFloat((segment.get(F16,(long)i*2)&0xffff)<<16);
                default -> throw new UnsupportedOperationException("QWEN35_TEXT_GRAPH_NORM_TYPE "+tensor.type());
            };
            if(!Float.isFinite(out[i]))throw new IllegalArgumentException("QWEN35_TEXT_GRAPH_NONFINITE_NORM");
        }
        return out;
    }
}
