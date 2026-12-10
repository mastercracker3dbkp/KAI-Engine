package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Opt-in GGUF binding for Qwen3.5 gated full-attention (text-only CPU).
 * Requires an interleaved Q/G projection with 2 * nHeads * headDim outputs.
 * No fallback to the Qwen3-VL attention layout or to incompatible fused data.
 */
public final class KAIQwen35GatedAttentionGGUFWeights {
    private static final ValueLayout.OfFloat F32 =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfShort F16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private KAIQwen35GatedAttentionGGUFWeights() { }

    public static KAIQwen35GatedAttentionCpu.Weights load(
            KAILlamaModel model, KAITensorExecutionRouter router, int layer) {
        Objects.requireNonNull(model); Objects.requireNonNull(router);
        if (!KAIQwen35HybridProfile.matches(model.architecture())
                || layer < 0 || layer >= model.layerCount())
            throw new IllegalArgumentException("QWEN35_GATED_ATTN_WRONG_MODEL_OR_LAYER");
        String prefix = "blk." + layer + ".";
        int embedding = model.embeddingSize();
        int heads = model.metadataInt("qwen35.attention.head_count", 0);
        int kvHeads = model.metadataInt("qwen35.attention.head_count_kv", heads);
        if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0)
            throw new IllegalArgumentException("QWEN35_GATED_ATTN_INVALID_HEAD_COUNT");
        KAIQwen35DeltaLayer.Projection queryGate = projection(model,router,prefix+"attn_q.weight");
        int projected = queryGate.output();
        if (projected % (2 * heads) != 0)
            throw new IllegalArgumentException("QWEN35_GATED_QUERY_PROJECTION_LENGTH");
        int headDim = projected / (2 * heads);
        int keyDim = model.metadataInt("qwen35.attention.key_length", headDim);
        int valueDim = model.metadataInt("qwen35.attention.value_length", headDim);
        if (keyDim != headDim || valueDim != headDim)
            throw new UnsupportedOperationException("QWEN35_GATED_ATTN_UNEQUAL_HEAD_DIMENSIONS");
        int rope = KAIQwen35Mrope.rotaryDimensions(model.metadata(), headDim);
        float eps = model.metadataFloat("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
        float ropeBase = model.metadataFloat("qwen35.rope.freq_base", 1e6f);
        return new KAIQwen35GatedAttentionCpu.Weights(
                embedding,heads,kvHeads,headDim,rope,eps,ropeBase,true,
                queryGate,
                projection(model,router,prefix+"attn_k.weight"),
                projection(model,router,prefix+"attn_v.weight"),
                projection(model,router,prefix+"attn_output.weight"),
                vector(model,prefix+"attn_q_norm.weight",headDim),
                vector(model,prefix+"attn_k_norm.weight",headDim));
    }

    private static KAIQwen35DeltaLayer.Projection projection(KAILlamaModel model,
            KAITensorExecutionRouter router, String name) {
        KAILlamaWeightMatrix m = KAILlamaWeightMatrix.fromModel(model,name);
        return new KAIQwen35DeltaLayer.Projection(m.cols(),m.rows(),
                new KAIQwen35DeltaLayer.BatchOperator() {
                    @Override public float[] apply(float[] input) { return m.matVec(router,input); }
                    @Override public float[][] applyBatch(float[][] input) {
                        try (var result=m.matBatchMeasured(router,input)) {
                            return result.output(); // no pooled workspace; caller owns rows
                        }
                    }
                });
    }
    private static float[] vector(KAILlamaModel model,String name,int expected) {
        KAITensor tensor=model.tensorStore().tensor(name);
        if(tensor.dimensions()!=1 || tensor.elementCount()!=expected)
            throw new IllegalArgumentException("QWEN35_GATED_NORM_SHAPE "+name);
        MemorySegment segment=model.tensorSegment(tensor);
        float[] out=new float[expected];
        for(int i=0;i<expected;i++) {
            out[i]=switch(tensor.type()) {
                case F32 -> segment.get(F32,(long)i*4);
                case F16 -> Float.float16ToFloat(segment.get(F16,(long)i*2));
                case BF16 -> Float.intBitsToFloat((segment.get(F16,(long)i*2)&0xffff)<<16);
                default -> throw new UnsupportedOperationException("QWEN35_GATED_NORM_TYPE "+name);
            };
            if(!Float.isFinite(out[i])) throw new IllegalArgumentException("QWEN35_NONFINITE_GATED_NORM "+name);
        }
        return out;
    }
}
