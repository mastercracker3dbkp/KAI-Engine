package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Opt-in GGUF binding of the Qwen3.5 residual/FFN operations shared by
 * recurrent and full-attention blocks. This does NOT bind gated full attention;
 * until that distinct operator exists hybrid generation remains blocked.
 */
public final class KAIQwen35HybridGGUFWeights {
    private static final ValueLayout.OfFloat F32 =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfShort F16 =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private KAIQwen35HybridGGUFWeights() { }

    public static KAIQwen35HybridBlock.Weights load(KAILlamaModel model,
            KAITensorExecutionRouter router, int layer) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(router, "router");
        if (!KAIQwen35HybridProfile.matches(model.architecture())
                || layer < 0 || layer >= model.layerCount())
            throw new IllegalArgumentException("QWEN35_BLOCK_WRONG_MODEL_OR_LAYER");
        String p = "blk." + layer + ".";
        int embedding = model.embeddingSize();
        float[] inputNorm = vector(model, p + "attn_norm.weight", embedding);
        // Qwen3.5 names this post-attention norm differently across GGUF
        // converters; select only a tensor that is actually present.
        String postNorm = model.tensorStore().contains(p + "ffn_norm.weight")
                ? p + "ffn_norm.weight" : p + "post_attention_norm.weight";
        float[] ffnNorm = vector(model, postNorm, embedding);
        KAIQwen35DeltaLayer.Projection gate = projection(model, router, p + "ffn_gate.weight");
        KAIQwen35DeltaLayer.Projection up = projection(model, router, p + "ffn_up.weight");
        KAIQwen35DeltaLayer.Projection down = projection(model, router, p + "ffn_down.weight");
        float eps = model.metadataFloat("qwen35.attention.layer_norm_rms_epsilon", 1.0e-6f);
        return new KAIQwen35HybridBlock.Weights(embedding, gate.output(), eps,
                inputNorm, ffnNorm, gate, up, down);
    }

    private static KAIQwen35DeltaLayer.Projection projection(KAILlamaModel model,
            KAITensorExecutionRouter router, String name) {
        KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.fromModel(model, name);
        return new KAIQwen35DeltaLayer.Projection(matrix.cols(),matrix.rows(),
                new KAIQwen35DeltaLayer.BatchOperator() {
                    @Override public float[] apply(float[] input) { return matrix.matVec(router,input); }
                    @Override public float[][] applyBatch(float[][] input) {
                        try (var result=matrix.matBatchMeasured(router,input)) {
                            return result.output(); // no pooled workspace; caller owns rows
                        }
                    }
                });
    }

    private static float[] vector(KAILlamaModel model, String name, int expected) {
        KAITensor tensor = model.tensorStore().tensor(name);
        if (tensor.elementCount() != expected || tensor.dimensions() != 1)
            throw new IllegalArgumentException("QWEN35_BLOCK_NORM_DIMENSIONS " + name);
        MemorySegment memory = model.tensorSegment(tensor);
        float[] result = new float[expected];
        for (int i=0; i<expected; i++) {
            result[i] = switch (tensor.type()) {
                case F32 -> memory.get(F32, (long)i*4);
                case F16 -> Float.float16ToFloat(memory.get(F16, (long)i*2));
                case BF16 -> Float.intBitsToFloat((memory.get(F16, (long)i*2)&0xffff)<<16);
                default -> throw new UnsupportedOperationException("QWEN35_NORM_TYPE_NOT_SUPPORTED " + name);
            };
            if (!Float.isFinite(result[i]))
                throw new IllegalArgumentException("QWEN35_NONFINITE_NORM " + name);
        }
        return result;
    }
}
