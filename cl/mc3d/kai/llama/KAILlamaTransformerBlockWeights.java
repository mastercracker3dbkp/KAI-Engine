package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Pesos y configuración de un bloque Transformer decoder Llama.
 *
 * V6.32.0 cubre el bloque base sin biases:
 * attn_norm, Q/K/V/O, ffn_norm, gate/up/down.
 */
public final class KAILlamaTransformerBlockWeights {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat LE_FLOAT =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final int layer;
    private final int embeddingSize;
    private final int headCount;
    private final int kvHeadCount;
    private final int headDim;
    private final int ropeDims;
    private final int ffnSize;
    private final float rmsEpsilon;
    private final float ropeFreqBase;

    private final float[] attentionNorm;
    private final KAILlamaWeightMatrix query;
    private final KAILlamaWeightMatrix key;
    private final KAILlamaWeightMatrix value;
    private final float[] queryBias;
    private final float[] keyBias;
    private final float[] valueBias;
    private final float[] queryNorm;
    private final float[] keyNorm;
    private final boolean ropeNeox;
    private final KAILlamaWeightMatrix attentionOutput;
    private final float[] ffnNorm;
    private final KAILlamaWeightMatrix ffnGate;
    private final KAILlamaWeightMatrix ffnUp;
    private final KAILlamaWeightMatrix ffnDown;
    private final KAIMoEWeights moeWeights;

    public KAILlamaTransformerBlockWeights(
            int layer,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int ropeDims,
            float rmsEpsilon,
            float ropeFreqBase,
            float[] attentionNorm,
            KAILlamaWeightMatrix query,
            KAILlamaWeightMatrix key,
            KAILlamaWeightMatrix value,
            KAILlamaWeightMatrix attentionOutput,
            float[] ffnNorm,
            KAILlamaWeightMatrix ffnGate,
            KAILlamaWeightMatrix ffnUp,
            KAILlamaWeightMatrix ffnDown) {

        this(layer, embeddingSize, headCount, kvHeadCount, ropeDims,
                rmsEpsilon, ropeFreqBase, attentionNorm,
                query, key, value, null, null, null, false,
                attentionOutput, ffnNorm, ffnGate, ffnUp, ffnDown);
    }

    public KAILlamaTransformerBlockWeights(
            int layer,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int ropeDims,
            float rmsEpsilon,
            float ropeFreqBase,
            float[] attentionNorm,
            KAILlamaWeightMatrix query,
            KAILlamaWeightMatrix key,
            KAILlamaWeightMatrix value,
            float[] queryBias,
            float[] keyBias,
            float[] valueBias,
            boolean ropeNeox,
            KAILlamaWeightMatrix attentionOutput,
            float[] ffnNorm,
            KAILlamaWeightMatrix ffnGate,
            KAILlamaWeightMatrix ffnUp,
            KAILlamaWeightMatrix ffnDown) {
        this(layer, embeddingSize, headCount, kvHeadCount, ropeDims, rmsEpsilon, ropeFreqBase,
                attentionNorm, query, key, value, queryBias, keyBias, valueBias,
                null, null, ropeNeox, attentionOutput, ffnNorm, ffnGate, ffnUp, ffnDown);
    }

    /** V6.32.0 extended constructor for Qwen3 per-head Q/K RMSNorm. */
    public KAILlamaTransformerBlockWeights(
            int layer,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int ropeDims,
            float rmsEpsilon,
            float ropeFreqBase,
            float[] attentionNorm,
            KAILlamaWeightMatrix query,
            KAILlamaWeightMatrix key,
            KAILlamaWeightMatrix value,
            float[] queryBias,
            float[] keyBias,
            float[] valueBias,
            float[] queryNorm,
            float[] keyNorm,
            boolean ropeNeox,
            KAILlamaWeightMatrix attentionOutput,
            float[] ffnNorm,
            KAILlamaWeightMatrix ffnGate,
            KAILlamaWeightMatrix ffnUp,
            KAILlamaWeightMatrix ffnDown) {
        this(layer, embeddingSize, headCount, kvHeadCount, ropeDims, rmsEpsilon, ropeFreqBase,
                attentionNorm, query, key, value, queryBias, keyBias, valueBias,
                queryNorm, keyNorm, ropeNeox, attentionOutput, ffnNorm,
                ffnGate, ffnUp, ffnDown, null);
    }

    private KAILlamaTransformerBlockWeights(
            int layer, int embeddingSize, int headCount, int kvHeadCount,
            int ropeDims, float rmsEpsilon, float ropeFreqBase,
            float[] attentionNorm, KAILlamaWeightMatrix query,
            KAILlamaWeightMatrix key, KAILlamaWeightMatrix value,
            float[] queryBias, float[] keyBias, float[] valueBias,
            float[] queryNorm, float[] keyNorm, boolean ropeNeox,
            KAILlamaWeightMatrix attentionOutput, float[] ffnNorm,
            KAILlamaWeightMatrix ffnGate, KAILlamaWeightMatrix ffnUp,
            KAILlamaWeightMatrix ffnDown, KAIMoEWeights moeWeights) {
        this(layer, embeddingSize, headCount, kvHeadCount, embeddingSize / headCount,
                ropeDims, rmsEpsilon, ropeFreqBase, attentionNorm, query, key, value,
                queryBias, keyBias, valueBias, queryNorm, keyNorm, ropeNeox,
                attentionOutput, ffnNorm, ffnGate, ffnUp, ffnDown, moeWeights);
    }

    /** Qwen3-MoE uses head_dim metadata, which can differ from embedding / heads. */
    private KAILlamaTransformerBlockWeights(
            int layer, int embeddingSize, int headCount, int kvHeadCount, int effectiveHeadDim,
            int ropeDims, float rmsEpsilon, float ropeFreqBase,
            float[] attentionNorm, KAILlamaWeightMatrix query,
            KAILlamaWeightMatrix key, KAILlamaWeightMatrix value,
            float[] queryBias, float[] keyBias, float[] valueBias,
            float[] queryNorm, float[] keyNorm, boolean ropeNeox,
            KAILlamaWeightMatrix attentionOutput, float[] ffnNorm,
            KAILlamaWeightMatrix ffnGate, KAILlamaWeightMatrix ffnUp,
            KAILlamaWeightMatrix ffnDown, KAIMoEWeights moeWeights) {

        if (layer < 0) {
            throw new IllegalArgumentException("layer < 0");
        }
        if (embeddingSize <= 0 || headCount <= 0 || kvHeadCount <= 0) {
            throw new IllegalArgumentException("invalid Transformer dimensions");
        }
        if (embeddingSize % headCount != 0) {
            throw new IllegalArgumentException("embeddingSize must be divisible by headCount");
        }
        if (headCount % kvHeadCount != 0) {
            throw new IllegalArgumentException("headCount must be divisible by kvHeadCount");
        }
        this.headDim = effectiveHeadDim;
        if (ropeDims <= 0 || ropeDims > headDim || (ropeDims & 1) != 0) {
            throw new IllegalArgumentException("ropeDims must be even and <= headDim");
        }
        if (!(rmsEpsilon > 0.0f) || !Float.isFinite(rmsEpsilon)) {
            throw new IllegalArgumentException("rmsEpsilon must be finite and > 0");
        }
        if (!(ropeFreqBase > 0.0f) || !Float.isFinite(ropeFreqBase)) {
            throw new IllegalArgumentException("ropeFreqBase must be finite and > 0");
        }

        this.layer = layer;
        this.embeddingSize = embeddingSize;
        this.headCount = headCount;
        this.kvHeadCount = kvHeadCount;
        this.ropeDims = ropeDims;
        this.rmsEpsilon = rmsEpsilon;
        this.ropeFreqBase = ropeFreqBase;
        this.attentionNorm = requireVector(attentionNorm, embeddingSize, "attentionNorm");
        this.ffnNorm = requireVector(ffnNorm, embeddingSize, "ffnNorm");

        this.query = Objects.requireNonNull(query, "query");
        this.key = Objects.requireNonNull(key, "key");
        this.value = Objects.requireNonNull(value, "value");
        this.attentionOutput = Objects.requireNonNull(attentionOutput, "attentionOutput");
        this.moeWeights = moeWeights;
        this.ffnGate = moeWeights == null ? Objects.requireNonNull(ffnGate, "ffnGate") : null;
        this.ffnUp = moeWeights == null ? Objects.requireNonNull(ffnUp, "ffnUp") : null;
        this.ffnDown = moeWeights == null ? Objects.requireNonNull(ffnDown, "ffnDown") : null;

        int querySize = Math.multiplyExact(headCount, headDim);
        int kvSize = Math.multiplyExact(kvHeadCount, headDim);
        requireShape(query, querySize, embeddingSize, "query");
        requireShape(key, kvSize, embeddingSize, "key");
        requireShape(value, kvSize, embeddingSize, "value");
        this.queryBias = optionalVector(queryBias, querySize, "queryBias");
        this.keyBias = optionalVector(keyBias, kvSize, "keyBias");
        this.valueBias = optionalVector(valueBias, kvSize, "valueBias");
        this.queryNorm = optionalVector(queryNorm, headDim, "queryNorm");
        this.keyNorm = optionalVector(keyNorm, headDim, "keyNorm");
        this.ropeNeox = ropeNeox;
        requireShape(attentionOutput, embeddingSize, querySize, "attentionOutput");

        if (moeWeights != null) {
            if (moeWeights.layer() != layer || moeWeights.config().embeddingSize() != embeddingSize)
                throw new IllegalArgumentException("MoE FFN layer/embedding mismatch");
            this.ffnSize = moeWeights.gateExperts().rows();
        } else {
            if (ffnGate.cols() != embeddingSize || ffnUp.cols() != embeddingSize)
                throw new IllegalArgumentException("FFN gate/up input size mismatch");
            if (ffnGate.rows() != ffnUp.rows())
                throw new IllegalArgumentException("FFN gate/up row counts differ");
            this.ffnSize = ffnGate.rows();
            requireShape(ffnDown, embeddingSize, ffnSize, "ffnDown");
        }
    }

    /**
     * Construye el bloque usando nombres de tensor GGUF de arquitectura Llama.
     */
    public static KAILlamaTransformerBlockWeights fromModel(
            KAILlamaModel model,
            int layer) {

        Objects.requireNonNull(model, "model");
        if (layer < 0 || layer >= model.layerCount()) {
            throw new IllegalArgumentException("Invalid model layer: " + layer);
        }

        String arch = model.architecture();
        int nEmbd = model.embeddingSize();
        int nHead = model.metadataInt(arch + ".attention.head_count", 0);
        int nHeadKv = model.metadataInt(arch + ".attention.head_count_kv", nHead);
        if (nHead <= 0 || nHeadKv <= 0) {
            throw new IllegalStateException("GGUF attention head metadata unavailable for " + arch);
        }
        int headDim = KAILlamaArchitectureConfig.attentionHeadDim(
                model, arch, nEmbd, nHead, nHeadKv);
        int ropeDims = model.metadataInt(arch + ".rope.dimension_count", headDim);
        float epsilon = model.metadataFloat(
                arch + ".attention.layer_norm_rms_epsilon", 1.0e-5f);
        float freqBase = model.metadataFloat(arch + ".rope.freq_base", 10000.0f);

        // V6.54.10: select FFN type explicitly, never silently interpret MoE
        // expert weights as dense weights. V6.54.13 wires the MoE decoder.
        KAILlamaFeedForwardWeights ffn = KAILlamaFeedForwardWeights.fromModel(model, layer);
        String prefix = "blk." + layer + ".";
        return new KAILlamaTransformerBlockWeights(
                layer,
                nEmbd,
                nHead,
                nHeadKv,
                headDim,
                ropeDims,
                epsilon,
                freqBase,
                readVector(model, prefix + "attn_norm.weight", nEmbd),
                KAILlamaWeightMatrix.fromModel(model, prefix + "attn_q.weight"),
                KAILlamaWeightMatrix.fromModel(model, prefix + "attn_k.weight"),
                KAILlamaWeightMatrix.fromModel(model, prefix + "attn_v.weight"),
                readOptionalVector(model, prefix + "attn_q.bias", nHead * headDim),
                readOptionalVector(model, prefix + "attn_k.bias", nHeadKv * headDim),
                readOptionalVector(model, prefix + "attn_v.bias", nHeadKv * headDim),
                readOptionalVector(model, prefix + "attn_q_norm.weight", headDim),
                readOptionalVector(model, prefix + "attn_k_norm.weight", headDim),
                "qwen2".equalsIgnoreCase(arch) || "qwen3".equalsIgnoreCase(arch) || "qwen3vl".equalsIgnoreCase(arch)
                        || "qwen3moe".equalsIgnoreCase(arch),
                KAILlamaWeightMatrix.fromModel(model, prefix + "attn_output.weight"),
                readVector(model, prefix + "ffn_norm.weight", nEmbd),
                ffn.isMoe() ? null : ffn.gate(),
                ffn.isMoe() ? null : ffn.up(),
                ffn.isMoe() ? null : ffn.down(),
                ffn.isMoe() ? ffn.moe() : null);
    }

    public int layer() { return layer; }
    public int embeddingSize() { return embeddingSize; }
    public int headCount() { return headCount; }
    public int kvHeadCount() { return kvHeadCount; }
    public int headDim() { return headDim; }
    public int ropeDims() { return ropeDims; }
    public int ffnSize() { return ffnSize; }
    public float rmsEpsilon() { return rmsEpsilon; }
    public float ropeFreqBase() { return ropeFreqBase; }
    public float[] attentionNorm() { return attentionNorm.clone(); }
    float[] attentionNormInternal() { return attentionNorm; }
    public KAILlamaWeightMatrix query() { return query; }
    public KAILlamaWeightMatrix key() { return key; }
    public KAILlamaWeightMatrix value() { return value; }
    public float[] queryBias() { return queryBias != null ? queryBias.clone() : null; }
    float[] queryBiasInternal() { return queryBias; }
    public float[] keyBias() { return keyBias != null ? keyBias.clone() : null; }
    float[] keyBiasInternal() { return keyBias; }
    public float[] valueBias() { return valueBias != null ? valueBias.clone() : null; }
    float[] valueBiasInternal() { return valueBias; }
    public float[] queryNorm() { return queryNorm != null ? queryNorm.clone() : null; }
    float[] queryNormInternal() { return queryNorm; }
    public float[] keyNorm() { return keyNorm != null ? keyNorm.clone() : null; }
    float[] keyNormInternal() { return keyNorm; }
    public boolean hasQkNorm() { return queryNorm != null && keyNorm != null; }
    public boolean ropeNeox() { return ropeNeox; }
    public KAILlamaWeightMatrix attentionOutput() { return attentionOutput; }
    public float[] ffnNorm() { return ffnNorm.clone(); }
    float[] ffnNormInternal() { return ffnNorm; }
    public boolean isMoE() { return moeWeights != null; }
    public KAIMoEWeights moeWeights() {
        if (moeWeights == null) throw new IllegalStateException("dense FFN does not have experts");
        return moeWeights;
    }
    private void requireDense() {
        if (moeWeights != null) throw new IllegalStateException("MoE FFN must not use dense weights");
    }
    public KAILlamaWeightMatrix ffnGate() { requireDense(); return ffnGate; }
    public KAILlamaWeightMatrix ffnUp() { requireDense(); return ffnUp; }
    public KAILlamaWeightMatrix ffnDown() { requireDense(); return ffnDown; }

    private static void requireShape(
            KAILlamaWeightMatrix matrix,
            int rows,
            int cols,
            String role) {
        if (matrix.rows() != rows || matrix.cols() != cols) {
            throw new IllegalArgumentException(
                    role + " shape " + matrix.rows() + "x" + matrix.cols()
                    + " != " + rows + "x" + cols);
        }
    }

    private static float[] requireVector(float[] values, int length, String name) {
        Objects.requireNonNull(values, name);
        if (values.length != length) {
            throw new IllegalArgumentException(name + " length mismatch");
        }
        return values.clone();
    }

    private static float[] optionalVector(float[] values, int length, String name) {
        if (values == null) return null;
        return requireVector(values, length, name);
    }

    private static float[] readOptionalVector(
            KAILlamaModel model, String tensorName, int expectedElements) {
        if (!model.tensorStore().contains(tensorName)) {
            return null;
        }
        return readVector(model, tensorName, expectedElements);
    }

    private static float[] readVector(
            KAILlamaModel model,
            String tensorName,
            int expectedElements) {

        KAITensor tensor = model.tensorStore().tensor(tensorName);
        if (tensor.dimensions() != 1 || tensor.elementCount() != expectedElements) {
            throw new IllegalArgumentException("Invalid norm tensor shape: " + tensorName);
        }
        MemorySegment data = model.tensorSegment(tensor).asReadOnly();
        float[] out = new float[expectedElements];
        switch (tensor.type()) {
            case F32 -> {
                for (int i = 0; i < out.length; i++) out[i] = data.get(LE_FLOAT, (long) i * Float.BYTES);
            }
            case F16 -> {
                for (int i = 0; i < out.length; i++) out[i] = Float.float16ToFloat(data.get(LE_SHORT, (long) i * Short.BYTES));
            }
            case BF16 -> {
                for (int i = 0; i < out.length; i++) {
                    out[i] = Float.intBitsToFloat((data.get(LE_SHORT, (long) i * Short.BYTES) & 0xffff) << 16);
                }
            }
            default -> throw new UnsupportedOperationException(
                    "Unsupported norm tensor type " + tensor.type() + " for " + tensorName);
        }
        return out;
    }
}
