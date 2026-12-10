package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Topologia Llama derivada de metadata y tensores GGUF.
 *
 * V6.32.0 centraliza el wiring que antes estaba repartido entre el loader y
 * cada bloque. No ejecuta calculo y no conoce AWT/OpenGL.
 */
public final class KAILlamaArchitectureConfig {

    private final String architecture;
    private final int layerCount;
    private final int embeddingSize;
    private final int headCount;
    private final int kvHeadCount;
    private final int headDim;
    private final int ropeDims;
    private final int feedForwardSize;
    private final int vocabSize;
    private final int contextTrain;
    private final float rmsEpsilon;
    private final float ropeFreqBase;
    private final int deepstackLayers;
    private final KAIMoEConfig moeConfig;
    private final int[] ropeDimensionSections;

    private KAILlamaArchitectureConfig(
            String architecture,
            int layerCount,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int attentionHeadDim,
            int ropeDims,
            int feedForwardSize,
            int vocabSize,
            int contextTrain,
            float rmsEpsilon,
            float ropeFreqBase,
            int deepstackLayers,
            int[] ropeDimensionSections,
            KAIMoEConfig moeConfig) {

        this.architecture = Objects.requireNonNull(architecture, "architecture");
        this.layerCount = layerCount;
        this.embeddingSize = embeddingSize;
        this.headCount = headCount;
        this.kvHeadCount = kvHeadCount;
        this.headDim = attentionHeadDim;
        this.ropeDims = ropeDims;
        this.feedForwardSize = feedForwardSize;
        this.vocabSize = vocabSize;
        this.contextTrain = contextTrain;
        this.rmsEpsilon = rmsEpsilon;
        this.ropeFreqBase = ropeFreqBase;
        this.deepstackLayers = Math.max(0, deepstackLayers);
        this.moeConfig = moeConfig;
        this.ropeDimensionSections = ropeDimensionSections == null ? null : ropeDimensionSections.clone();
    }

    public static KAILlamaArchitectureConfig fromModel(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");

        String arch = model.architecture();
        if (arch == null || arch.isBlank() || "unknown".equalsIgnoreCase(arch)) {
            throw new IllegalStateException("GGUF architecture is unavailable");
        }

        // Qwen3.5 is a hybrid Gated DeltaNet + full-attention model. The
        // Qwen3-VL/standard transformer decoder cannot execute its recurrent
        // layers; reject explicitly before loading incompatible tensor shapes.
        if (KAIQwen35HybridProfile.matches(arch)) {
            KAIQwen35HybridProfile.inspect(arch, model.metadata()).requireImplementedDecoder();
        }

        int nLayer = model.layerCount();
        int nEmbd = model.embeddingSize();
        int nHead = model.metadataInt(arch + ".attention.head_count", 0);
        int nHeadKv = model.metadataInt(arch + ".attention.head_count_kv", nHead);
        if (nLayer <= 0 || nEmbd <= 0 || nHead <= 0 || nHeadKv <= 0) {
            throw new IllegalStateException("Incomplete GGUF Llama topology for " + arch);
        }
        if (nEmbd % nHead != 0 || nHead % nHeadKv != 0) {
            throw new IllegalStateException("Invalid GGUF attention topology");
        }

        int headDim = attentionHeadDim(model, arch, nEmbd, nHead, nHeadKv);
        int ropeDims = model.metadataInt(arch + ".rope.dimension_count", headDim);
        if (ropeDims <= 0 || ropeDims > headDim || (ropeDims & 1) != 0) {
            throw new IllegalStateException("Invalid GGUF RoPE dimension count: " + ropeDims);
        }

        KAIMoEConfig moe = KAIMoEConfig.fromModel(model);
        int nFfn = model.metadataInt(arch + ".feed_forward_length", 0);
        if (moe != null) {
            // Qwen3-MoE's regular feed_forward_length is NOT the per-expert width.
            nFfn = moe.expertFeedForwardLength() > 0 ? moe.expertFeedForwardLength()
                    : Math.toIntExact(model.tensorStore().tensor("blk.0.ffn_gate_exps.weight").dimension(1));
        }
        if (nFfn <= 0) {
            KAITensor gate = model.tensorStore().tensor("blk.0.ffn_gate.weight");
            if (gate.dimensions() != 2) {
                throw new IllegalStateException("Cannot infer feed-forward size");
            }
            nFfn = Math.toIntExact(gate.dimension(1));
        }

        KAITensor tokenEmbedding = model.tensorStore().tensor("token_embd.weight");
        if (tokenEmbedding.dimensions() != 2
                || tokenEmbedding.dimension(0) != nEmbd) {
            throw new IllegalStateException("token_embd.weight does not match embedding_length");
        }
        int vocabSize = Math.toIntExact(tokenEmbedding.dimension(1));
        if (vocabSize <= 0) {
            throw new IllegalStateException("GGUF vocabulary size is zero");
        }
        if (model.vocab().size() > 0 && model.vocab().size() != vocabSize) {
            throw new IllegalStateException(
                    "Tokenizer vocabulary size " + model.vocab().size()
                    + " != token embedding rows " + vocabSize);
        }

        KAITensor outputNorm = model.tensorStore().tensor("output_norm.weight");
        if (outputNorm.dimensions() != 1 || outputNorm.elementCount() != nEmbd) {
            throw new IllegalStateException("output_norm.weight shape mismatch");
        }

        String outputName = model.tensorStore().contains("output.weight")
                ? "output.weight" : "token_embd.weight";
        KAITensor output = model.tensorStore().tensor(outputName);
        if (output.dimensions() != 2
                || output.dimension(0) != nEmbd
                || output.dimension(1) != vocabSize) {
            throw new IllegalStateException(outputName + " output projection shape mismatch");
        }

        float epsilon = model.metadataFloat(
                arch + ".attention.layer_norm_rms_epsilon", 1.0e-5f);
        float freqBase = model.metadataFloat(arch + ".rope.freq_base", 10000.0f);
        if (!(epsilon > 0.0f) || !Float.isFinite(epsilon)) {
            throw new IllegalStateException("Invalid GGUF RMS epsilon");
        }
        if (!(freqBase > 0.0f) || !Float.isFinite(freqBase)) {
            throw new IllegalStateException("Invalid GGUF RoPE frequency base");
        }

        int deepstackLayers = model.metadataInt(arch + ".n_deepstack_layers", 0);
        if (deepstackLayers < 0 || deepstackLayers > nLayer) {
            throw new IllegalStateException("Invalid GGUF deepstack layer count: " + deepstackLayers);
        }

        int[] ropeSections = readIntArray(model.metadata(arch + ".rope.dimension_sections"));
        if ("qwen3vl".equalsIgnoreCase(arch)) {
            if (ropeSections == null || ropeSections.length != 4) {
                throw new IllegalStateException("Qwen3-VL requires 4 rope.dimension_sections");
            }
            int sectionSum = 0;
            for (int section : ropeSections) {
                if (section < 0) throw new IllegalStateException("negative Qwen3-VL RoPE section");
                sectionSum = Math.addExact(sectionSum, section);
            }
            if (sectionSum != ropeDims / 2) {
                throw new IllegalStateException("Qwen3-VL RoPE sections sum=" + sectionSum
                        + " expected=" + (ropeDims / 2));
            }
        }

        return new KAILlamaArchitectureConfig(
                arch, nLayer, nEmbd, nHead, nHeadKv, headDim, ropeDims, nFfn,
                vocabSize, model.contextTrain(), epsilon, freqBase, deepstackLayers, ropeSections, moe);
    }

    /**
     * Qwen3 dense may project each head to a width different from embedding / heads.
     * Resolve this once for both the model topology (KV allocation/RoPE) and the
     * block weights. Older Qwen3 models with conventional heads remain unchanged.
     * Non-Qwen3 architectures retain the original behavior.
     */
    static int attentionHeadDim(KAILlamaModel model, String arch,
            int embeddingSize, int heads, int kvHeads) {
        int conventional = embeddingSize / heads;
        if ("qwen3moe".equalsIgnoreCase(arch)) {
            int dim = model.metadataInt(arch + ".attention.key_length", conventional);
            int valueDim = model.metadataInt(arch + ".attention.value_length", dim);
            if (dim <= 0 || valueDim != dim)
                throw new UnsupportedOperationException("Qwen3-MoE requires equal positive Q/K/V head dimensions");
            return dim;
        }
        if (!"qwen3".equalsIgnoreCase(arch)) return conventional;

        KAITensor q = model.tensorStore().tensor("blk.0.attn_q.weight");
        KAITensor k = model.tensorStore().tensor("blk.0.attn_k.weight");
        KAITensor v = model.tensorStore().tensor("blk.0.attn_v.weight");
        if (q.dimensions() != 2 || k.dimensions() != 2 || v.dimensions() != 2
                || q.dimension(0) != embeddingSize || k.dimension(0) != embeddingSize
                || v.dimension(0) != embeddingSize || q.dimension(1) % heads != 0) {
            throw new IllegalStateException("Invalid Qwen3 Q/K/V projection geometry");
        }
        int projected = Math.toIntExact(q.dimension(1) / heads);
        if (projected <= 0 || k.dimension(1) != (long) kvHeads * projected
                || v.dimension(1) != (long) kvHeads * projected) {
            throw new IllegalStateException("Qwen3 Q/K/V head widths must be equal and positive");
        }
        int keyDim = model.metadataInt(arch + ".attention.key_length", projected);
        int valueDim = model.metadataInt(arch + ".attention.value_length", keyDim);
        if (keyDim != projected || valueDim != projected) {
            throw new IllegalStateException("Qwen3 attention metadata conflicts with Q/K/V tensors");
        }
        return projected;
    }

    public boolean hasMoE() { return moeConfig != null; }
    public KAIMoEConfig moeConfig() { return moeConfig; }
    public String architecture() { return architecture; }
    public int layerCount() { return layerCount; }
    public int embeddingSize() { return embeddingSize; }
    public int headCount() { return headCount; }
    public int kvHeadCount() { return kvHeadCount; }
    public int headDim() { return headDim; }
    public int ropeDims() { return ropeDims; }
    public int feedForwardSize() { return feedForwardSize; }
    public int vocabSize() { return vocabSize; }
    public int contextTrain() { return contextTrain; }
    public float rmsEpsilon() { return rmsEpsilon; }
    public float ropeFreqBase() { return ropeFreqBase; }
    public int deepstackLayers() { return deepstackLayers; }
    public boolean usesInputMrope() { return "qwen3vl".equalsIgnoreCase(architecture) && ropeDimensionSections != null; }
    public int[] ropeDimensionSections() { return ropeDimensionSections == null ? null : ropeDimensionSections.clone(); }
    public int multimodalInputWidth() { return Math.multiplyExact(embeddingSize, 1 + deepstackLayers); }

    private static int[] readIntArray(Object value) {
        if (value == null) return null;
        if (value instanceof int[] ints) return ints.clone();
        if (value instanceof Object[] values) {
            int[] out = new int[values.length];
            for (int i = 0; i < values.length; i++) {
                if (!(values[i] instanceof Number number)) return null;
                out[i] = number.intValue();
            }
            return out;
        }
        return null;
    }
}

