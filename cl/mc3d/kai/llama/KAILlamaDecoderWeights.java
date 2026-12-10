package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Pesos de un decoder Llama compuesto por N bloques Transformer consecutivos.
 *
 * V6.32.0 conserva cada bloque V6.32.0 sin modificar su semántica y agrega
 * validación de topología multi-layer. Final RMSNorm/output projection quedan
 * deliberadamente fuera de este hito y se incorporarán en la etapa de salida.
 */
public final class KAILlamaDecoderWeights {

    private final List<KAILlamaTransformerBlockWeights> layers;
    private final int embeddingSize;
    private final int headCount;
    private final int kvHeadCount;
    private final int headDim;

    public KAILlamaDecoderWeights(List<KAILlamaTransformerBlockWeights> layers) {
        Objects.requireNonNull(layers, "layers");
        if (layers.isEmpty()) {
            throw new IllegalArgumentException("decoder requires at least one layer");
        }

        ArrayList<KAILlamaTransformerBlockWeights> copy = new ArrayList<>(layers.size());
        KAILlamaTransformerBlockWeights first = Objects.requireNonNull(layers.get(0), "layer[0]");
        this.embeddingSize = first.embeddingSize();
        this.headCount = first.headCount();
        this.kvHeadCount = first.kvHeadCount();
        this.headDim = first.headDim();

        for (int i = 0; i < layers.size(); i++) {
            KAILlamaTransformerBlockWeights layer = Objects.requireNonNull(layers.get(i), "layer[" + i + "]");
            if (layer.layer() != i) {
                throw new IllegalArgumentException(
                        "decoder layers must be contiguous and zero-based: index=" + i
                        + " weight.layer=" + layer.layer());
            }
            if (layer.embeddingSize() != embeddingSize
                    || layer.headCount() != headCount
                    || layer.kvHeadCount() != kvHeadCount
                    || layer.headDim() != headDim) {
                throw new IllegalArgumentException(
                        "decoder layer topology mismatch at layer " + i);
            }
            copy.add(layer);
        }
        this.layers = Collections.unmodifiableList(copy);
    }

    /** Construye todos los bloques a partir de los tensores GGUF del modelo. */
    public static KAILlamaDecoderWeights fromModel(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        int layerCount = model.layerCount();
        if (layerCount <= 0) {
            throw new IllegalStateException("GGUF model has no Transformer layers");
        }
        ArrayList<KAILlamaTransformerBlockWeights> layers = new ArrayList<>(layerCount);
        for (int layer = 0; layer < layerCount; layer++) {
            layers.add(KAILlamaTransformerBlockWeights.fromModel(model, layer));
        }
        return new KAILlamaDecoderWeights(layers);
    }

    public boolean hasMoE() {
        for (KAILlamaTransformerBlockWeights layer : layers) if (layer.isMoE()) return true;
        return false;
    }
    public int layerCount() { return layers.size(); }
    public int embeddingSize() { return embeddingSize; }
    public int headCount() { return headCount; }
    public int kvHeadCount() { return kvHeadCount; }
    public int headDim() { return headDim; }
    public KAILlamaTransformerBlockWeights layer(int index) { return layers.get(index); }
    public List<KAILlamaTransformerBlockWeights> layers() { return layers; }
}
