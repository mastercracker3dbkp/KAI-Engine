package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Pesos del forward Llama completo alrededor del decoder N-layer V6.17.
 *
 * token_embd -> decoder -> output_norm -> output projection.
 */
public final class KAILlamaForwardWeights {

    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat LE_FLOAT =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final KAILlamaArchitectureConfig config;
    private final KAILlamaWeightMatrix tokenEmbedding;
    private final KAILlamaDecoderWeights decoder;
    private final float[] outputNorm;
    private final KAILlamaWeightMatrix output;
    private final boolean tiedOutput;

    public KAILlamaForwardWeights(
            KAILlamaArchitectureConfig config,
            KAILlamaWeightMatrix tokenEmbedding,
            KAILlamaDecoderWeights decoder,
            float[] outputNorm,
            KAILlamaWeightMatrix output,
            boolean tiedOutput) {

        this.config = Objects.requireNonNull(config, "config");
        this.tokenEmbedding = Objects.requireNonNull(tokenEmbedding, "tokenEmbedding");
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.outputNorm = Objects.requireNonNull(outputNorm, "outputNorm").clone();
        this.output = Objects.requireNonNull(output, "output");
        this.tiedOutput = tiedOutput;

        if (tokenEmbedding.rows() != config.vocabSize()
                || tokenEmbedding.cols() != config.embeddingSize()) {
            throw new IllegalArgumentException("token embedding topology mismatch");
        }
        if (decoder.layerCount() != config.layerCount()
                || decoder.embeddingSize() != config.embeddingSize()) {
            throw new IllegalArgumentException("decoder topology mismatch");
        }
        if (this.outputNorm.length != config.embeddingSize()) {
            throw new IllegalArgumentException("output norm length mismatch");
        }
        if (output.rows() != config.vocabSize()
                || output.cols() != config.embeddingSize()) {
            throw new IllegalArgumentException("output projection topology mismatch");
        }
    }

    public static KAILlamaForwardWeights fromModel(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        KAILlamaArchitectureConfig config = KAILlamaArchitectureConfig.fromModel(model);
        KAILlamaWeightMatrix embedding = KAILlamaWeightMatrix.fromModel(model, "token_embd.weight");
        KAILlamaDecoderWeights decoder = KAILlamaDecoderWeights.fromModel(model);
        float[] outputNorm = readVector(model, "output_norm.weight", config.embeddingSize());
        boolean tied = !model.tensorStore().contains("output.weight");
        KAILlamaWeightMatrix output = tied
                ? embedding
                : KAILlamaWeightMatrix.fromModel(model, "output.weight");
        return new KAILlamaForwardWeights(
                config, embedding, decoder, outputNorm, output, tied);
    }

    public KAILlamaArchitectureConfig config() { return config; }
    public KAILlamaWeightMatrix tokenEmbedding() { return tokenEmbedding; }
    public KAILlamaDecoderWeights decoder() { return decoder; }
    public float[] outputNorm() { return outputNorm.clone(); }
    float[] outputNormInternal() { return outputNorm; }
    public KAILlamaWeightMatrix output() { return output; }
    public boolean tiedOutput() { return tiedOutput; }

    private static float[] readVector(KAILlamaModel model, String name, int expected) {
        KAITensor tensor = model.tensorStore().tensor(name);
        if (tensor.dimensions() != 1 || tensor.elementCount() != expected) {
            throw new IllegalArgumentException("Invalid vector tensor shape: " + name);
        }
        MemorySegment data = model.tensorSegment(tensor).asReadOnly();
        float[] out = new float[expected];
        switch (tensor.type()) {
            case F32 -> {
                for (int i = 0; i < expected; i++) out[i] = data.get(LE_FLOAT, (long) i * Float.BYTES);
            }
            case F16 -> {
                for (int i = 0; i < expected; i++) out[i] = Float.float16ToFloat(data.get(LE_SHORT, (long) i * Short.BYTES));
            }
            case BF16 -> {
                for (int i = 0; i < expected; i++) {
                    out[i] = Float.intBitsToFloat((data.get(LE_SHORT, (long) i * Short.BYTES) & 0xffff) << 16);
                }
            }
            default -> throw new UnsupportedOperationException(
                    "Unsupported output norm type " + tensor.type());
        }
        return out;
    }
}
