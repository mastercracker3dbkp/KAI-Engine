package cl.mc3d.kai.llama;

import java.util.Map;
import java.util.Objects;

/**
 * Qwen3.5 GGUF hybrid-topology introspection. Does not execute Gated DeltaNet.
 * This profile deliberately prevents a hybrid GGUF from entering the conventional
 * attention-only Qwen3-VL decoder until recurrent state and convolution are wired.
 */
public record KAIQwen35HybridProfile(int layers, int embedding,
        int convolutionKernel, int innerSize, int stateSize, int timeStepRank,
        int groups, int fullAttentionInterval, int recurrentLayers) {

    public static boolean matches(String architecture) {
        return "qwen35".equalsIgnoreCase(architecture)
                || "qwen3.5".equalsIgnoreCase(architecture);
    }

    public static KAIQwen35HybridProfile inspect(String architecture, Map<String, ?> metadata) {
        Objects.requireNonNull(metadata, "metadata");
        if (!matches(architecture))
            throw new IllegalArgumentException("QWEN35_PROFILE_WRONG_ARCHITECTURE " + architecture);
        int layers = integer(metadata, "qwen35.block_count", -1);
        int embedding = integer(metadata, "qwen35.embedding_length", -1);
        int kernel = integer(metadata, "qwen35.ssm.conv_kernel", -1);
        int inner = integer(metadata, "qwen35.ssm.inner_size", -1);
        int state = integer(metadata, "qwen35.ssm.state_size", -1);
        int rank = integer(metadata, "qwen35.ssm.time_step_rank", -1);
        int groups = integer(metadata, "qwen35.ssm.group_count", -1);
        int interval = integer(metadata, "qwen35.full_attention_interval", 4);
        if (layers <= 0 || embedding <= 0 || kernel <= 0 || inner <= 0
                || state <= 0 || rank <= 0 || groups <= 0 || interval <= 1)
            throw new IllegalArgumentException("QWEN35_GGUF_HYBRID_METADATA_INCOMPLETE "
                    + "layers=" + layers + " embedding=" + embedding + " ssm.conv_kernel=" + kernel
                    + " ssm.inner_size=" + inner + " ssm.state_size=" + state
                    + " ssm.time_step_rank=" + rank + " ssm.group_count=" + groups
                    + " full_attention_interval=" + interval);
        int recurrent = layers - (layers / interval);
        return new KAIQwen35HybridProfile(layers, embedding, kernel, inner,
                state, rank, groups, interval, recurrent);
    }

    private static int integer(Map<String, ?> metadata, String key, int missing) {
        Object value = metadata.get(key);
        if (value instanceof Number n) return n.intValue();
        return missing;
    }

    /** Refuse unsafe substitution of standard attention for recurrent DeltaNet. */
    public void requireImplementedDecoder() {
        throw new UnsupportedOperationException("QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED "
                + "recurrentLayers=" + recurrentLayers
                + " fullAttentionInterval=" + fullAttentionInterval
                + " convKernel=" + convolutionKernel
                + " stateSize=" + stateSize);
    }
}
