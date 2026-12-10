package cl.mc3d.kai.llama;

import java.util.HashMap;
import java.util.Map;

/** Pure Java topology sanity checks, no GGUF model weights or CUDA required. */
public final class KAIQwen35HybridProfileSelfTest {
    public static void main(String[] args) {
        Map<String, Object> m = new HashMap<>();
        m.put("qwen35.block_count", 32);
        m.put("qwen35.embedding_length", 4096);
        m.put("qwen35.ssm.conv_kernel", 4);
        m.put("qwen35.ssm.inner_size", 8192);
        m.put("qwen35.ssm.state_size", 128);
        m.put("qwen35.ssm.time_step_rank", 32);
        m.put("qwen35.ssm.group_count", 16);
        m.put("qwen35.full_attention_interval", 4);
        KAIQwen35HybridProfile p = KAIQwen35HybridProfile.inspect("qwen35", m);
        if (p.recurrentLayers() != 24 || p.layers() != 32)
            throw new AssertionError("unexpected hybrid schedule");
        try {
            p.requireImplementedDecoder();
            throw new AssertionError("hybrid model falsely admitted");
        } catch (UnsupportedOperationException expected) {
            if (!expected.getMessage().contains("QWEN35_HYBRID_GATED_DELTANET_NOT_IMPLEMENTED"))
                throw expected;
        }
        m.remove("qwen35.ssm.state_size");
        try {
            KAIQwen35HybridProfile.inspect("qwen35", m);
            throw new AssertionError("incomplete metadata falsely admitted");
        } catch (IllegalArgumentException expected) {
            if (!expected.getMessage().contains("QWEN35_GGUF_HYBRID_METADATA_INCOMPLETE"))
                throw expected;
        }
        if (KAIQwen35HybridProfile.matches("qwen3vl"))
            throw new AssertionError("existing Qwen3-VL incorrectly detected as hybrid");
        System.out.println("KAI-QWEN35-HYBRID-PROFILE tests=4 PASS; inference=NOT_IMPLEMENTED");
    }
}
