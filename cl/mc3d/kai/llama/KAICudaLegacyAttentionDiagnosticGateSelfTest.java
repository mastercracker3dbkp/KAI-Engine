package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIArchitectureRegistry;
import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIModelDescriptor;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/** Portable proof that legacy CUDA shadow diagnostics cannot certify hybrid layers. */
public final class KAICudaLegacyAttentionDiagnosticGateSelfTest {
    private static int checks;
    public static void main(String[] args) {
        KAIExecutionGraph vl = graph("qwen3vl", 4, false);
        check(KAICudaLegacyAttentionDiagnosticGate.inspectGraph(vl).supported(),
                "existing Qwen3-VL conventional diagnostic stays eligible");
        check(!KAICudaLegacyAttentionDiagnosticGate.inspectGraph(graph("qwen35", 4, false))
                .supported(), "hybrid model is not treated as all-attention");
        KAIExecutionGraph explicit = graph("qwen35",4,true);
        check(explicit.contains(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK),
                "GGUF recurrent mask is honored");
        check(!KAICudaLegacyAttentionDiagnosticGate.inspectGraph(explicit).supported(),
                "mask hybrid cannot enter conventional KV diagnostic");
        KAIExecutionGraph dummy = KAIExecutionGraph.builder(64)
                .add("layer.0", KAIExecutionGraph.Operation.IDENTITY, -1,
                        KAIExecutionGraph.StateKind.NONE,KAIExecutionGraph.INPUT).build();
        check(!KAICudaLegacyAttentionDiagnosticGate.inspectGraph(dummy).supported(),
                "unrecognized non-attention operations fail closed");
        System.out.println("[KAI-CUDA-LEGACY-ARCH-GATE] PASS " + checks + " checks");
    }
    private static KAIExecutionGraph graph(String arch,int layers,boolean explicit) {
        Map<String,Object> meta = new HashMap<>();
        meta.put("general.architecture",arch);
        meta.put(arch + ".block_count",layers);
        meta.put(arch + ".embedding_length",64);
        if (arch.equals("qwen35")) {
            meta.put("qwen35.full_attention_interval",4);
            if (explicit) meta.put("qwen35.attention.recurrent_layers",
                    new boolean[]{true,false,true,false});
        }
        return KAIArchitectureRegistry.defaults().compile(KAIModelDescriptor.fromGGUF(meta, Set.of()));
    }
    private static void check(boolean ok,String reason){checks++;if(!ok)throw new AssertionError(reason);}
}
