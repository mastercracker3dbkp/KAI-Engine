package cl.mc3d.kai.llama.runtime;

import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.HashMap;
import java.util.concurrent.atomic.AtomicInteger;

/** Standalone Java test, no GPU, GGUF weights or KAI dependencies required. */
public final class KAIModelGraphRuntimeSelfTest {
    private static int passes;
    private KAIModelGraphRuntimeSelfTest() { }

    public static void main(String[] args) {
        KAIModelGraphRuntime runtime = KAIModelGraphRuntime.defaults();
        Map<String,Object> vl = metadata("qwen3vl", 3, 8);
        KAIModelDescriptor model = KAIModelDescriptor.fromGGUF(vl, Set.of("blk.0.attn_q.weight"));
        KAIExecutionGraph graph = runtime.compile(model);
        check(graph.nodes().size() == 3 && graph.embeddingSize() == 8, "VL profile");
        for (KAIExecutionGraph.Node node : graph.nodes())
            check(node.operation() == KAIExecutionGraph.Operation.TRANSFORMER_BLOCK
                    && node.state() == KAIExecutionGraph.StateKind.KV_CACHE, "VL layer type");
        float[] input = {1,2,3,4,5,6,7,8};
        float[] output = runtime.execute(graph, input, 0, new KAIExecutionGraphExecutor.KernelBinding() {
            public boolean supports(KAIExecutionGraph.Node node) { return true; }
            public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
                float[] result = x[0].clone();
                for (int i = 0; i < result.length; i++) result[i] += node.layer() + 1;
                return result;
            }
        });
        check(output[0] == 7 && input[0] == 1, "shared executor dataflow (1+1+2+3)");
        passed("Qwen3-VL shared graph + dataflow");

        Map<String,Object> hybrid = metadata("qwen35", 8, 16);
        hybrid.put("qwen35.full_attention_interval", 4);
        KAIExecutionGraph hybridGraph = runtime.compile(KAIModelDescriptor.fromGGUF(hybrid, Set.of()));
        for (int i = 0; i < 8; i++) {
            var n = hybridGraph.nodes().get(i);
            boolean delta = (i + 1) % 4 != 0;
            check((n.operation() == KAIExecutionGraph.Operation.GATED_DELTA_BLOCK) == delta,
                    "Qwen35 interval fallback at " + i);
            check(n.state() == (delta ? KAIExecutionGraph.StateKind.RECURRENT
                    : KAIExecutionGraph.StateKind.KV_CACHE), "Qwen35 state at " + i);
        }
        passed("Qwen3.5 layer graph with conventional interval fallback");

        hybrid.put("qwen35.attention.recurrent_layers",
                new boolean[] {false, true, false, true, false, true, false, true});
        KAIModelDescriptor immutable = KAIModelDescriptor.fromGGUF(hybrid, Set.of());
        ((boolean[]) hybrid.get("qwen35.attention.recurrent_layers"))[1] = false;
        KAIExecutionGraph masked = runtime.compile(immutable);
        check(masked.nodes().get(0).operation() == KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,
                "explicit false overrides interval");
        check(masked.nodes().get(1).operation() == KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,
                "defensive metadata mask and explicit true");
        passed("GGUF explicit recurrent_layers mask takes precedence, immutable descriptor");

        Map<String,Object> hInt = metadata("qwen3.5", 4, 8);
        hInt.put("qwen35.full_attention_interval", 2);
        // Metadata keys follow general.architecture in GGUF, including aliases;
        // here the alias intentionally uses its own block_count keys.
        KAIExecutionGraph alias = runtime.compile(KAIModelDescriptor.fromGGUF(hInt, Set.of()));
        check(alias.nodes().get(0).state() == KAIExecutionGraph.StateKind.RECURRENT
                && alias.nodes().get(1).state() == KAIExecutionGraph.StateKind.KV_CACHE
                && alias.nodes().get(1).operation() == KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,
                "Qwen3.5 alias");
        passed("architecture aliases from GGUF metadata");

        AtomicInteger invoked = new AtomicInteger();
        expect(UnsupportedOperationException.class, "GRAPH_OPERATOR_NOT_IMPLEMENTED", () ->
                runtime.execute(hybridGraph, new float[16], 0,
                    new KAIExecutionGraphExecutor.KernelBinding() {
                        public boolean supports(KAIExecutionGraph.Node node) {
                            return node.operation() == KAIExecutionGraph.Operation.TRANSFORMER_BLOCK;
                        }
                        public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
                            invoked.incrementAndGet(); return x[0];
                        }
                    }));
        check(invoked.get() == 0, "preflight must precede all state mutation");
        passed("hybrid fail-closed before any partial state mutation");

        expect(UnsupportedOperationException.class, "GGUF_ARCHITECTURE_ADAPTER_UNAVAILABLE", () ->
                runtime.compile(KAIModelDescriptor.fromGGUF(metadata("mystery", 2, 8), Set.of())));
        passed("unknown architecture safely rejected");

        Map<String,Object> badMask = metadata("qwen35", 3, 8);
        badMask.put("qwen35.attention.recurrent_layers", new int[] {1,0});
        expect(IllegalArgumentException.class, "QWEN35_RECURRENT_MASK_LENGTH", () ->
                runtime.compile(KAIModelDescriptor.fromGGUF(badMask, Set.of())));
        passed("invalid recurrent mask rejected");

        KAIExecutionGraph.Builder missingEdge = KAIExecutionGraph.builder(8);
        missingEdge.add("first", KAIExecutionGraph.Operation.IDENTITY, -1,
                KAIExecutionGraph.StateKind.NONE, "missing");
        expect(IllegalArgumentException.class, "GRAPH_UNRESOLVED_EDGE", missingEdge::build);
        KAIExecutionGraph.Builder cycle = KAIExecutionGraph.builder(8);
        cycle.add("first", KAIExecutionGraph.Operation.IDENTITY, -1,
                KAIExecutionGraph.StateKind.NONE, "second");
        cycle.add("second", KAIExecutionGraph.Operation.IDENTITY, -1,
                KAIExecutionGraph.StateKind.NONE, "first");
        expect(IllegalArgumentException.class, "GRAPH_CYCLE", cycle::build);
        expect(IllegalArgumentException.class, "GRAPH_OPERATOR_ARITY_MISMATCH", () ->
                KAIExecutionGraph.builder(8).add("bad", KAIExecutionGraph.Operation.ADD,
                        -1, KAIExecutionGraph.StateKind.NONE, KAIExecutionGraph.INPUT));
        passed("graph integrity: missing edges, cycles and arity rejected");

        KAIArchitectureRegistry extended = KAIArchitectureRegistry.defaults();
        extended.register("new_arch", desc -> KAIExecutionGraph.builder(desc.embeddingSize())
                .add("a", KAIExecutionGraph.Operation.IDENTITY, -1,
                        KAIExecutionGraph.StateKind.NONE, KAIExecutionGraph.INPUT)
                .add("b", KAIExecutionGraph.Operation.IDENTITY, -1,
                        KAIExecutionGraph.StateKind.NONE, KAIExecutionGraph.INPUT)
                .add("sum", KAIExecutionGraph.Operation.ADD, -1,
                        KAIExecutionGraph.StateKind.NONE, "a", "b")
                .build());
        KAIExecutionGraph customGraph = extended.compile(
                KAIModelDescriptor.fromGGUF(metadata("new_arch", 2, 8), Set.of()));
        float[] customOut = KAIExecutionGraphExecutor.execute(customGraph, input, 0,
                new KAIExecutionGraphExecutor.KernelBinding() {
                    public boolean supports(KAIExecutionGraph.Node node) { return true; }
                    public float[] invoke(KAIExecutionGraph.Node node, float[][] inputs, int position) {
                        float[] out = inputs[0].clone();
                        if (node.operation() == KAIExecutionGraph.Operation.ADD)
                            for (int i = 0; i < out.length; i++) out[i] += inputs[1][i];
                        return out;
                    }
                });
        check(customOut[0] == 2 && customOut[7] == 16, "custom DAG numerical dataflow");
        passed("new architecture registered without changing core; branching DAG");

        expect(IllegalArgumentException.class, "GRAPH_NONFINITE_ACTIVATION", () -> {
            float[] v = input.clone(); v[0] = Float.NaN;
            runtime.execute(graph, v, 0, new IdentityKernel());
        });
        expect(IllegalStateException.class, "GRAPH_KERNEL_WIDTH_MISMATCH", () ->
                runtime.execute(graph, input, 0, new KAIExecutionGraphExecutor.KernelBinding() {
                    public boolean supports(KAIExecutionGraph.Node node) { return true; }
                    public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
                        return new float[3];
                    }
                }));
        passed("activation shape and finite-value guards");

        expect(IllegalArgumentException.class, "ARCHITECTURE_ALREADY_REGISTERED", () ->
                extended.register("QWEN3VL", d -> graph));
        passed("duplicate model adapter cannot silently override prior provider");

        System.out.println("KAI_MODEL_GRAPH_RUNTIME PASS tests=" + passes
                + " (portable graph infrastructure only; no GGUF numerical inference)");
    }

    private static Map<String,Object> metadata(String arch, int layers, int embedding) {
        Map<String,Object> m = new HashMap<>();
        m.put("general.architecture", arch);
        m.put(arch + ".block_count", layers);
        m.put(arch + ".embedding_length", embedding);
        return m;
    }
    private static final class IdentityKernel implements KAIExecutionGraphExecutor.KernelBinding {
        public boolean supports(KAIExecutionGraph.Node node) { return true; }
        public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) { return x[0]; }
    }
    private static void passed(String what) { System.out.println("PASS " + what); passes++; }
    private static void check(boolean condition, String what) {
        if (!condition) throw new AssertionError(what);
    }
    private static void expect(Class<? extends Throwable> type, String text, Runnable action) {
        try { action.run(); }
        catch (Throwable ex) {
            if (type.isInstance(ex) && ex.getMessage() != null && ex.getMessage().contains(text)) return;
            throw new AssertionError("Wrong failure, wanted " + type + "/" + text, ex);
        }
        throw new AssertionError("Expected failure " + type + "/" + text);
    }
}
