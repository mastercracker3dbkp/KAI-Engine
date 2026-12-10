package cl.mc3d.kai.llama.runtime;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/** Pure-Java architecture/session/backend tests; no claims about real GGUF/CUDA. */
public final class KAIExecutionSessionSelfTest {
    private static int passed;
    private KAIExecutionSessionSelfTest() { }
    private static final class State implements KAIExecutionSession.State {
        private final KAIExecutionGraph.StateKind kind;
        private int tokens;
        State(KAIExecutionGraph.StateKind kind) { this.kind = kind; }
        public KAIExecutionGraph.StateKind kind() { return kind; }
        public long usedTokens() { return tokens; }
        public void clear() { tokens = 0; }
        void step() { tokens++; }
    }
    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
    private static void pass(String message) { System.out.println("PASS " + (++passed) + " " + message); }
    private static void fails(Class<? extends Throwable> klass, String part, Runnable action) {
        try { action.run(); } catch (Throwable e) {
            if (klass.isInstance(e) && e.getMessage() != null && e.getMessage().contains(part)) return;
            throw new AssertionError("Expected " + klass.getSimpleName() + " with " + part, e);
        }
        throw new AssertionError("Expected " + klass.getSimpleName() + " with " + part);
    }

    public static void main(String[] ignored) {
        KAIExecutionGraph graph = KAIExecutionGraph.builder(3)
                .add("delta", KAIExecutionGraph.Operation.GATED_DELTA_BLOCK, 0,
                        KAIExecutionGraph.StateKind.RECURRENT, KAIExecutionGraph.INPUT)
                .add("attention", KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK, 1,
                        KAIExecutionGraph.StateKind.KV_CACHE, "delta").build();
        State recurrent = new State(KAIExecutionGraph.StateKind.RECURRENT);
        State kv = new State(KAIExecutionGraph.StateKind.KV_CACHE);
        KAIExecutionSession session = new KAIExecutionSession(graph,
                Map.of("delta", recurrent, "attention", kv));
        var kernels = new KAIExecutionGraphExecutor.KernelBinding() {
            public boolean supports(KAIExecutionGraph.Node node) { return true; }
            public float[] invoke(KAIExecutionGraph.Node node, float[][] operands, int position) {
                if (node.state() == KAIExecutionGraph.StateKind.RECURRENT) recurrent.step();
                else kv.step();
                float[] next = operands[0].clone();
                next[0] += node.layer() + 1;
                return next;
            }
        };
        for (int position=0; position<7; position++) {
            float[] result = KAIExecutionGraphExecutor.execute(graph,new float[]{1,2,3},position,kernels,session);
            check(result[0] == 4 && session.position() == position+1,
                    "forward+commit at " + position);
        }
        check(kv.usedTokens() == 7 && recurrent.usedTokens() == 7, "hybrid state continuity");
        pass("7-token interleaved recurrent+KV sequence and token commits");

        fails(IllegalArgumentException.class,"POSITION_OR_GRAPH_MISMATCH", () ->
                KAIExecutionGraphExecutor.execute(graph,new float[]{1,2,3},6,kernels,session));
        check(!session.failed() && session.position()==7,"reject out-of-order without mutating");
        pass("out-of-order request rejected before mutating memories");

        var unsupported = new KAIExecutionGraphExecutor.KernelBinding() {
            public boolean supports(KAIExecutionGraph.Node node) { return node.layer() == 0; }
            public float[] invoke(KAIExecutionGraph.Node node,float[][] operands,int pos) {
                throw new AssertionError("preflight should prevent invocation");
            }
        };
        fails(UnsupportedOperationException.class,"GRAPH_OPERATOR_NOT_IMPLEMENTED", () ->
                KAIExecutionGraphExecutor.execute(graph,new float[]{1,2,3},7,unsupported,session));
        check(!session.failed() && recurrent.tokens==7 && kv.tokens==7,"preflight does not mutate");
        pass("unavailable hybrid operator fails before ANY state change");

        var partial = new KAIExecutionGraphExecutor.KernelBinding() {
            public boolean supports(KAIExecutionGraph.Node node) { return true; }
            public float[] invoke(KAIExecutionGraph.Node node,float[][] operands,int pos) {
                if (node.layer()==0) recurrent.step();
                else throw new IllegalStateException("synthetic attention failure");
                return operands[0];
            }
        };
        fails(IllegalStateException.class,"synthetic attention failure", () ->
                KAIExecutionGraphExecutor.execute(graph,new float[]{1,2,3},7,partial,session));
        check(session.failed() && recurrent.tokens==8 && kv.tokens==7,"poison on partial failure");
        fails(IllegalStateException.class,"REQUIRES_RESET", () ->
                KAIExecutionGraphExecutor.execute(graph,new float[]{1,2,3},7,kernels,session));
        session.clear();
        check(!session.failed() && session.position()==0 && recurrent.tokens==0 && kv.tokens==0,"reset");
        pass("partial state failure poisons sequence until all states reset");

        State isolatedR = new State(KAIExecutionGraph.StateKind.RECURRENT);
        State isolatedK = new State(KAIExecutionGraph.StateKind.KV_CACHE);
        new KAIExecutionSession(graph,Map.of("delta",isolatedR,"attention",isolatedK));
        check(isolatedR.tokens==0 && recurrent.tokens==0 && isolatedK!=kv,"sequence isolation");
        pass("independent sequence memory allocation");

        fails(IllegalArgumentException.class,"GRAPH_STATE_KIND_MISMATCH", () ->
                new KAIExecutionSession(graph,Map.of("delta",new State(KAIExecutionGraph.StateKind.KV_CACHE),
                        "attention",new State(KAIExecutionGraph.StateKind.KV_CACHE))));
        fails(IllegalArgumentException.class,"GRAPH_EXTRA_OR_MISSING_MEMORY", () ->
                new KAIExecutionSession(graph,Map.of("delta",new State(KAIExecutionGraph.StateKind.RECURRENT),
                        "attention",new State(KAIExecutionGraph.StateKind.KV_CACHE),
                        "other",new State(KAIExecutionGraph.StateKind.RECURRENT))));
        pass("memory type and topology validation");

        AtomicInteger cpuCalls = new AtomicInteger();
        AtomicInteger gpuCalls = new AtomicInteger();
        KAIBackendKernelBinding.Kernel cpu = new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) { return true; }
            public float[] invoke(KAIExecutionGraph.Node n, float[][] x, int p) {
                cpuCalls.incrementAndGet(); return x[0];
            }
        };
        KAIBackendKernelBinding.Kernel cuda = new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) { return true; }
            public float[] invoke(KAIExecutionGraph.Node n, float[][] x, int p) {
                gpuCalls.incrementAndGet(); return x[0];
            }
        };
        var node = graph.nodes().get(0);
        var cpuFallback = KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.PREFER_CUDA)
                .register(node.operation(),cpu,cuda,false).build();
        check(cpuFallback.selected(node)==KAIBackendKernelBinding.Device.CPU,"uncertified cuda refused");
        cpuFallback.invoke(node,new float[][]{{1,2,3}},0);
        check(cpuCalls.get()==1 && gpuCalls.get()==0,"cpu fallback");
        pass("uncertified CUDA cannot be selected; CPU fallback only before invocation");

        var gpu = KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.PREFER_CUDA)
                .register(node.operation(),cpu,cuda,true).build();
        check(gpu.selected(node)==KAIBackendKernelBinding.Device.CUDA,"certified cuda selected");
        gpu.invoke(node,new float[][]{{1,2,3}},0);
        check(gpuCalls.get()==1,"CUDA mock selected");
        pass("registered/certified CUDA operator can be selected (mock only)");

        var cudaRequired = KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.REQUIRE_CUDA)
                .register(node.operation(),cpu,cuda,false).build();
        check(!cudaRequired.supports(node),"CUDA_REQUIRED rejects uncertified");
        pass("REQUIRE_CUDA refuses CPU and uncertified GPU");

        KAIBackendKernelBinding.Kernel brokenCuda = new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node n) { return true; }
            public float[] invoke(KAIExecutionGraph.Node n,float[][] x,int p) {
                throw new IllegalStateException("simulated CUDA corruption");
            }
        };
        var broken = KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.PREFER_CUDA)
                .register(node.operation(),cpu,brokenCuda,true).build();
        fails(IllegalStateException.class,"simulated CUDA corruption", () ->
                broken.invoke(node,new float[][]{{1,2,3}},0));
        check(cpuCalls.get()==1,"never replay stateful CUDA on CPU after runtime failure");
        pass("runtime CUDA failures never silently replay on CPU");

        System.out.println("KAI EXECUTION SESSION/BACKEND: " + passed + " PASS (portable; not CUDA certification)");
    }
}
