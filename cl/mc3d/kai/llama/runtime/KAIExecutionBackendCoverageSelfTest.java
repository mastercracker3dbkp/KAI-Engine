package cl.mc3d.kai.llama.runtime;

/** Backend audit does not certify CUDA by inference from a successful CPU path. */
public final class KAIExecutionBackendCoverageSelfTest {
    private KAIExecutionBackendCoverageSelfTest() { }
    public static void main(String[] ignored) {
        var graph=KAIExecutionGraph.builder(2)
                .add("a",KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,0,
                        KAIExecutionGraph.StateKind.RECURRENT,KAIExecutionGraph.INPUT)
                .add("b",KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,1,
                        KAIExecutionGraph.StateKind.KV_CACHE,"a").build();
        KAIBackendKernelBinding.Kernel noop=new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) {return true;}
            public float[] invoke(KAIExecutionGraph.Node node,float[][] in,int pos) {return in[0];}
        };
        var cpu=KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.PREFER_CUDA)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,noop,noop,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,noop,noop,false).build();
        var report=KAIExecutionBackendCoverage.inspect(graph,cpu);
        if(report.operators()!=2 || !report.cpuOnly() || report.cudaSelected())
            throw new AssertionError("non-certified CUDA selected");
        var mixed=KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.PREFER_CUDA)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,noop,noop,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,noop,noop,true).build();
        var second=KAIExecutionBackendCoverage.inspect(graph,mixed);
        if(second.cpuOperators()!=1 || second.cudaOperators()!=1)
            throw new AssertionError("per-operator CUDA selection failed");
        var required=KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.REQUIRE_CUDA)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,noop,noop,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,noop,noop,true).build();
        boolean rejected=false;
        try {KAIExecutionBackendCoverage.inspect(graph,required);}
        catch(UnsupportedOperationException e) {rejected=e.getMessage().contains("NODE_UNAVAILABLE");}
        if(!rejected)throw new AssertionError("uncertified CUDA must fail closed");
        System.out.println("KAI_BACKEND_COVERAGE PASS checks=3");
    }
}
