package cl.mc3d.kai.llama.runtime;

import java.util.Objects;

/**
 * Verifiable per-graph dispatch report. Numerical correctness is NOT implied
 * by having a selected device; CUDA requires a separately certified kernel.
 */
public final class KAIExecutionBackendCoverage {
    private KAIExecutionBackendCoverage() { }
    public record Report(int operators, int cpuOperators, int cudaOperators) {
        public Report {
            if (operators<1 || cpuOperators<0 || cudaOperators<0
                    || cpuOperators+cudaOperators!=operators)
                throw new IllegalArgumentException("GRAPH_BACKEND_REPORT_INCONSISTENT");
        }
        public boolean cudaSelected() { return cudaOperators>0; }
        public boolean cpuOnly() { return cpuOperators==operators; }
        public String label() { return cpuOnly()?"CPU_GRAPH_REFERENCE":
                cudaOperators==operators?"CUDA_GRAPH_CERTIFIED_OPERATORS":"MIXED_CPU_CUDA_OPERATORS"; }
    }
    public static Report inspect(KAIExecutionGraph graph, KAIBackendKernelBinding kernels) {
        Objects.requireNonNull(graph);Objects.requireNonNull(kernels);
        int cpu=0,gpu=0;
        for(KAIExecutionGraph.Node node:graph.nodes()) {
            var choice=kernels.selected(node);
            if(choice==null)
                throw new UnsupportedOperationException("GRAPH_BACKEND_NODE_UNAVAILABLE "
                        + node.operation() + " layer="+node.layer());
            if(choice==KAIBackendKernelBinding.Device.CUDA)gpu++;
            else cpu++;
        }
        return new Report(graph.nodes().size(),cpu,gpu);
    }
}
