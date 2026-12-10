package cl.mc3d.kai.llama.runtime;

import java.util.EnumMap;
import java.util.Map;
import java.util.Objects;

/**
 * Device-neutral kernel registry. CUDA kernels are admitted only when their
 * provider reports a certified, available implementation for the operation.
 * An error after kernel invocation is propagated; replay on CPU would corrupt
 * stateful KV/recurrent execution and is explicitly forbidden.
 */
public final class KAIBackendKernelBinding implements KAIExecutionGraphExecutor.BatchKernelBinding {
    public enum Device { CPU, CUDA }
    public enum Policy { CPU_ONLY, PREFER_CUDA, REQUIRE_CUDA }
    public interface Kernel {
        boolean supports(KAIExecutionGraph.Node node);
        float[] invoke(KAIExecutionGraph.Node node, float[][] inputs, int position);
        /** Default causal path; architecture bindings may override with
         * mathematically equivalent batched projection operators. */
        default float[][] invokeBatch(KAIExecutionGraph.Node node, float[][] inputs, int start) {
            float[][] out=new float[inputs.length][];
            for(int i=0;i<inputs.length;i++)out[i]=invoke(node,new float[][]{inputs[i]},start+i);
            return out;
        }
    }
    private record Entry(Kernel cpu, Kernel cuda, boolean cudaCertified) { }
    private final Map<KAIExecutionGraph.Operation, Entry> entries;
    private final Policy policy;

    private KAIBackendKernelBinding(Map<KAIExecutionGraph.Operation, Entry> registered, Policy policy) {
        this.entries = Map.copyOf(registered);
        this.policy = policy;
    }
    public Device selected(KAIExecutionGraph.Node node) {
        Objects.requireNonNull(node, "node");
        Entry e = entries.get(node.operation());
        if (e == null) return null;
        if (policy != Policy.CPU_ONLY && e.cudaCertified && e.cuda != null && e.cuda.supports(node))
            return Device.CUDA;
        if (policy != Policy.REQUIRE_CUDA && e.cpu != null && e.cpu.supports(node))
            return Device.CPU;
        return null;
    }
    @Override public boolean supports(KAIExecutionGraph.Node node) { return selected(node) != null; }
    @Override public boolean supportsBatch(KAIExecutionGraph.Node node) { return supports(node); }
    @Override public float[][] invokeBatch(KAIExecutionGraph.Node node, float[][] inputs, int start) {
        Device device=selected(node);
        if(device==null)throw new UnsupportedOperationException("GRAPH_BATCH_OPERATOR_UNAVAILABLE "+node.id());
        Entry entry=entries.get(node.operation());
        return (device==Device.CUDA?entry.cuda:entry.cpu).invokeBatch(node,inputs,start);
    }
    @Override public float[] invoke(KAIExecutionGraph.Node node, float[][] x, int position) {
        Device selected = selected(node);
        if (selected == null)
            throw new UnsupportedOperationException("GRAPH_BACKEND_OPERATOR_UNAVAILABLE " + node.operation());
        Entry e = entries.get(node.operation());
        // No retry on failure: a stateful operation may have mutated memory.
        return (selected == Device.CUDA ? e.cuda : e.cpu).invoke(node, x, position);
    }
    public static Builder builder(Policy policy) { return new Builder(policy); }
    public static final class Builder {
        private final EnumMap<KAIExecutionGraph.Operation, Entry> entries =
                new EnumMap<>(KAIExecutionGraph.Operation.class);
        private final Policy policy;
        private Builder(Policy policy) { this.policy = Objects.requireNonNull(policy); }
        public Builder register(KAIExecutionGraph.Operation op, Kernel cpu, Kernel cuda, boolean cudaCertified) {
            Objects.requireNonNull(op, "op");
            if (cudaCertified && cuda == null)
                throw new IllegalArgumentException("GRAPH_CERTIFIED_CUDA_KERNEL_MISSING " + op);
            if (cpu == null && cuda == null)
                throw new IllegalArgumentException("GRAPH_NO_KERNEL " + op);
            if (entries.putIfAbsent(op, new Entry(cpu, cuda, cudaCertified)) != null)
                throw new IllegalArgumentException("GRAPH_DUPLICATE_BACKEND " + op);
            return this;
        }
        public KAIBackendKernelBinding build() { return new KAIBackendKernelBinding(entries, policy); }
    }
}
