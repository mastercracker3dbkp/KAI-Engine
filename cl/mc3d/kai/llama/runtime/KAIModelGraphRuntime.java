package cl.mc3d.kai.llama.runtime;

import java.util.Objects;

/** Shared architectural entry point; neither loader nor executor is model-specific. */
public final class KAIModelGraphRuntime {
    private final KAIArchitectureRegistry registry;
    public KAIModelGraphRuntime(KAIArchitectureRegistry registry) {
        this.registry = Objects.requireNonNull(registry, "registry");
    }
    public static KAIModelGraphRuntime defaults() {
        return new KAIModelGraphRuntime(KAIArchitectureRegistry.defaults());
    }
    public KAIExecutionGraph compile(KAIModelDescriptor descriptor) {
        return registry.compile(descriptor);
    }
    public float[] execute(KAIExecutionGraph graph, float[] input, int position,
            KAIExecutionGraphExecutor.KernelBinding kernels) {
        return KAIExecutionGraphExecutor.execute(graph, input, position, kernels);
    }
}
