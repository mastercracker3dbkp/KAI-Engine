package cl.mc3d.kai.llama.runtime;

/**
 * Registered model-specific graph construction. New models add an adapter;
 * decoder and backend selection do not branch on model filenames.
 */
@FunctionalInterface
public interface KAIArchitectureAdapter {
    KAIExecutionGraph buildGraph(KAIModelDescriptor descriptor);
}
