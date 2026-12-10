package cl.mc3d.kai.llama;

/**
 * State produced by an architecture-specific context factory. The same
 * KAILlamaRuntime and llama-compatible API dispatch through its owner, while
 * legacy Qwen3-VL/Transformer states continue to use the established engine.
 */
public interface KAIArchitectureBoundState extends KAIContextState {
    KAILlamaInferenceEngine inferenceEngine();
}
