package cl.mc3d.kai.llama;

/**
 * Logical execution backend selected by KAI.
 *
 * <p>CUDA is accessed directly by the KAICuda* runtimes and CPU remains
 * the portable fallback. Model storage (MMAP/RAM/IGNITE contract) is
 * independent from this value.</p>
 */
public enum KAILlamaBackend {

    /** Force/describe CPU execution. */
    CPU,

    /** Preferred direct CUDA execution with automatic CPU fallback. */
    CUDA_CPU,

    /** Distributed KAI execution; each node may use CUDA_CPU locally. */
    DISTRIBUTED
}
