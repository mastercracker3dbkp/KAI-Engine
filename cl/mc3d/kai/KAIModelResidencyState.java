package cl.mc3d.kai;

/**
 * Lifecycle state of a node-local model residency.
 *
 * <p>Ownership and GPU/CPU placement are node-local. LOADING_* describes an
 * acquired owner preparing the selected backend; *_RESIDENT is the published
 * ready state consumed by local-node scheduling/delegation layers.</p>
 */
public enum KAIModelResidencyState {
    RESERVED,
    LOADING_GPU,
    GPU_RESIDENT,
    LOADING_CPU,
    CPU_RESIDENT,
    DEMOTING_GPU_TO_CPU,
    EVICTING,
    EVICTED,
    FAILED
}
