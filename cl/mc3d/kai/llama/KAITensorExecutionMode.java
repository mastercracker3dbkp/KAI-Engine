package cl.mc3d.kai.llama;

/**
 * Physical execution mode selected for a KAI tensor operation.
 *
 * <p>Dedicated KAICuda* runtimes are attempted before this generic router.
 * The generic Phoenix-compute value remains for non-AWT implementations and
 * compatibility with older probes, while CPU_FALLBACK is the authoritative
 * portable fallback. AWT/Java2D/OpenGL is no longer an inference mode.</p>
 */
public enum KAITensorExecutionMode {

    /** Generic Phoenix compute capability, reserved for non-graphics backends. */
    PHOENIX_GPU_GENERAL,

    /** Portable CPU fallback. */
    CPU_FALLBACK
}
