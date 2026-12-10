package cl.mc3d.kai.llama;

/**
 * Signals that the authoritative KV history is resident on the CUDA device
 * while a CPU path requested historical K/V that has intentionally not been
 * mirrored to host memory.
 *
 * <p>The caller must replay/rebuild the context on CPU or explicitly restore
 * the host mirror from a checkpoint.  KAI must never silently read zero-filled
 * host pages as if they were valid KV state.</p>
 */
public final class KAIKVHostMirrorUnavailableException extends IllegalStateException {
    public KAIKVHostMirrorUnavailableException(String message) {
        super(message);
    }
}
