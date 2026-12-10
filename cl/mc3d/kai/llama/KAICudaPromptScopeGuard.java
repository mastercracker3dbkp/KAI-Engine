package cl.mc3d.kai.llama;

/**
 * v6.42.0 model-scope guard for the process-wide CUDA production runtime.
 *
 * <p>The CUDA K-quant runtime is process-wide while KAI may keep multiple
 * logical models resident.  A prompt may reuse the current CUDA scope only
 * when the active scope belongs to the exact model and the production
 * bootstrap is still ready.  Otherwise the owning model must recover its
 * CUDA scope before inference.</p>
 */
public final class KAICudaPromptScopeGuard {
    private KAICudaPromptScopeGuard() { }

    public record Decision(boolean recover, String action, String requestedModel,
            String activeModel, boolean bootstrapReady) { }

    public static Decision assess(String requestedModel, String activeModel, boolean bootstrapReady) {
        String requested = normalize(requestedModel);
        String active = normalize(activeModel);
        if (requested.isEmpty()) {
            throw new IllegalArgumentException("requested CUDA model scope is blank");
        }
        boolean same = requested.equals(active);
        boolean recover = !same || !bootstrapReady;
        return new Decision(recover, recover ? "RECOVER" : "REUSE",
                requested, active, bootstrapReady);
    }

    private static String normalize(String value) {
        return value == null ? "" : value.trim();
    }
}
