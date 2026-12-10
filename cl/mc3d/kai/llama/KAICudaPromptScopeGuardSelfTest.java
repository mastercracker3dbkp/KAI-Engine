package cl.mc3d.kai.llama;

/** v6.42.0 regression test for prompt CUDA model-scope isolation/reuse. */
public final class KAICudaPromptScopeGuardSelfTest {
    public static void main(String[] args) {
        var first = KAICudaPromptScopeGuard.assess("model-a", "", true);
        check(first.recover() && "RECOVER".equals(first.action()), "first prompt must recover scope");

        var repeated = KAICudaPromptScopeGuard.assess("model-a", "model-a", true);
        check(!repeated.recover() && "REUSE".equals(repeated.action()), "same model must reuse scope");

        // Context length is intentionally absent from the scope key: changing
        // context must not force a 4+ GB model re-upload for the same model.
        var contextChanged = KAICudaPromptScopeGuard.assess("model-a", "model-a", true);
        check(!contextChanged.recover(), "context change must keep same model scope");

        var switched = KAICudaPromptScopeGuard.assess("model-b", "model-a", true);
        check(switched.recover(), "different model must recover its own CUDA scope");

        var staleBootstrap = KAICudaPromptScopeGuard.assess("model-a", "model-a", false);
        check(staleBootstrap.recover(), "stale bootstrap must recover even for same model");

        var afterUnload = KAICudaPromptScopeGuard.assess("model-a", "", false);
        check(afterUnload.recover(), "unloaded model must recover on reload");

        System.out.println("KAICudaPromptScopeGuardSelfTest PASS v6.42.0 "
                + "multiPromptReuse=true contextReuse=true modelSwitchRecovery=true unloadReloadRecovery=true");
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
