package cl.mc3d.kai;

/**
 * Opt-in, thread-scoped execution policy for the standalone KAILlamaTestMain
 * Task Builder.  Production and the other consoles retain their normal node-
 * local ownership/delegation behavior.
 */
public final class KAIStandaloneTestScope implements AutoCloseable {
    private static final ThreadLocal<Boolean> ENABLED = ThreadLocal.withInitial(() -> false);
    private final boolean previous;
    private KAIStandaloneTestScope() {
        previous = ENABLED.get();
        ENABLED.set(true);
    }
    public static KAIStandaloneTestScope enter() { return new KAIStandaloneTestScope(); }
    public static boolean active() { return ENABLED.get(); }
    @Override public void close() { ENABLED.set(previous); }
}
