package cl.mc3d.kai;

/**
 * Node-local retention intent for a heavy model runtime.
 *
 * <p>Retention is independent from model type and CPU/GPU placement:</p>
 * <ul>
 *   <li>{@link #TRANSIENT}: unload when the last local handle closes.</li>
 *   <li>{@link #CACHED}: keep idle while resources permit; eviction is allowed.</li>
 *   <li>{@link #PINNED}: keep resident on this node; normal pressure eviction is blocked.</li>
 * </ul>
 */
public enum KAIModelRetentionMode {
    TRANSIENT,
    CACHED,
    PINNED;

    public boolean retainOnHandleClose() { return this != TRANSIENT; }
    public boolean pinned() { return this == PINNED; }

    public static KAIModelRetentionMode parse(String value, KAIModelRetentionMode fallback) {
        if (value == null || value.isBlank()) return fallback;
        try { return valueOf(value.trim().toUpperCase(java.util.Locale.ROOT)); }
        catch (IllegalArgumentException ignored) { return fallback; }
    }
}
