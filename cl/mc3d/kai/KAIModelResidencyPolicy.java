package cl.mc3d.kai;

/**
 * Generic, model-type-neutral residency policy resolved locally on each node.
 *
 * <p>Precedence is model-id, model-kind, then node default. This lets a large
 * RAM/VRAM node pin selected models while a smaller node keeps the same models
 * merely cached, without embedding LLM/VL/TTS/STT-specific rules in Engine.</p>
 */
public final class KAIModelResidencyPolicy {
    private KAIModelResidencyPolicy() { }

    public record Decision(KAIModelRetentionMode mode, boolean pinned,
            boolean evictable, int priority, boolean retainOnHandleClose,
            String source) { }

    public static Decision resolve(KAIModelKey key) {
        if (key == null) throw new IllegalArgumentException("model key is null");
        String id = key.id();
        String kind = normalize(key.kind());

        String idKey = "kai.model.retention.id." + id;
        String kindKey = "kai.model.retention.kind." + kind;
        String defaultKey = "kai.model.retention.default";

        String raw = firstProperty(idKey, kindKey, defaultKey);
        String source;
        KAIModelRetentionMode mode;
        if (raw != null) {
            source = System.getProperty(idKey) != null ? idKey
                    : System.getProperty(kindKey) != null ? kindKey : defaultKey;
            mode = KAIModelRetentionMode.parse(raw, KAIModelRetentionMode.CACHED);
        } else if (Boolean.getBoolean("kai.model.pinned.default")) {
            source = "kai.model.pinned.default(legacy)";
            mode = KAIModelRetentionMode.PINNED;
        } else {
            source = "default:CACHED";
            mode = KAIModelRetentionMode.CACHED;
        }

        String idPriority = "kai.model.priority.id." + id;
        String kindPriority = "kai.model.priority.kind." + kind;
        int priority = intProperty(idPriority,
                intProperty(kindPriority, Integer.getInteger("kai.model.priority.default", 0)));

        boolean evictable = !Boolean.getBoolean("kai.model.noEvict.default");
        if (mode == KAIModelRetentionMode.PINNED) evictable = true; // pinned is the stronger gate.

        return new Decision(mode, mode.pinned(), evictable, priority,
                mode.retainOnHandleClose(), source);
    }

    public static void apply(KAIModelLease lease) {
        if (lease == null) throw new IllegalArgumentException("lease is null");
        Decision d = resolve(lease.modelKey());
        lease.configureResidencyPolicy(d);
        System.out.println("[KAI-MODEL-RETENTION] model=" + lease.modelKey().id()
                + " kind=" + lease.modelKey().kind()
                + " mode=" + d.mode()
                + " pinned=" + d.pinned()
                + " evictable=" + d.evictable()
                + " priority=" + d.priority()
                + " retainOnHandleClose=" + d.retainOnHandleClose()
                + " source=" + d.source());
    }

    private static String normalize(String value) {
        if (value == null || value.isBlank()) return "UNKNOWN";
        return value.trim().toUpperCase(java.util.Locale.ROOT).replaceAll("[^A-Z0-9._-]", "_");
    }

    private static String firstProperty(String... keys) {
        for (String key : keys) {
            String value = System.getProperty(key);
            if (value != null && !value.isBlank()) return value;
        }
        return null;
    }

    private static int intProperty(String key, int fallback) {
        String value = System.getProperty(key);
        if (value == null || value.isBlank()) return fallback;
        try { return Integer.parseInt(value.trim()); }
        catch (NumberFormatException ignored) { return fallback; }
    }
}
