package cl.mc3d.kai;

import java.nio.file.Path;

/** Certifies v6.51.2 low-RAM execution-vs-retention split. */
public final class KAIAdaptiveRetentionPressureSelfTest {
    private KAIAdaptiveRetentionPressureSelfTest() { }

    public static void main(String[] args) {
        String oldFree = System.getProperty("kai.ram.freeBytes.override");
        String oldTotal = System.getProperty("kai.ram.totalBytes.override");
        try {
            long gib = 1024L * 1024L * 1024L;
            long mib = 1024L * 1024L;
            long total = 16L * gib;
            long free = 3860L * mib; // mirrors the reported ~4.0 GB free condition
            long model = 4683073248L;
            System.setProperty("kai.ram.totalBytes.override", Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));

            KAIModelKey key = KAIModelKey.of("LLM_GGUF",
                    Path.of("adaptive-low-ram-selftest.gguf"));

            KAIResourceManager.HostExecutionAdmission cached =
                    KAIResourceManager.admitHostForExecution(
                            key, model, KAIModelRetentionMode.CACHED, true);
            require(cached.effectiveRetention() == KAIModelRetentionMode.TRANSIENT,
                    "CACHED must downgrade to TRANSIENT under pressure");
            require(!cached.fullPageInAllowed(),
                    "transient pressure execution must skip eager full-file page-in");
            require(cached.effectiveFreeBytes() >= cached.executionFloorBytes(),
                    "execution floor must remain protected");

            boolean pinnedRejected = false;
            try {
                KAIResourceManager.admitHostForExecution(
                        key, model, KAIModelRetentionMode.PINNED, false);
            } catch (KAILocalResourceAdmissionException expected) {
                pinnedRejected = "PINNED_REQUIRES_CACHE_SAFE_RAM".equals(expected.reasonCode());
            }
            require(pinnedRejected, "PINNED must not be silently downgraded");

            System.out.println("[KAI-ADAPTIVE-RETENTION-PRESSURE-SELFTEST] PASS " + KAIVersion.VERSION
                    + " free=" + free
                    + " model=" + model
                    + " executionFloor=" + cached.executionFloorBytes()
                    + " effectiveRetention=" + cached.effectiveRetention()
                    + " fullPageInAllowed=" + cached.fullPageInAllowed());
        } finally {
            restore("kai.ram.freeBytes.override", oldFree);
            restore("kai.ram.totalBytes.override", oldTotal);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
