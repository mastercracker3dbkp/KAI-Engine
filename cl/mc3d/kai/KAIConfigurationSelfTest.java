package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/** Verifies canonical per-instance configuration loading and atomic persistence. */
public final class KAIConfigurationSelfTest {
    private KAIConfigurationSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-config-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "config-selftest-01");
            KAIHome.initialize();

            Properties integration = new Properties();
            integration.setProperty("cache", "CONFIG_GROUP");
            integration.setProperty("cipherMessage", "false");
            KAIConfiguration.storeIntegration(integration, "selftest");
            Properties loadedIntegration = KAIConfiguration.loadIntegration();
            require("CONFIG_GROUP".equals(loadedIntegration.getProperty("cache")), "integration load/store");

            Properties runtime = new Properties();
            runtime.setProperty("model.path", "model.gguf");
            KAIConfiguration.storeRuntime(runtime, "selftest");
            Properties loadedRuntime = KAIConfiguration.loadRuntime();
            require("model.gguf".equals(loadedRuntime.getProperty("model.path")), "runtime load/store");

            require(KAIConfiguration.integrationFile().startsWith(KAIHome.getConfigHome()), "integration path");
            require(KAIConfiguration.runtimeFile().startsWith(KAIHome.getConfigHome()), "runtime path");
            System.out.println("[KAI-CONFIG-SELFTEST] PASS config=" + KAIHome.getConfigHome());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean ok, String label) {
        if (!ok) throw new AssertionError("KAIConfigurationSelfTest failed: " + label);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
