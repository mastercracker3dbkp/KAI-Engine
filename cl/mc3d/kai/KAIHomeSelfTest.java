package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;

/** Lightweight filesystem contract test for the per-instance KAI home layout. */
public final class KAIHomeSelfTest {
    private KAIHomeSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-home-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "selftest-01");
            Files.createDirectories(KAIHome.getBaseHome());
            Files.writeString(KAIHome.getBaseHome().resolve(KAIConfiguration.RUNTIME_CONFIG_FILE), "legacy=true\n");
            Files.writeString(KAIHome.getBaseHome().resolve(KAIConfiguration.INTEGRATION_CONFIG_FILE), "cache=SELFTEST\n");
            KAIHome.initialize();

            require(KAIHome.getInstanceHome().endsWith(Path.of("instances", "selftest-01")), "instance home");
            require(Files.isDirectory(KAIHome.getConfigHome()), "config");
            require(Files.isDirectory(KAIHome.getGroupsHome()), "groups");
            require(Files.isDirectory(KAIHome.getTasksInboxHome()), "tasks/inbox");
            require(Files.isDirectory(KAIHome.getTasksRunningHome()), "tasks/running");
            require(Files.isDirectory(KAIHome.getTasksCompletedHome()), "tasks/completed");
            require(Files.isDirectory(KAIHome.getTasksFailedHome()), "tasks/failed");
            require(Files.isDirectory(KAIHome.getModelsHome()), "models");
            require(Files.isDirectory(KAIHome.getCacheHome()), "cache");
            require(Files.isDirectory(KAIHome.getLogsHome()), "logs");
            require(Files.isRegularFile(KAIHome.getRegistryFile()), "registry.properties");
            require(Files.isRegularFile(KAIHome.configFile(KAIHome.INSTANCE_PROPERTIES_FILE)), "instance.properties");
            require(Files.isRegularFile(KAIHome.configFile(KAIConfiguration.RUNTIME_CONFIG_FILE)), "legacy config migration");
            require(Files.readString(KAIHome.configFile(KAIConfiguration.RUNTIME_CONFIG_FILE)).contains("legacy=true"), "legacy config content");
            require(Files.isRegularFile(KAIHome.configFile(KAIConfiguration.INTEGRATION_CONFIG_FILE)), "legacy console config migration");
            require(Files.readString(KAIHome.configFile(KAIConfiguration.INTEGRATION_CONFIG_FILE)).contains("cache=SELFTEST"), "legacy console config content");
            System.out.println("[KAI-HOME-SELFTEST] PASS instance=" + KAIHome.getInstanceId()
                    + " home=" + KAIHome.getInstanceHome());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean ok, String what) {
        if (!ok) throw new AssertionError("Missing/invalid KAI home component: " + what);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
