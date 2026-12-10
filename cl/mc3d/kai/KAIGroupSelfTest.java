package cl.mc3d.kai;

import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/** Basic filesystem contract test for per-instance KAI groups. */
public final class KAIGroupSelfTest {
    private KAIGroupSelfTest() {}

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-group-selftest-");
        try {
            System.setProperty("kai.home", tmp.toString());
            System.setProperty("kai.instance.id", "kai-test-01");
            KAIHome.initialize();

            Properties legacy = new Properties();
            legacy.setProperty("cache", "CLIENT_A");
            legacy.setProperty("cacheLocalIp", "127.0.0.1:10800");
            legacy.setProperty("cipherMessage", "true");
            legacy.setProperty("keyStorePass", "not-copied-to-group");

            Path config = KAIConfiguration.integrationFile();
            try (OutputStream out = Files.newOutputStream(config)) { legacy.store(out, "test"); }

            KAIGroup group = KAIGroupManager.synchronizeInstanceConfiguration().orElseThrow();
            require("CLIENT_A".equals(group.id()), "group id");
            require("CLIENT_A".equals(group.cacheName()), "cache mapping");
            require(group.cipherMessage(), "cipher flag");
            require(Files.isDirectory(group.securityHome()), "security dir");
            require(Files.isDirectory(group.stateHome()), "state dir");
            require(Files.isRegularFile(group.propertiesFile()), "group.properties");

            Properties groupProps = new Properties();
            try (InputStream in = Files.newInputStream(group.propertiesFile())) { groupProps.load(in); }
            require(!groupProps.containsKey("keyStorePass"), "password must not be duplicated");

            Properties configProps = new Properties();
            try (InputStream in = Files.newInputStream(config)) { configProps.load(in); }
            require("CLIENT_A".equals(configProps.getProperty("kai.group.active")), "active group marker");
            require("not-copied-to-group".equals(configProps.getProperty("keyStorePass")), "legacy compatibility");
            require(KAIGroupManager.listGroups().size() == 1, "group registry listing");

            System.out.println("KAIGroupSelfTest OK: " + group.home());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean condition, String label) {
        if (!condition) throw new IllegalStateException("FAILED: " + label);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
