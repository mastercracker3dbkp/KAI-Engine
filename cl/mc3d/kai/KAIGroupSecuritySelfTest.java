package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/** Verifies non-destructive migration of a legacy group PFX into instance/group security. */
public final class KAIGroupSecuritySelfTest {
    private KAIGroupSecuritySelfTest() {
    }

    public static void main(String[] args) throws Exception {
        Path root = Files.createTempDirectory("kai-group-security-selftest-");
        Path work = root.resolve("work");
        Files.createDirectories(work);
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldUserDir = System.getProperty("user.dir");
        try {
            System.setProperty("kai.home", root.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "secure-node");
            System.setProperty("user.dir", work.toString());
            KAIHome.initialize();

            Path legacy = work.resolve("CLIENT_SEC.pfx");
            byte[] marker = new byte[] {1, 2, 3, 4, 5};
            Files.write(legacy, marker);

            Properties p = new Properties();
            p.setProperty("cache", "CLIENT_SEC");
            p.setProperty("cacheLocalIp", "127.0.0.1:10800");
            p.setProperty("cipherMessage", "true");

            Path resolved = KAIGroupSecurity.resolveKeyStore(p);
            Path expected = KAIHome.groupSecurityHome("CLIENT_SEC").resolve("CLIENT_SEC.pfx");
            require(expected.equals(resolved), "canonical path");
            require(Files.isRegularFile(resolved), "migrated pfx");
            require(Files.isRegularFile(legacy), "legacy pfx preserved");
            require(java.util.Arrays.equals(marker, Files.readAllBytes(resolved)), "copied bytes");
            System.out.println("KAIGroupSecuritySelfTest PASS: " + resolved);
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
            restore("user.dir", oldUserDir);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }

    private static void require(boolean condition, String label) {
        if (!condition) throw new AssertionError("KAIGroupSecuritySelfTest failed: " + label);
    }
}
