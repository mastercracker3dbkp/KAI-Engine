package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Properties;

/**
 * Logical KAI group backed by the existing Ignite cache/table configuration.
 *
 * <p>This class does not start, stop or reconfigure Apache Ignite. It gives KAI
 * an explicit filesystem identity for the already existing {@code cache}
 * concept used by the legacy integration code.</p>
 */
public final class KAIGroup {
    public static final String GROUP_PROPERTIES_FILE = "group.properties";
    public static final String DEFAULT_KEYSTORE_TYPE = "PKCS12";

    private final String id;
    private final String cacheName;
    private final String localIp;
    private final boolean cipherMessage;
    private final String keyStoreFile;
    private final String keyStoreAlias;
    private final String keyStoreType;

    public KAIGroup(String id, String cacheName, String localIp, boolean cipherMessage,
                    String keyStoreFile, String keyStoreAlias, String keyStoreType) {
        this.id = requireText(id, "group id");
        this.cacheName = requireText(cacheName, "Ignite cache/table name");
        this.localIp = valueOrEmpty(localIp);
        this.cipherMessage = cipherMessage;
        this.keyStoreAlias = valueOrDefault(keyStoreAlias, this.cacheName);
        this.keyStoreType = valueOrDefault(keyStoreType, DEFAULT_KEYSTORE_TYPE);
        this.keyStoreFile = valueOrDefault(keyStoreFile,
                securityHome().resolve(this.cacheName + ".pfx").toString());
    }

    public String id() { return id; }
    public String cacheName() { return cacheName; }
    public String localIp() { return localIp; }
    public boolean cipherMessage() { return cipherMessage; }
    public String keyStoreFile() { return keyStoreFile; }
    public String keyStoreAlias() { return keyStoreAlias; }
    public String keyStoreType() { return keyStoreType; }

    public Path home() { return KAIHome.groupHome(id); }
    public Path securityHome() { return KAIHome.groupSecurityHome(id); }
    public Path stateHome() { return KAIHome.groupStateHome(id); }
    public Path propertiesFile() { return home().resolve(GROUP_PROPERTIES_FILE); }

    /** Creates only KAI-owned group directories; it does not touch Ignite. */
    public void initialize() throws IOException {
        Files.createDirectories(home());
        Files.createDirectories(securityHome());
        Files.createDirectories(stateHome());
    }

    public void save() throws IOException {
        initialize();
        Properties p = new Properties();
        p.setProperty("kai.group.id", id);
        p.setProperty("ignite.cache", cacheName);
        p.setProperty("ignite.localIp", localIp);
        p.setProperty("security.cipherMessage", Boolean.toString(cipherMessage));
        p.setProperty("security.keystore", keyStoreFile);
        p.setProperty("security.keystoreAlias", keyStoreAlias);
        p.setProperty("security.keystoreType", keyStoreType);
        try (OutputStream out = Files.newOutputStream(propertiesFile())) {
            p.store(out, "KAI group configuration - Apache Ignite version/API unchanged");
        }
    }

    public static KAIGroup load(String groupId) throws IOException {
        Path file = KAIHome.groupHome(groupId).resolve(GROUP_PROPERTIES_FILE);
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(file)) {
            p.load(in);
        }
        String id = valueOrDefault(p.getProperty("kai.group.id"), groupId);
        String cache = valueOrDefault(p.getProperty("ignite.cache"), id);
        return new KAIGroup(
                id,
                cache,
                p.getProperty("ignite.localIp", ""),
                Boolean.parseBoolean(p.getProperty("security.cipherMessage", "false")),
                p.getProperty("security.keystore", ""),
                p.getProperty("security.keystoreAlias", cache),
                p.getProperty("security.keystoreType", DEFAULT_KEYSTORE_TYPE));
    }

    /**
     * Maps the legacy MC3D KAI properties to a formal group without changing
     * the property names consumed by TimerService/GridPublish/GridSubscribe.
     */
    public static KAIGroup fromLegacyProperties(Properties legacy) {
        Objects.requireNonNull(legacy, "legacy");
        String cache = valueOrDefault(legacy.getProperty("cache"), "KAI_KV");
        // The existing `cache` value remains authoritative so the Ignite contract
        // is unchanged. kai.group.active is a KAI-side marker.
        String groupId = cache;
        String keystore = KAIHome.groupSecurityHome(groupId).resolve(cache + ".pfx").toString();
        return new KAIGroup(
                groupId,
                cache,
                legacy.getProperty("cacheLocalIp", ""),
                Boolean.parseBoolean(legacy.getProperty("cipherMessage", "false")),
                keystore,
                cache,
                DEFAULT_KEYSTORE_TYPE);
    }

    private static String requireText(String value, String label) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(label + " is blank");
        return value.trim();
    }

    private static String valueOrEmpty(String value) {
        return value == null ? "" : value.trim();
    }

    private static String valueOrDefault(String value, String fallback) {
        return value == null || value.isBlank() ? fallback : value.trim();
    }

    @Override
    public String toString() {
        return "KAIGroup{id='" + id + "', cache='" + cacheName + "', cipher=" + cipherMessage + "}";
    }
}
