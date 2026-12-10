package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Properties;

/**
 * Canonical access point for KAI instance configuration files.
 *
 * <p>This class only owns filesystem configuration. It does not configure,
 * migrate or invoke Apache Ignite. The historical property names and values
 * remain unchanged so existing integration code keeps the same contract.</p>
 */
public final class KAIConfiguration {
    public static final String RUNTIME_CONFIG_FILE = "kai-console.properties";
    public static final String INTEGRATION_CONFIG_FILE = "mc3d-ai.properties";

    private KAIConfiguration() {
    }

    public static Path runtimeFile() {
        return KAIHome.configFile(RUNTIME_CONFIG_FILE);
    }

    public static Path integrationFile() {
        return KAIHome.configFile(INTEGRATION_CONFIG_FILE);
    }

    public static Properties loadRuntime() throws IOException {
        return load(runtimeFile());
    }

    public static Properties loadIntegration() throws IOException {
        return load(integrationFile());
    }

    public static Properties load(Path file) throws IOException {
        Properties p = new Properties();
        if (!Files.isRegularFile(file)) return p;
        try (InputStream in = Files.newInputStream(file)) {
            p.load(in);
        }
        return p;
    }

    public static void storeRuntime(Properties properties, String comment) throws IOException {
        storeAtomic(runtimeFile(), properties, comment);
    }

    public static void storeIntegration(Properties properties, String comment) throws IOException {
        storeAtomic(integrationFile(), properties, comment);
    }

    /**
     * Writes a complete properties snapshot using a sibling temporary file and
     * an atomic move when supported by the filesystem.
     */
    public static void storeAtomic(Path file, Properties properties, String comment) throws IOException {
        if (file == null) throw new IllegalArgumentException("configuration file is null");
        if (properties == null) throw new IllegalArgumentException("properties are null");
        Path parent = file.toAbsolutePath().normalize().getParent();
        if (parent == null) throw new IOException("Configuration has no parent: " + file);
        Files.createDirectories(parent);
        Path tmp = Files.createTempFile(parent, file.getFileName().toString() + ".", ".tmp");
        boolean moved = false;
        try {
            try (OutputStream out = Files.newOutputStream(tmp)) {
                properties.store(out, comment == null ? "KAI configuration" : comment);
            }
            try {
                Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING);
            }
            moved = true;
        } finally {
            if (!moved) Files.deleteIfExists(tmp);
        }
    }
}
