package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Properties;

/**
 * Resolves the filesystem layout for one KAI instance.
 *
 * <p>The global KAI home defaults to {@code ~/.kai}. Runtime state belongs to
 * a concrete instance under {@code ~/.kai/instances/<instance-id>/}. Shared,
 * read-mostly resources may live under {@code ~/.kai/shared/}.</p>
 *
 * <p>Resolution order for the instance id is:</p>
 * <ol>
 *   <li>system property {@code kai.instance.id}</li>
 *   <li>environment variable {@code KAI_INSTANCE_ID}</li>
 *   <li>{@code default.instance} in {@code ~/.kai/registry.properties}</li>
 *   <li>{@code default}</li>
 * </ol>
 */
public final class KAIHome {
    public static final String DEFAULT_INSTANCE_ID = "default";
    public static final String REGISTRY_FILE = "registry.properties";
    public static final String INSTANCE_PROPERTIES_FILE = "instance.properties";

    private KAIHome() {
    }

    public static Path getBaseHome() {
        String configured = firstNonBlank(System.getProperty("kai.home"), System.getenv("KAI_HOME"));
        if (configured != null) return Path.of(configured).toAbsolutePath().normalize();
        return Path.of(System.getProperty("user.home", "."), ".kai").toAbsolutePath().normalize();
    }

    public static Path getInstancesHome() { return getBaseHome().resolve("instances"); }
    public static Path getSharedHome() { return getBaseHome().resolve("shared"); }
    public static Path getRegistryFile() { return getBaseHome().resolve(REGISTRY_FILE); }

    public static String getInstanceId() {
        String configured = firstNonBlank(System.getProperty("kai.instance.id"), System.getenv("KAI_INSTANCE_ID"));
        if (configured != null) return safeSegment(configured, "instance id");

        Path registry = getRegistryFile();
        if (Files.isRegularFile(registry)) {
            Properties p = new Properties();
            try (InputStream in = Files.newInputStream(registry)) {
                p.load(in);
                String fromRegistry = firstNonBlank(p.getProperty("default.instance"));
                if (fromRegistry != null) return safeSegment(fromRegistry, "default.instance");
            } catch (IOException ignored) {
                // A damaged registry must not prevent KAI from starting with the default instance.
            }
        }
        return DEFAULT_INSTANCE_ID;
    }

    public static Path getInstanceHome() { return getInstancesHome().resolve(getInstanceId()); }
    public static Path getConfigHome() { return getInstanceHome().resolve("config"); }
    public static Path getGroupsHome() { return getInstanceHome().resolve("groups"); }
    public static Path getTasksHome() { return getInstanceHome().resolve("tasks"); }
    public static Path getTasksInboxHome() { return getTasksHome().resolve("inbox"); }
    public static Path getTasksRunningHome() { return getTasksHome().resolve("running"); }
    public static Path getTasksCompletedHome() { return getTasksHome().resolve("completed"); }
    public static Path getTasksFailedHome() { return getTasksHome().resolve("failed"); }
    public static Path getTasksStateHome(KAITaskState state) {
        if (state == null) throw new IllegalArgumentException("task state is null");
        return getTasksHome().resolve(state.folderName());
    }
    public static Path taskHome(KAITaskState state, String taskId) {
        return getTasksStateHome(state).resolve(safeSegment(taskId, "task id"));
    }
    public static Path getModelsHome() { return getInstanceHome().resolve("models"); }
    public static Path getRagHome() { return getInstanceHome().resolve("rag"); }
    public static Path getCagHome() { return getInstanceHome().resolve("cag"); }
    public static Path getIndexesHome() { return getInstanceHome().resolve("indexes"); }
    public static Path getCacheHome() { return getInstanceHome().resolve("cache"); }
    public static Path getLogsHome() { return getInstanceHome().resolve("logs"); }
    public static Path getMetricsHome() { return getInstanceHome().resolve("metrics"); }
    public static Path getTempHome() { return getInstanceHome().resolve("temp"); }
    public static Path getStateHome() { return getInstanceHome().resolve("state"); }
    public static Path getSecurityHome() { return getInstanceHome().resolve("security"); }
    public static Path getRecordingsHome() { return getInstanceHome().resolve("recordings"); }

    public static Path getSharedModelsHome() { return getSharedHome().resolve("models"); }
    public static Path getSharedDictionariesHome() { return getSharedHome().resolve("dictionaries"); }
    public static Path getSharedVoicesHome() { return getSharedHome().resolve("voices"); }
    public static Path getSharedResourcesHome() { return getSharedHome().resolve("resources"); }

    public static Path configFile(String name) { return getConfigHome().resolve(safeSegment(name, "config filename")); }
    public static Path groupHome(String groupId) { return getGroupsHome().resolve(safeSegment(groupId, "group id")); }
    public static Path groupSecurityHome(String groupId) { return groupHome(groupId).resolve("security"); }
    public static Path groupStateHome(String groupId) { return groupHome(groupId).resolve("state"); }

    /**
     * Creates the standard directory tree and performs non-destructive migration
     * of small legacy configuration files. Models are intentionally not moved.
     */
    public static synchronized void initialize() {
        try {
            for (Path dir : standardDirectories()) Files.createDirectories(dir);
            ensureRegistry();
            ensureInstanceProperties();
            migrateLegacyConfiguration(KAIConfiguration.RUNTIME_CONFIG_FILE);
            migrateLegacyConfiguration(KAIConfiguration.INTEGRATION_CONFIG_FILE);
            KAIGroupManager.synchronizeInstanceConfiguration();
        } catch (IOException e) {
            throw new IllegalStateException("Cannot initialize KAI home for instance '"
                    + getInstanceId() + "' at " + getInstanceHome(), e);
        }
    }

    public static Map<String, Path> describe() {
        Map<String, Path> out = new LinkedHashMap<>();
        out.put("base", getBaseHome());
        out.put("instances", getInstancesHome());
        out.put("shared", getSharedHome());
        out.put("instance", getInstanceHome());
        out.put("config", getConfigHome());
        out.put("groups", getGroupsHome());
        out.put("tasks", getTasksHome());
        out.put("models", getModelsHome());
        out.put("cache", getCacheHome());
        out.put("logs", getLogsHome());
        out.put("state", getStateHome());
        return out;
    }

    private static Path[] standardDirectories() {
        return new Path[] {
                getBaseHome(), getInstancesHome(), getSharedHome(),
                getSharedModelsHome(), getSharedDictionariesHome(), getSharedVoicesHome(), getSharedResourcesHome(),
                getInstanceHome(), getConfigHome(), getGroupsHome(), getTasksHome(),
                getTasksInboxHome(), getTasksRunningHome(), getTasksCompletedHome(), getTasksFailedHome(),
                getModelsHome(), getRagHome(), getCagHome(), getIndexesHome(), getCacheHome(),
                getLogsHome(), getMetricsHome(), getTempHome(), getStateHome(), getSecurityHome(), getRecordingsHome()
        };
    }

    private static void ensureRegistry() throws IOException {
        Path registry = getRegistryFile();
        Properties p = new Properties();
        if (Files.isRegularFile(registry)) {
            try (InputStream in = Files.newInputStream(registry)) { p.load(in); }
        }
        if (p.getProperty("default.instance") == null || p.getProperty("default.instance").isBlank()) {
            p.setProperty("default.instance", getInstanceId());
            try (OutputStream out = Files.newOutputStream(registry)) {
                p.store(out, "KAI instance registry");
            }
        }
    }

    private static void ensureInstanceProperties() throws IOException {
        Path file = getConfigHome().resolve(INSTANCE_PROPERTIES_FILE);
        if (Files.exists(file)) return;
        Properties p = new Properties();
        p.setProperty("kai.instance.id", getInstanceId());
        p.setProperty("kai.instance.home", getInstanceHome().toString());
        try (OutputStream out = Files.newOutputStream(file)) {
            p.store(out, "KAI instance identity");
        }
    }

    private static void migrateLegacyConfiguration(String fileName) throws IOException {
        Path current = configFile(fileName);
        if (Files.exists(current)) return;

        Path[] legacyCandidates = new Path[] {
                getBaseHome().resolve(fileName),
                Path.of(System.getProperty("user.dir", ".")).toAbsolutePath().normalize().resolve(fileName)
        };
        for (Path legacy : legacyCandidates) {
            if (Files.isRegularFile(legacy) && !legacy.equals(current)) {
                Files.copy(legacy, current, StandardCopyOption.COPY_ATTRIBUTES);
                return;
            }
        }
    }

    private static String firstNonBlank(String... values) {
        if (values == null) return null;
        for (String v : values) if (v != null && !v.isBlank()) return v.trim();
        return null;
    }

    private static String safeSegment(String value, String label) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(label + " is blank");
        String v = value.trim();
        if (v.equals(".") || v.equals("..") || v.indexOf('/') >= 0 || v.indexOf('\\') >= 0) {
            throw new IllegalArgumentException("Invalid " + label + ": " + value);
        }
        String normalized = v.replaceAll("[^A-Za-z0-9._-]", "_");
        if (normalized.isBlank() || normalized.equals(".") || normalized.equals("..")) {
            throw new IllegalArgumentException("Invalid " + label + ": " + value);
        }
        return normalized;
    }
}
