package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/**
 * Filesystem identity of one integration task owned by the active KAI instance.
 *
 * <p>The task directory moves between {@code inbox}, {@code running},
 * {@code completed} and {@code failed}; its {@code task.properties}, preserved
 * input and produced output move with it.</p>
 */
public final class KAITask {
    public static final String TASK_PROPERTIES_FILE = "task.properties";
    public static final String INPUT_DIR = "input";
    public static final String OUTPUT_DIR = "output";
    public static final String LOGS_DIR = "logs";
    public static final String ASSETS_DIR = "assets";
    public static final String TASK_HTML_FILE = "task.html";

    static final String P_ID = "kai.task.id";
    static final String P_INSTANCE = "kai.instance.id";
    static final String P_GROUP = "kai.group.id";
    static final String P_STATE = "kai.task.state";
    static final String P_TYPE = "kai.task.type";
    static final String P_SOURCE_NAME = "kai.task.source.name";
    static final String P_SOURCE_PATH = "kai.task.source.path";
    static final String P_CREATED_AT = "kai.task.createdAt";
    static final String P_UPDATED_AT = "kai.task.updatedAt";
    static final String P_GRID_UUID = "kai.task.grid.uuid";
    static final String P_MODEL = "kai.task.model";
    static final String P_RESULT_FILE = "kai.task.result.file";
    static final String P_ERROR = "kai.task.error";
    static final String P_FORMAT = "kai.task.format";
    static final String P_HTML_FILE = "kai.task.html.file";
    static final String P_SOURCE_FORMAT = "kai.task.source.format";
    static final String P_NORMALIZATION = "kai.task.normalization";
    static final String P_HTML_VALIDATED = "kai.task.html.validated";
    static final String P_HTML_ASSET_COUNT = "kai.task.html.assetCount";
    static final String P_RERUN_OF = "kai.task.rerun.of";

    private Path home;
    private final Properties properties;

    KAITask(Path home, Properties properties) {
        this.home = home.toAbsolutePath().normalize();
        this.properties = properties;
    }

    public String id() { return properties.getProperty(P_ID, ""); }
    public String instanceId() { return properties.getProperty(P_INSTANCE, ""); }
    public String groupId() { return properties.getProperty(P_GROUP, ""); }
    public KAITaskState state() { return KAITaskState.valueOf(properties.getProperty(P_STATE, KAITaskState.INBOX.name())); }
    public String type() { return properties.getProperty(P_TYPE, ""); }
    public String sourceName() { return properties.getProperty(P_SOURCE_NAME, ""); }
    public String sourcePath() { return properties.getProperty(P_SOURCE_PATH, ""); }
    public String gridUuid() { return properties.getProperty(P_GRID_UUID, ""); }
    public String model() { return properties.getProperty(P_MODEL, ""); }
    public String resultFile() { return properties.getProperty(P_RESULT_FILE, ""); }
    public String error() { return properties.getProperty(P_ERROR, ""); }
    public String format() { return properties.getProperty(P_FORMAT, ""); }
    public String htmlFile() { return properties.getProperty(P_HTML_FILE, ""); }
    public String sourceFormat() { return properties.getProperty(P_SOURCE_FORMAT, ""); }
    public String normalization() { return properties.getProperty(P_NORMALIZATION, ""); }
    public boolean htmlValidated() { return Boolean.parseBoolean(properties.getProperty(P_HTML_VALIDATED, "false")); }
    public String rerunOfTaskId() { return properties.getProperty(P_RERUN_OF, ""); }
    public int htmlAssetCount() {
        try { return Integer.parseInt(properties.getProperty(P_HTML_ASSET_COUNT, "0")); }
        catch (NumberFormatException ignored) { return 0; }
    }
    public long createdAt() { return parseLong(properties.getProperty(P_CREATED_AT)); }
    public long updatedAt() { return parseLong(properties.getProperty(P_UPDATED_AT)); }

    public Path home() { return home; }
    public Path propertiesFile() { return home.resolve(TASK_PROPERTIES_FILE); }
    public Path inputHome() { return home.resolve(INPUT_DIR); }
    public Path outputHome() { return home.resolve(OUTPUT_DIR); }
    public Path logsHome() { return home.resolve(LOGS_DIR); }
    public Path assetsHome() { return home.resolve(ASSETS_DIR); }
    public Path taskHtmlFile() { return home.resolve(TASK_HTML_FILE); }

    void initializeDirectories() throws IOException {
        Files.createDirectories(home);
        Files.createDirectories(inputHome());
        Files.createDirectories(outputHome());
        Files.createDirectories(logsHome());
        Files.createDirectories(assetsHome());
    }

    void relocate(Path newHome, KAITaskState newState) throws IOException {
        this.home = newHome.toAbsolutePath().normalize();
        properties.setProperty(P_STATE, newState.name());
        touch();
        save();
    }

    void setGridUuid(String uuid) {
        setOrRemove(P_GRID_UUID, uuid);
        touch();
    }

    void setModel(String model) {
        setOrRemove(P_MODEL, model);
        touch();
    }

    void setResultFile(String fileName) {
        setOrRemove(P_RESULT_FILE, fileName);
        touch();
    }

    void setError(String error) {
        setOrRemove(P_ERROR, error);
        touch();
    }

    void clearError() {
        properties.remove(P_ERROR);
        touch();
    }

    void setCanonicalHtml(String sourceFormat, String normalization) {
        properties.setProperty(P_FORMAT, "text/html");
        properties.setProperty(P_HTML_FILE, TASK_HTML_FILE);
        setOrRemove(P_SOURCE_FORMAT, sourceFormat);
        setOrRemove(P_NORMALIZATION, normalization);
        properties.setProperty(P_HTML_VALIDATED, "false");
        properties.remove(P_HTML_ASSET_COUNT);
        touch();
    }

    void setRerunOfTaskId(String taskId) {
        setOrRemove(P_RERUN_OF, taskId);
        touch();
    }

    void setHtmlValidation(int assetCount) {
        properties.setProperty(P_HTML_VALIDATED, "true");
        properties.setProperty(P_HTML_ASSET_COUNT, Integer.toString(Math.max(0, assetCount)));
        touch();
    }

    void save() throws IOException {
        initializeDirectories();
        try (OutputStream out = Files.newOutputStream(propertiesFile())) {
            properties.store(out, "KAI integration task");
        }
    }

    public static KAITask load(Path taskHome) throws IOException {
        Path normalized = taskHome.toAbsolutePath().normalize();
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(normalized.resolve(TASK_PROPERTIES_FILE))) {
            p.load(in);
        }
        return new KAITask(normalized, p);
    }

    static KAITask create(Path taskHome, String id, String groupId, String type, Path source) throws IOException {
        long now = System.currentTimeMillis();
        Properties p = new Properties();
        p.setProperty(P_ID, id);
        p.setProperty(P_INSTANCE, KAIHome.getInstanceId());
        p.setProperty(P_GROUP, groupId == null ? "" : groupId);
        p.setProperty(P_STATE, KAITaskState.INBOX.name());
        p.setProperty(P_TYPE, type == null ? "" : type);
        if (source != null) {
            Path absolute = source.toAbsolutePath().normalize();
            Path fileName = absolute.getFileName();
            p.setProperty(P_SOURCE_NAME, fileName == null ? "" : fileName.toString());
            p.setProperty(P_SOURCE_PATH, absolute.toString());
        }
        p.setProperty(P_CREATED_AT, Long.toString(now));
        p.setProperty(P_UPDATED_AT, Long.toString(now));
        KAITask task = new KAITask(taskHome, p);
        task.save();
        return task;
    }

    private void touch() {
        properties.setProperty(P_UPDATED_AT, Long.toString(System.currentTimeMillis()));
    }

    private void setOrRemove(String key, String value) {
        if (value == null || value.isBlank()) properties.remove(key);
        else properties.setProperty(key, value);
    }

    private static long parseLong(String value) {
        try { return Long.parseLong(value == null ? "0" : value); }
        catch (NumberFormatException ignored) { return 0L; }
    }

    @Override
    public String toString() {
        return "KAITask{id='" + id() + "', state=" + state() + ", group='" + groupId() + "', gridUuid='" + gridUuid() + "'}";
    }
}
