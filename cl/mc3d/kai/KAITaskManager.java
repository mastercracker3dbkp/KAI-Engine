package cl.mc3d.kai;

import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.DirectoryStream;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.UUID;

/**
 * Owns the per-instance filesystem lifecycle of integration tasks.
 *
 * <p>This manager does not configure or invoke Apache Ignite. Grid code may
 * attach the existing grid UUID to a task, while Ignite continues using its
 * current table/API contract.</p>
 */
public final class KAITaskManager {
    private static final DateTimeFormatter ID_TIME = DateTimeFormatter
            .ofPattern("yyyyMMdd-HHmmss-SSS", Locale.ROOT)
            .withZone(ZoneOffset.UTC);

    private KAITaskManager() {
    }

    /**
     * Creates an INBOX task and preserves the integration input inside it.
     * If an open task already references the same source path, it is reused.
     */
    public static synchronized KAITask createFromInput(Path source, String groupId) throws IOException {
        if (source == null || !Files.isRegularFile(source)) {
            throw new IOException("KAI task input is not a regular file: " + source);
        }
        Path absolute = source.toAbsolutePath().normalize();
        Optional<KAITask> existing = findOpenBySourcePath(absolute);
        if (existing.isPresent()) {
            KAITask task = existing.get();
            try {
                if (!KAITaskHtml.isCanonical(task)) KAITaskHtml.normalize(task, absolute);
                else if (!task.htmlValidated()) KAITaskHtml.validateCanonical(task);
                return task;
            } catch (IOException validationFailure) {
                try {
                    markFailed(task, "Canonical HTML normalization/validation failed: " + validationFailure.getMessage());
                } catch (IOException failedTrace) {
                    validationFailure.addSuppressed(failedTrace);
                }
                throw validationFailure;
            }
        }

        String id = newTaskId(absolute.getFileName() == null ? "task" : absolute.getFileName().toString());
        Path home = KAIHome.taskHome(KAITaskState.INBOX, id);
        KAITask task = KAITask.create(home, id, groupId, inferType(absolute), absolute);
        preserveInput(absolute, task.inputHome().resolve(absolute.getFileName().toString()));
        try {
            KAITaskHtml.normalize(task, absolute);
            task.save();
            return task;
        } catch (IOException validationFailure) {
            try {
                markFailed(task, "Canonical HTML normalization/validation failed: " + validationFailure.getMessage());
            } catch (IOException failedTrace) {
                validationFailure.addSuppressed(failedTrace);
            }
            throw validationFailure;
        }
    }

    /**
     * Creates a fresh INBOX task from the canonical HTML of a terminal task.
     * The original task is never reset or modified, preserving its complete audit trail.
     */
    public static synchronized KAITask createRerun(KAITask original) throws IOException {
        if (original == null) throw new IOException("KAI rerun source task is null");
        if (original.state() != KAITaskState.COMPLETED && original.state() != KAITaskState.FAILED) {
            throw new IOException("Only COMPLETED or FAILED KAI tasks can be re-run: " + original.state());
        }
        if (!Files.isRegularFile(original.taskHtmlFile())) {
            throw new IOException("KAI rerun source has no canonical task.html: " + original.taskHtmlFile());
        }
        KAITask rerun = createFromInput(original.taskHtmlFile(), original.groupId());
        rerun.setRerunOfTaskId(original.id());
        rerun.save();
        return rerun;
    }

    public static synchronized KAITask markRunning(KAITask task, String gridUuid, String model) throws IOException {
        if (task == null) return null;
        task.setGridUuid(gridUuid);
        task.setModel(model);
        task.clearError();
        task.save();
        return transition(task, KAITaskState.RUNNING);
    }

    public static synchronized KAITask markCompleted(KAITask task, String response) throws IOException {
        if (task == null) return null;
        Files.createDirectories(task.outputHome());
        Path result = task.outputHome().resolve("response.txt");
        Files.writeString(result, response == null ? "" : response);
        task.setResultFile("output/response.txt");
        task.clearError();
        task.save();
        return transition(task, KAITaskState.COMPLETED);
    }

    /** Marks a task completed using an already generated canonical HTML response. */
    public static synchronized KAITask markCompletedHtml(KAITask task, Path responseHtml) throws IOException {
        if (task == null) return null;
        if (responseHtml == null) throw new IOException("KAI response.html path is null");
        Path root = task.home().toAbsolutePath().normalize();
        Path output = task.outputHome().toAbsolutePath().normalize();
        Path response = responseHtml.toAbsolutePath().normalize();
        if (!response.startsWith(output) || !Files.isRegularFile(response)) {
            throw new IOException("Canonical KAI response must be an existing file under task output/: " + response);
        }
        String relative = root.relativize(response).toString().replace('\\', '/');
        task.setResultFile(relative);
        task.clearError();
        task.save();
        return transition(task, KAITaskState.COMPLETED);
    }

    public static synchronized Optional<KAITask> completeByGridUuid(String gridUuid, String response) throws IOException {
        Optional<KAITask> task = findByGridUuid(gridUuid, KAITaskState.RUNNING, KAITaskState.INBOX);
        if (task.isEmpty()) return Optional.empty();
        return Optional.of(markCompleted(task.get(), response));
    }

    public static synchronized KAITask markFailed(KAITask task, String error) throws IOException {
        if (task == null) return null;
        // A completed/failed task cannot be moved again during exception unwinding.
        if (task.state() == KAITaskState.FAILED || task.state() == KAITaskState.COMPLETED)
            return task;
        String detail = error == null ? "Unspecified task failure" : error;
        task.setError(detail);
        Files.createDirectories(task.outputHome());
        Files.writeString(task.outputHome().resolve("error.txt"), detail);
        task.save();
        return transition(task, KAITaskState.FAILED);
    }

    public static List<KAITask> list(KAITaskState state) {
        List<KAITask> tasks = new ArrayList<>();
        Path root = KAIHome.getTasksStateHome(state);
        if (!Files.isDirectory(root)) return tasks;
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(root)) {
            for (Path child : stream) {
                if (!Files.isDirectory(child) || !Files.isRegularFile(child.resolve(KAITask.TASK_PROPERTIES_FILE))) continue;
                try { tasks.add(KAITask.load(child)); }
                catch (IOException ignored) { /* one damaged task must not hide healthy tasks */ }
            }
        } catch (IOException e) {
            throw new IllegalStateException("Cannot list KAI tasks in " + root, e);
        }
        tasks.sort(Comparator.comparingLong(KAITask::createdAt));
        return tasks;
    }

    public static Optional<KAITask> findByGridUuid(String gridUuid, KAITaskState... states) {
        if (gridUuid == null || gridUuid.isBlank()) return Optional.empty();
        KAITaskState[] searchStates = states == null || states.length == 0
                ? KAITaskState.values() : states;
        for (KAITaskState state : searchStates) {
            for (KAITask task : list(state)) {
                if (gridUuid.equals(task.gridUuid())) return Optional.of(task);
            }
        }
        return Optional.empty();
    }

    private static Optional<KAITask> findOpenBySourcePath(Path source) {
        String target = source.toAbsolutePath().normalize().toString();
        for (KAITaskState state : new KAITaskState[] { KAITaskState.INBOX, KAITaskState.RUNNING }) {
            for (KAITask task : list(state)) {
                if (target.equals(task.sourcePath())) return Optional.of(task);
            }
        }
        return Optional.empty();
    }

    private static KAITask transition(KAITask task, KAITaskState targetState) throws IOException {
        if (task.state() == targetState) {
            task.save();
            return task;
        }
        Path target = KAIHome.taskHome(targetState, task.id());
        Files.createDirectories(target.getParent());
        if (Files.exists(target)) {
            throw new FileAlreadyExistsException("Task state target already exists: " + target);
        }
        // Windows can temporarily deny a directory rename while native video
        // readers, antivirus or an external process still hold a handle. A
        // bounded retry is safe here (filesystem transition only). Never
        // copy/delete a possibly open task tree or change in-memory state if
        // the move did not succeed. The saved error remains in the source task.
        moveTaskDirectory(task.home(), target);
        task.relocate(target, targetState);
        return task;
    }

    static void moveTaskDirectory(Path source, Path target) throws IOException {
        IOException original = null;
        for (int attempt = 0; attempt < 3; attempt++) {
            try {
                try {
                    Files.move(source, target, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException unsupported) {
                    Files.move(source, target);
                }
                return;
            } catch (AccessDeniedException locked) {
                if (original == null) original = locked;
                else original.addSuppressed(locked);
                // Another process may have moved or modified the task; do
                // not mask that conflict or attempt any destructive recovery.
                if (attempt == 2 || !Files.isDirectory(source) || Files.exists(target))
                    throw original;
                try {
                    Thread.sleep(75L << attempt);
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    IOException abort = new IOException("KAI_TASK_TRANSITION_INTERRUPTED " + source, interrupted);
                    abort.addSuppressed(original);
                    throw abort;
                }
            }
        }
    }

    private static void preserveInput(Path source, Path destination) throws IOException {
        Files.createDirectories(destination.getParent());
        try {
            Files.createLink(destination, source);
        } catch (UnsupportedOperationException | IOException e) {
            Files.copy(source, destination, StandardCopyOption.COPY_ATTRIBUTES);
        }
    }

    private static String inferType(Path source) {
        String name = source.getFileName() == null ? "" : source.getFileName().toString();
        int dot = name.lastIndexOf('.');
        String ext = dot >= 0 && dot + 1 < name.length() ? name.substring(dot + 1).toLowerCase(Locale.ROOT) : "file";
        return ext.isBlank() ? "file" : ext;
    }

    private static String newTaskId(String sourceName) {
        String base = sourceName == null ? "task" : sourceName;
        int dot = base.lastIndexOf('.');
        if (dot > 0) base = base.substring(0, dot);
        base = base.replaceAll("[^A-Za-z0-9._-]", "_");
        if (base.isBlank()) base = "task";
        if (base.length() > 48) base = base.substring(0, 48);
        String suffix = UUID.randomUUID().toString().substring(0, 8);
        return ID_TIME.format(Instant.now()) + "-" + base + "-" + suffix;
    }
}
