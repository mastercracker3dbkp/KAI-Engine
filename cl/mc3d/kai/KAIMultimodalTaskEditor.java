package cl.mc3d.kai;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.UUID;

/**
 * Transactional editor/validator for canonical multimodal task HTML.
 *
 * <p>Edits are never written directly over {@code task.html}. The candidate is
 * first materialized under the task root, parsed with the same passive HTML
 * security contract used by filesystem integrations, and only then atomically
 * replaces the canonical document. An invalid edit leaves the original task
 * untouched.</p>
 */
public final class KAIMultimodalTaskEditor {
    private KAIMultimodalTaskEditor() { }

    public static String readHtml(KAITask task) throws IOException {
        requireEditable(task);
        return Files.readString(task.taskHtmlFile(), StandardCharsets.UTF_8);
    }

    /** Validate an edit without modifying task.html. */
    public static KAIHtmlTaskDocument validate(KAITask task, String html) throws IOException {
        requireEditable(task);
        Path candidate = candidateFile(task);
        try {
            Files.writeString(candidate, html == null ? "" : html, StandardCharsets.UTF_8);
            return KAIHtmlTaskParser.parse(task.home(), candidate);
        } finally {
            Files.deleteIfExists(candidate);
        }
    }

    /** Validate and transactionally replace canonical task.html. */
    public static KAIHtmlTaskDocument apply(KAITask task, String html) throws IOException {
        requireEditable(task);
        Path candidate = candidateFile(task);
        Path canonical = task.taskHtmlFile();
        try {
            Files.writeString(candidate, html == null ? "" : html, StandardCharsets.UTF_8);
            KAIHtmlTaskDocument validated = KAIHtmlTaskParser.parse(task.home(), candidate);
            try {
                Files.move(candidate, canonical,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(candidate, canonical, StandardCopyOption.REPLACE_EXISTING);
            }
            task.setCanonicalHtml("text/html; charset=UTF-8", KAITaskHtml.MODE_HTML_EDITED);
            task.setHtmlValidation(validated.assets().size());
            task.save();
            // Reparse canonical path so callers receive the durable document.
            return KAIHtmlTaskParser.parse(task);
        } finally {
            Files.deleteIfExists(candidate);
        }
    }

    private static void requireEditable(KAITask task) throws IOException {
        if (task == null) throw new IllegalArgumentException("task is null");
        if (!Files.isDirectory(task.home())) throw new IOException("KAI task home does not exist: " + task.home());
        if (!Files.isRegularFile(task.taskHtmlFile())) throw new IOException("KAI task has no canonical task.html: " + task.taskHtmlFile());
        if (task.state() != KAITaskState.INBOX) {
            throw new IOException("Only INBOX test tasks can be edited; current state=" + task.state());
        }
    }

    private static Path candidateFile(KAITask task) {
        return task.home().resolve(".task-edit-" + UUID.randomUUID().toString().substring(0, 8) + ".html");
    }
}
