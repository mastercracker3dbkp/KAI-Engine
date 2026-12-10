package cl.mc3d.kai;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Headless certification for transactional multimodal task preview/edit. */
public final class KAIMultimodalTaskEditorSelfTest {
    private KAIMultimodalTaskEditorSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path temp = Files.createTempDirectory("kai-task-editor-selftest-");
        try {
            System.setProperty("kai.home", temp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "editor-test");
            KAIHome.initialize();

            Path inputs = temp.resolve("inputs");
            Files.createDirectories(inputs);
            Path image = Files.write(inputs.resolve("person.png"), new byte[] {1,2,3,4});
            Path audio = Files.write(inputs.resolve("speech.wav"), new byte[] {5,6,7,8});
            KAITask task = KAIMultimodalTaskBuilder.createTask(
                    "Original problem", List.of(image, audio), "test-group");

            String original = KAIMultimodalTaskEditor.readHtml(task);
            String edited = original.replace("Original problem", "Edited &amp; validated problem");
            KAIHtmlTaskDocument preview = KAIMultimodalTaskEditor.validate(task, edited);
            if (preview.assets().size() != 2) throw new AssertionError("preview asset count mismatch");
            KAIHtmlTaskDocument applied = KAIMultimodalTaskEditor.apply(task, edited);
            if (!Files.readString(task.taskHtmlFile(), StandardCharsets.UTF_8).contains("Edited &amp; validated problem")) {
                throw new AssertionError("edited HTML not applied");
            }
            if (!KAITaskHtml.MODE_HTML_EDITED.equals(task.normalization())) throw new AssertionError("normalization not updated");
            if (applied.assets().size() != 2 || task.htmlAssetCount() != 2) throw new AssertionError("applied asset count mismatch");

            String stable = Files.readString(task.taskHtmlFile(), StandardCharsets.UTF_8);
            assertRejectedAndUnchanged(task, stable, stable.replace("</main>", "<script>alert(1)</script></main>"), "script");
            assertRejectedAndUnchanged(task, stable, stable.replace("assets/person.png", "https://example.com/person.png"), "external URL");
            assertRejectedAndUnchanged(task, stable, stable.replace("assets/person.png", "assets/missing.png"), "missing asset");

            System.out.println("[KAI-MULTIMODAL-TASK-EDITOR-SELFTEST] PASS assets=" + applied.assets().size());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void assertRejectedAndUnchanged(KAITask task, String before, String candidate, String label) throws Exception {
        boolean rejected = false;
        try { KAIMultimodalTaskEditor.apply(task, candidate); }
        catch (Exception expected) { rejected = true; }
        if (!rejected) throw new AssertionError(label + " edit should have been rejected");
        String after = Files.readString(task.taskHtmlFile(), StandardCharsets.UTF_8);
        if (!before.equals(after)) throw new AssertionError(label + " rejection changed canonical HTML");
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
