package cl.mc3d.kai;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Headless certification for the console multimodal task builder. */
public final class KAIMultimodalTaskBuilderSelfTest {
    private KAIMultimodalTaskBuilderSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path temp = Files.createTempDirectory("kai-task-builder-selftest-");
        try {
            System.setProperty("kai.home", temp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "builder-test");
            KAIHome.initialize();

            Path inputs = temp.resolve("inputs");
            Files.createDirectories(inputs);
            Path image = Files.write(inputs.resolve("person.png"), new byte[] {1,2,3,4});
            Path audio = Files.write(inputs.resolve("speech.wav"), new byte[] {5,6,7,8});
            Path video = Files.write(inputs.resolve("camera.mp4"), new byte[] {9,10,11,12});
            Path document = Files.writeString(inputs.resolve("notes.pdf"), "fake-pdf", StandardCharsets.UTF_8);

            KAITask task = KAIMultimodalTaskBuilder.createTask(
                    "Find <person> & explain what happened.",
                    List.of(image, audio, video, document),
                    "test-group");

            if (task == null) throw new AssertionError("task not created");
            if (!Files.isRegularFile(task.taskHtmlFile())) throw new AssertionError("task.html missing");
            String html = Files.readString(task.taskHtmlFile(), StandardCharsets.UTF_8);
            if (!html.contains("Find &lt;person&gt; &amp; explain")) throw new AssertionError("problem text not escaped");
            if (!html.contains("<img") || !html.contains("<audio") || !html.contains("<video") || !html.contains("<a")) {
                throw new AssertionError("multimodal HTML elements missing: " + html);
            }
            KAIHtmlTaskDocument parsed = KAIHtmlTaskParser.parse(task);
            if (parsed.assets().size() != 4) throw new AssertionError("expected 4 assets, got " + parsed.assets().size());
            if (!task.htmlValidated()) throw new AssertionError("generated task was not HTML-validated");
            if (!"test-group".equals(task.groupId())) throw new AssertionError("group mismatch: " + task.groupId());

            System.out.println("[KAI-MULTIMODAL-TASK-BUILDER-SELFTEST] PASS assets=" + parsed.assets().size());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
