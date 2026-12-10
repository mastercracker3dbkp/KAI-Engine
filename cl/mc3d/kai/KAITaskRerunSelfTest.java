package cl.mc3d.kai;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Certifies immutable terminal-task re-execution through a fresh KAITask. */
public final class KAITaskRerunSelfTest {
    private KAITaskRerunSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-task-rerun-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "rerun-selftest-01");
            KAIHome.initialize();

            Path image = tmp.resolve("reference.png");
            Files.write(image, new byte[] { (byte)0x89, 'P', 'N', 'G', 13, 10, 26, 10 });
            KAITask original = KAIMultimodalTaskBuilder.createTask(
                    "Re-run this multimodal task.", List.of(image), "RERUN_GROUP");
            Files.createDirectories(original.outputHome());
            Path response = original.outputHome().resolve("response.html");
            Files.writeString(response, "<!doctype html><html><body>ORIGINAL RESULT</body></html>", StandardCharsets.UTF_8);
            KAITaskManager.markCompletedHtml(original, response);

            Path originalHome = original.home();
            String originalId = original.id();
            KAITask rerun = KAITaskManager.createRerun(original);

            require(original.state() == KAITaskState.COMPLETED, "original state changed");
            require(original.home().equals(originalHome), "original home changed");
            require(Files.isRegularFile(original.outputHome().resolve("response.html")), "original response lost");
            require(rerun.state() == KAITaskState.INBOX, "rerun not INBOX");
            require(!rerun.id().equals(originalId), "rerun reused original id");
            require(originalId.equals(rerun.rerunOfTaskId()), "rerun lineage missing");
            require(Files.isRegularFile(rerun.taskHtmlFile()), "rerun task.html missing");
            require(Files.isRegularFile(rerun.assetsHome().resolve("reference.png")), "rerun asset missing");
            require(!Files.exists(rerun.home().resolve("plan.json")), "rerun inherited plan");
            require(!Files.exists(rerun.home().resolve("execution.json")), "rerun inherited execution");
            require(!Files.exists(rerun.outputHome().resolve("response.html")), "rerun inherited response");

            System.out.println("[KAI-TASK-RERUN-SELFTEST] PASS version=" + KAIVersion.VERSION);
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
