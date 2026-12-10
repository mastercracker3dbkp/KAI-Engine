package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

/** Filesystem lifecycle contract test for per-instance KAI integration tasks. */
public final class KAITaskSelfTest {
    private KAITaskSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-task-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "task-selftest-01");
            KAIHome.initialize();

            Path integration = tmp.resolve("question.txt");
            Files.writeString(integration, "hello KAI");

            KAITask task = KAITaskManager.createFromInput(integration, "CLIENT_A");
            require(task.state() == KAITaskState.INBOX, "initial INBOX state");
            require(Files.isRegularFile(task.propertiesFile()), "task.properties");
            require(Files.isRegularFile(task.inputHome().resolve("question.txt")), "preserved input");
            require(Files.isRegularFile(task.taskHtmlFile()), "canonical task.html");
            require("text/html".equals(task.format()), "canonical task format");
            require(KAITaskHtml.MODE_TEXT_TO_HTML.equals(task.normalization()), "TXT to HTML mode");
            String canonicalHtml = Files.readString(task.taskHtmlFile());
            require(canonicalHtml.contains("hello KAI"), "text copied into HTML");
            require("CLIENT_A".equals(task.groupId()), "group ownership");
            require("task-selftest-01".equals(task.instanceId()), "instance ownership");

            String uuid = "grid-selftest-(question.txt)";
            task = KAITaskManager.markRunning(task, uuid, "model.gguf");
            require(task.state() == KAITaskState.RUNNING, "RUNNING transition");
            require(Files.isDirectory(KAIHome.taskHome(KAITaskState.RUNNING, task.id())), "running directory");

            Optional<KAITask> completed = KAITaskManager.completeByGridUuid(uuid, "answer");
            require(completed.isPresent(), "lookup by grid uuid");
            task = completed.get();
            require(task.state() == KAITaskState.COMPLETED, "COMPLETED transition");
            require("answer".equals(Files.readString(task.outputHome().resolve("response.txt"))), "response output");

            Path secondInput = tmp.resolve("broken.txt");
            Files.writeString(secondInput, "broken");
            KAITask failed = KAITaskManager.createFromInput(secondInput, "CLIENT_A");
            failed = KAITaskManager.markFailed(failed, "synthetic failure");
            require(failed.state() == KAITaskState.FAILED, "FAILED transition");
            require(Files.readString(failed.outputHome().resolve("error.txt")).contains("synthetic"), "failure output");

            require(KAITaskManager.list(KAITaskState.COMPLETED).size() == 1, "completed list");
            require(KAITaskManager.list(KAITaskState.FAILED).size() == 1, "failed list");
            System.out.println("[KAI-TASK-SELFTEST] PASS home=" + KAIHome.getTasksHome());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean ok, String what) {
        if (!ok) throw new AssertionError("KAITaskSelfTest failed: " + what);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
