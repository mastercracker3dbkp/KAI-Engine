package cl.mc3d.kai;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** Contract tests for task.html normalization without models, GPU or Ignite. */
public final class KAITaskHtmlSelfTest {
    private KAITaskHtmlSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-task-html-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "html-selftest-01");
            KAIHome.initialize();

            Path txt = tmp.resolve("problem.txt");
            Files.writeString(txt, "Analiza A < B & C > D\nsegunda línea", StandardCharsets.UTF_8);
            KAITask textTask = KAITaskManager.createFromInput(txt, "CLIENT_HTML");
            String html = Files.readString(textTask.taskHtmlFile(), StandardCharsets.UTF_8);
            require(html.contains("A &lt; B &amp; C &gt; D"), "TXT escaping");
            require(html.contains("segunda línea"), "UTF-8 text");
            require(KAITaskHtml.MODE_TEXT_TO_HTML.equals(textTask.normalization()), "TXT normalization metadata");

            Path directRoot = tmp.resolve("direct-html");
            Files.createDirectories(directRoot.resolve("assets"));
            Files.write(directRoot.resolve("assets/a.png"), new byte[] { 1, 2, 3 });
            Path direct = directRoot.resolve("problem.html");
            String nativeHtml = "<!doctype html><html><body><img src=\"assets/a.png\"><p>pregunta</p></body></html>";
            Files.writeString(direct, nativeHtml, StandardCharsets.UTF_8);
            KAITask htmlTask = KAITaskManager.createFromInput(direct, "CLIENT_HTML");
            require(nativeHtml.equals(Files.readString(htmlTask.taskHtmlFile(), StandardCharsets.UTF_8)), "HTML preserved");
            require(KAITaskHtml.MODE_HTML_DIRECT.equals(htmlTask.normalization()), "HTML direct metadata");
            require(htmlTask.htmlValidated(), "HTML validation metadata");
            require(htmlTask.htmlAssetCount() == 1, "HTML imported asset count");

            Path image = tmp.resolve("camera.png");
            Files.write(image, new byte[] { (byte)0x89, 'P', 'N', 'G' });
            KAITask imageTask = KAITaskManager.createFromInput(image, "CLIENT_HTML");
            require(Files.isRegularFile(imageTask.assetsHome().resolve("camera.png")), "standalone asset preserved");
            String imageHtml = Files.readString(imageTask.taskHtmlFile(), StandardCharsets.UTF_8);
            require(imageHtml.contains("<img"), "image wrapper element");
            require(imageHtml.contains("assets/camera.png"), "relative asset URI");
            require(KAITaskHtml.MODE_ASSET_WRAPPER.equals(imageTask.normalization()), "asset wrapper metadata");

            System.out.println("[KAI-TASK-HTML-SELFTEST] PASS home=" + KAIHome.getTasksHome());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void require(boolean ok, String what) {
        if (!ok) throw new AssertionError("KAITaskHtmlSelfTest failed: " + what);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
