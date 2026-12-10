package cl.mc3d.kai;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** Security and local-asset contract tests for canonical task HTML. */
public final class KAIHtmlTaskParserSelfTest {
    private KAIHtmlTaskParserSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        Path tmp = Files.createTempDirectory("kai-html-parser-selftest-");
        try {
            System.setProperty("kai.home", tmp.resolve(".kai").toString());
            System.setProperty("kai.instance.id", "html-parser-selftest-01");
            KAIHome.initialize();

            Path safeRoot = tmp.resolve("safe");
            Path assets = safeRoot.resolve("assets");
            Files.createDirectories(assets);
            Files.write(assets.resolve("person.jpg"), new byte[] {1,2,3});
            Files.write(assets.resolve("speech.wav"), new byte[] {4,5,6});
            Files.write(assets.resolve("camera.mp4"), new byte[] {7,8,9});
            Files.writeString(assets.resolve("notes.pdf"), "fake-pdf", StandardCharsets.UTF_8);
            Path safeHtml = safeRoot.resolve("problem.html");
            Files.writeString(safeHtml, """
                    <!doctype html><html><body>
                    <main data-kai-role="problem">
                    <p>Identifica a la persona y resume lo que dice.</p>
                    <img src="assets/person.jpg" alt="persona">
                    <audio controls src="assets/speech.wav"></audio>
                    <video controls src="assets/camera.mp4"></video>
                    <a href="assets/notes.pdf">antecedente</a>
                    </main></body></html>
                    """, StandardCharsets.UTF_8);

            KAITask task = KAITaskManager.createFromInput(safeHtml, "CLIENT_HTML");
            require(task.htmlValidated(), "validated metadata");
            require(task.htmlAssetCount() == 4, "asset count metadata");
            require(Files.isRegularFile(task.assetsHome().resolve("person.jpg")), "image imported");
            require(Files.isRegularFile(task.assetsHome().resolve("speech.wav")), "audio imported");
            require(Files.isRegularFile(task.assetsHome().resolve("camera.mp4")), "video imported");
            require(Files.isRegularFile(task.assetsHome().resolve("notes.pdf")), "document imported");

            KAIHtmlTaskDocument document = KAIHtmlTaskParser.parse(task);
            require(document.assets().size() == 4, "parsed assets");
            require(document.imageCount() == 1, "image count");
            require(document.audioCount() == 1, "audio count");
            require(document.videoCount() == 1, "video count");
            require(document.documentCount() == 1, "document count");
            require(document.text().contains("Identifica a la persona"), "text extracted");

            assertRejected(tmp.resolve("external.html"),
                    "<html><body><img src=\"https://example.com/a.png\"></body></html>", "external URL");
            assertRejected(tmp.resolve("data.html"),
                    "<html><body><img src=\"data:image/png;base64,AAAA\"></body></html>", "data URL");
            assertRejected(tmp.resolve("traversal.html"),
                    "<html><body><img src=\"assets/../secret.png\"></body></html>", "path traversal");
            assertRejected(tmp.resolve("script.html"),
                    "<html><body><script>alert(1)</script><p>x</p></body></html>", "script");
            assertRejected(tmp.resolve("event.html"),
                    "<html><body><img src=\"assets/x.png\" onerror=\"alert(1)\"></body></html>", "event attribute");
            require(KAITaskManager.list(KAITaskState.FAILED).size() == 5, "unsafe tasks traced as FAILED");

            System.out.println("[KAI-HTML-PARSER-SELFTEST] PASS assets=" + document.assets().size());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
        }
    }

    private static void assertRejected(Path file, String html, String what) throws Exception {
        Files.writeString(file, html, StandardCharsets.UTF_8);
        boolean rejected = false;
        try {
            KAITaskManager.createFromInput(file, "CLIENT_HTML");
        } catch (KAIHtmlSecurityException e) {
            rejected = true;
        } catch (IOException e) {
            // A missing asset is also acceptable only after the security contract
            // has accepted the URI; for these cases we expect security rejection.
            if (e.getCause() instanceof KAIHtmlSecurityException) rejected = true;
            else throw e;
        }
        require(rejected, "must reject " + what);
    }

    private static void require(boolean ok, String what) {
        if (!ok) throw new AssertionError("KAIHtmlTaskParserSelfTest failed: " + what);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
