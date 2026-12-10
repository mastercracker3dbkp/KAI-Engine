package cl.mc3d.kai.llama;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

/** v6.42.0 smoke test for the Engine service boundary logger. */
public final class KAIEngineServiceTraceSelfTest {
    private KAIEngineServiceTraceSelfTest() { }

    public static void main(String[] args) throws Exception {
        String prompt = "secret prompt\nline2";
        String hash = KAIEngineServiceTrace.promptSha256(prompt);
        if (hash.length() != 64) throw new AssertionError("sha256 length=" + hash.length());
        String visiblePrompt = KAIEngineServiceTrace.promptForLog(prompt);
        if (visiblePrompt == null || !visiblePrompt.contains("secret prompt") || !visiblePrompt.contains("\\n")) {
            throw new AssertionError("prompt must be visible in diagnostic trace: " + visiblePrompt);
        }
        String visibleOutput = KAIEngineServiceTrace.outputForLog("generated\nanswer");
        if (visibleOutput == null || !visibleOutput.contains("generated") || !visibleOutput.contains("\\n")) {
            throw new AssertionError("output must be visible in diagnostic trace: " + visibleOutput);
        }

        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream previous = System.out;
        try {
            System.setOut(new PrintStream(bytes, true, StandardCharsets.UTF_8));
            KAIEngineServiceTrace.log("CALL", "LLAMA_GENERATE", "req-1", "corr-1",
                    "requestedContext", 32768,
                    "requestedMaxTokens", 1024,
                    "promptChars", prompt.length(),
                    "promptSha256", hash,
                    "cudaProductionEnabled", false);
        } finally {
            System.setOut(previous);
        }
        String line = bytes.toString(StandardCharsets.UTF_8);
        require(line, "[KAI-ENGINE-SERVICE]");
        require(line, "ts=");
        require(line, "stage=CALL");
        require(line, "service=LLAMA_GENERATE");
        require(line, "requestId=req-1");
        require(line, "correlationId=corr-1");
        require(line, "requestedContext=32768");
        require(line, "cudaProductionEnabled=false");

        System.setProperty("kai.engine.log.prompt", "true");
        System.setProperty("kai.engine.log.prompt.maxChars", "8");
        String diagnostic = KAIEngineServiceTrace.promptForLog(prompt);
        if (diagnostic == null || diagnostic.length() < 8 || !diagnostic.endsWith("…")) {
            throw new AssertionError("diagnostic prompt limit not applied: " + diagnostic);
        }
        System.clearProperty("kai.engine.log.prompt");
        System.clearProperty("kai.engine.log.prompt.maxChars");

        System.out.println("KAIEngineServiceTraceSelfTest PASS v6.42.0 timestamp=true promptVisible=true outputVisible=true sha256=true");
    }

    private static void require(String value, String expected) {
        if (!value.contains(expected)) throw new AssertionError("missing: " + expected + " in " + value);
    }
}
