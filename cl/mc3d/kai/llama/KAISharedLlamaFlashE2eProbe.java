package cl.mc3d.kai.llama;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Optional model-level TEXT smoke test with the actual KAI inference runtime.
 * Execute in SEPARATE JVMs with Flash disabled/enabled: the Flash gate makes
 * its decision at context creation. This is not a multimodal vision test.
 */
public final class KAISharedLlamaFlashE2eProbe {
    private KAISharedLlamaFlashE2eProbe() { }

    public static void main(String[] args) {
        if (args.length < 1 || args.length > 3)
            throw new IllegalArgumentException("Usage: <model.gguf> [prompt] [maxTokens]");
        Path model = Path.of(args[0]);
        if (!Files.isRegularFile(model)) throw new IllegalArgumentException("GGUF not found: " + model);
        String prompt = args.length >= 2 ? args[1] : "Responde en una frase breve: ¿Qué es una red neuronal?";
        int maxTokens = args.length >= 3 ? Integer.parseInt(args[2]) : 32;
        if (prompt.isBlank() || maxTokens < 1 || maxTokens > 2048)
            throw new IllegalArgumentException("prompt/maxTokens invalid");
        KAISharedLlamaRuntime.GenerationOptions options =
                new KAISharedLlamaRuntime.GenerationOptions(maxTokens, 4096, true);
        KAISharedLlamaRuntime.OpenOptions open = new KAISharedLlamaRuntime.OpenOptions(0, 120_000L, options);
        long start = System.nanoTime();
        String output;
        try (KAISharedLlamaRuntime runtime = KAISharedLlamaRuntime.open(model, open)) {
            output = runtime.generate(prompt);
            if (output == null || output.isBlank()) throw new AssertionError("empty model output");
        }
        double elapsedMs = (System.nanoTime() - start) / 1e6;
        // Note: may report false even with opt-in when the physical gate rejects
        // the kernel; that's a VALID fallback, not evidence Flash executed.
        System.out.printf(Locale.ROOT,
                "[KAI-FLASH-MODEL-TEXT] PASS flashRequested=%s flashCertified=%s flashSelected=%s flashes=%s "
                + "rejections=%s elapsedMs=%.3f outputChars=%d%n",
                System.getProperty("kai.cuda.flash.enabled", "false"),
                System.getProperty("kai.cuda.flash.certified", "NOT_EVALUATED"),
                System.getProperty("kai.cuda.flash.selected", "NOT_EVALUATED"),
                System.getProperty("kai.cuda.flash.launches", "0"),
                System.getProperty("kai.cuda.flash.rejections", "0"), elapsedMs, output.length());
        System.out.println("OUTPUT_BEGIN\n" + output + "\nOUTPUT_END");
    }
}
