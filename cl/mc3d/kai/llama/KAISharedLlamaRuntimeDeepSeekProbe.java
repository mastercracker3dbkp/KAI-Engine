package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelResidency;
import java.nio.file.Path;

/**
 * Optional real-model smoke probe for V6.34.0.
 *
 * Usage:
 *   java ... cl.mc3d.kai.llama.KAISharedLlamaRuntimeDeepSeekProbe <model.gguf> [prompt]
 */
public final class KAISharedLlamaRuntimeDeepSeekProbe {
    public static void main(String[] args) {
        if (args == null || args.length == 0 || args[0] == null || args[0].isBlank()) {
            throw new IllegalArgumentException("Usage: KAISharedLlamaRuntimeDeepSeekProbe <model.gguf> [prompt]");
        }
        Path gguf = Path.of(args[0]);
        String prompt = args.length > 1 ? args[1] : "Responde solamente: KAI LLAMA OK";
        long start = System.nanoTime();
        try (KAISharedLlamaRuntime shared = KAISharedLlamaRuntime.open(gguf)) {
            KAIModelResidency residency = shared.residency().orElseThrow();
            String output = shared.generate(prompt);
            if (output == null || output.isBlank()) {
                throw new AssertionError("DeepSeek generated an empty response");
            }
            System.out.println("KAISharedLlamaRuntimeDeepSeekProbe PASS version="
                    + KAISharedLlamaRuntime.VERSION
                    + " localOwner=" + shared.localOwner()
                    + " state=" + residency.state()
                    + " placement=" + (residency.placement() == null ? "" : residency.placement())
                    + " elapsedMs=" + ((System.nanoTime() - start) / 1_000_000L));
            System.out.println("OUTPUT_BEGIN");
            System.out.println(output);
            System.out.println("OUTPUT_END");
        }
    }
}
