package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelResidency;
import java.nio.file.Path;

/**
 * Real-GGUF lifecycle certification for V6.34.0.
 *
 * Usage:
 *   java ... cl.mc3d.kai.llama.KAISharedLlamaLifecycleCertificationProbe <model.gguf> [prompt]
 *
 * The probe loads/generates twice in the same JVM and asserts that the second
 * consumer reuses the already resident model instead of reloading its weights.
 */
public final class KAISharedLlamaLifecycleCertificationProbe {
    private KAISharedLlamaLifecycleCertificationProbe() { }

    public static void main(String[] args) {
        if (args == null || args.length == 0 || args[0] == null || args[0].isBlank()) {
            throw new IllegalArgumentException("Usage: KAISharedLlamaLifecycleCertificationProbe <model.gguf> [prompt]");
        }
        Path gguf = Path.of(args[0]).toAbsolutePath().normalize();
        String prompt = args.length > 1 ? args[1] : "Responde solamente: KAI LLAMA RESIDENT OK";

        String firstOwner;
        long firstLoads;
        String firstOutput;
        try (KAISharedLlamaRuntime first = KAISharedLlamaRuntime.open(gguf)) {
            KAIModelResidency residency = first.residency().orElseThrow();
            firstOwner = residency.ownerRuntimeId();
            firstOutput = first.generate(prompt);
            require(firstOutput != null && !firstOutput.isBlank(), "first generation is empty");
            KAISharedLlamaRuntime.Diagnostics d = first.diagnostics();
            require(d.localOwner(), "first consumer should own the model in an isolated probe");
            require(d.loadCount() >= 1L, "first consumer did not record a load");
            firstLoads = d.loadCount();
        }

        String secondOutput;
        try (KAISharedLlamaRuntime second = KAISharedLlamaRuntime.open(gguf)) {
            KAIModelResidency residency = second.residency().orElseThrow();
            require(firstOwner.equals(residency.ownerRuntimeId()), "owner changed between requests");
            secondOutput = second.generate(prompt);
            require(secondOutput != null && !secondOutput.isBlank(), "second generation is empty");
            KAISharedLlamaRuntime.Diagnostics d = second.diagnostics();
            require(d.loadCount() == firstLoads,
                    "second consumer reloaded model: firstLoads=" + firstLoads + " secondLoads=" + d.loadCount());
            require(d.localAttachCount() >= 1L, "second consumer did not reuse local owner");
            System.out.println("KAISharedLlamaLifecycleCertificationProbe PASS version="
                    + KAISharedLlamaRuntime.VERSION
                    + " placement=" + d.placement()
                    + " ownerRuntime=" + d.ownerRuntimeId()
                    + " loads=" + d.loadCount()
                    + " handles=" + d.handlesOpened()
                    + " localGenerations=" + d.localGenerationCount());
        }
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
