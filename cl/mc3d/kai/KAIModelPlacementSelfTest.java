package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;

/** Hardware-independent placement policy self-test using explicit VRAM overrides. */
public final class KAIModelPlacementSelfTest {
    private KAIModelPlacementSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldFree = System.getProperty("kai.cuda.memory.freeBytes.override");
        String oldTotal = System.getProperty("kai.cuda.memory.totalBytes.override");
        String oldMin = System.getProperty("kai.model.vram.minRuntimeOverheadBytes");
        String oldSafety = System.getProperty("kai.model.vram.safetyMarginBytes");
        String oldRatio = System.getProperty("kai.model.vram.runtimeOverheadRatio");
        String oldForce = System.getProperty("kai.model.placement.force");
        Path tmp = Files.createTempDirectory("kai-placement-selftest-");
        try {
            Path model = tmp.resolve("model.gguf");
            Files.write(model, new byte[1024]);
            KAIModelKey key = KAIModelKey.of("LLM_GGUF", model);
            System.setProperty("kai.model.vram.minRuntimeOverheadBytes", "512");
            System.setProperty("kai.model.vram.safetyMarginBytes", "256");
            System.setProperty("kai.model.vram.runtimeOverheadRatio", "0");
            System.setProperty("kai.cuda.memory.totalBytes.override", "8192");

            System.setProperty("kai.cuda.memory.freeBytes.override", "8192");
            KAIModelPlacementDecision gpu = KAIModelPlacementPolicy.decide(key, 0);
            if (!gpu.gpu()) throw new AssertionError("expected GPU placement: " + gpu);

            System.setProperty("kai.cuda.memory.freeBytes.override", "1200");
            KAIModelPlacementDecision cpu = KAIModelPlacementPolicy.decide(key, 0);
            if (!cpu.cpu() || !"INSUFFICIENT_VRAM".equals(cpu.reason())) {
                throw new AssertionError("expected CPU fallback: " + cpu);
            }

            System.setProperty("kai.model.placement.force", "CPU");
            System.setProperty("kai.cuda.memory.freeBytes.override", "8192");
            KAIModelPlacementDecision forced = KAIModelPlacementPolicy.decide(key, 0);
            if (!forced.cpu()) throw new AssertionError("forced CPU ignored: " + forced);

            System.out.println("[KAI-MODEL-PLACEMENT-SELFTEST] PASS gpu=" + gpu.requiredVramBytes()
                    + " cpuReason=" + cpu.reason());
        } finally {
            restore("kai.cuda.memory.freeBytes.override", oldFree);
            restore("kai.cuda.memory.totalBytes.override", oldTotal);
            restore("kai.model.vram.minRuntimeOverheadBytes", oldMin);
            restore("kai.model.vram.safetyMarginBytes", oldSafety);
            restore("kai.model.vram.runtimeOverheadRatio", oldRatio);
            restore("kai.model.placement.force", oldForce);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
