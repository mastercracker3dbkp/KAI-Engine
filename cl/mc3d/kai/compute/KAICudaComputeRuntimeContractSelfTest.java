package cl.mc3d.kai.compute;

import java.nio.file.Files;
import java.nio.file.Path;

/** Static contract check: compute-only CUDA bootstrap must not depend on a model runtime. */
public final class KAICudaComputeRuntimeContractSelfTest {
    private KAICudaComputeRuntimeContractSelfTest() { }
    public static void main(String[] args) throws Exception {
        Path source = Path.of(System.getProperty("kai.engine.source", "src/cl/mc3d/kai/compute/KAICudaComputeRuntime.java"));
        String text = Files.readString(source);
        require(!text.contains("KAISharedLlamaRuntime"), "compute bootstrap must not reference LLAMA runtime");
        require(!text.contains("KAILlamaModel"), "compute bootstrap must not require a LLAMA model");
        require(text.contains("model=NONE"), "compute-only trace");
        System.out.println("[KAI-CUDA-COMPUTE-CONTRACT-SELFTEST] PASS");
    }
    private static void require(boolean ok, String message) { if (!ok) throw new AssertionError(message); }
}
