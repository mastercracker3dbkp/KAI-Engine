package cl.mc3d.kai;

import java.nio.file.Path;

/** Certifies v6.54.2 iteration-1 CUDA GPU-primary transient host admission. */
public final class KAIGpuPrimaryTransientAdmissionSelfTest {
    private KAIGpuPrimaryTransientAdmissionSelfTest() { }

    public static void main(String[] args) {
        String oldFree = System.getProperty("kai.ram.freeBytes.override");
        String oldTotal = System.getProperty("kai.ram.totalBytes.override");
        String oldGpuFloor = System.getProperty("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes");
        try {
            long total = 16_989_728_768L;
            long free = 2_314_362_880L;
            long model = 5_027_785_824L;
            System.setProperty("kai.ram.totalBytes.override", Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));
            System.clearProperty("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes");

            KAIModelKey key = KAIModelKey.of("LLM_GGUF",
                    Path.of("gpu-primary-low-ram-selftest.gguf"));

            boolean genericRejected = false;
            try {
                KAIResourceManager.admitHostForExecution(
                        key, model, KAIModelRetentionMode.CACHED, true);
            } catch (KAILocalResourceAdmissionException expected) {
                genericRejected = "INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM"
                        .equals(expected.reasonCode());
            }
            require(genericRejected, "generic floor must reproduce the low-RAM rejection");

            KAIResourceManager.HostExecutionAdmission gpu =
                    KAIResourceManager.admitGpuPrimaryHostForExecution(
                            key, model, KAIModelRetentionMode.CACHED, true);
            require(gpu.effectiveRetention() == KAIModelRetentionMode.TRANSIENT,
                    "GPU-primary pressure path must downgrade CACHED to TRANSIENT");
            require(!gpu.fullPageInAllowed(),
                    "GPU-primary transient path must not eagerly page in the full GGUF");
            require(gpu.executionFloorBytes() < free,
                    "GPU-primary floor must fit the reproduced available RAM");
            require(model > free,
                    "self-test must prove modelBytes may exceed current physical free RAM");

            // Also certify that a file-backed transient model may exceed the
            // cache/model budget without being rejected solely for residency.
            long hugeModel = KAINodeMemoryPolicy.forTotalBytes(total).modelBudgetBytes() + (512L * 1024L * 1024L);
            KAIResourceManager.HostExecutionAdmission oversized =
                    KAIResourceManager.admitGpuPrimaryHostForExecution(
                            key, hugeModel, KAIModelRetentionMode.TRANSIENT, true);
            require(oversized.effectiveRetention() == KAIModelRetentionMode.TRANSIENT,
                    "oversized file-backed model must remain executable as TRANSIENT when floor is safe");

            System.out.println("[KAI-GPU-PRIMARY-TRANSIENT-ADMISSION-SELFTEST] PASS " + KAIVersion.VERSION
                    + " free=" + free
                    + " model=" + model
                    + " genericFloor=" + KAINodeMemoryPolicy.forTotalBytes(total).transientExecutionFloorBytes()
                    + " gpuFloor=" + gpu.executionFloorBytes()
                    + " effectiveRetention=" + gpu.effectiveRetention()
                    + " fullPageInAllowed=" + gpu.fullPageInAllowed());
        } finally {
            restore("kai.ram.freeBytes.override", oldFree);
            restore("kai.ram.totalBytes.override", oldTotal);
            restore("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes", oldGpuFloor);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
