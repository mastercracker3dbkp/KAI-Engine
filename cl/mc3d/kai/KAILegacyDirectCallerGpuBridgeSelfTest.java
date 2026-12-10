package cl.mc3d.kai;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Certifies v6.54.4 iteration-1 compatibility routing for legacy/direct LLM
 * callers that still invoke the four-argument generic host-admission API.
 */
public final class KAILegacyDirectCallerGpuBridgeSelfTest {
    private KAILegacyDirectCallerGpuBridgeSelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys = {
                "kai.ram.freeBytes.override",
                "kai.ram.totalBytes.override",
                "kai.cuda.memory.freeBytes.override",
                "kai.cuda.memory.totalBytes.override",
                "kai.cuda.memory.deviceName.override",
                "kai.cuda.driver.certified",
                "kai.cuda.compute.ready",
                "kai.cuda.production.failed",
                "kai.model.placement.force",
                "kai.model.ram.autoGpuPrimaryFromGeneric",
                "kai.llama.deviceOrdinal",
                "kai.cuda.device.ordinal",
                "kai.commit.headroomBytes.override",
                "kai.hostws.heap.usedBytes.override",
                "kai.hostws.heap.committedBytes.override",
                "kai.hostws.heap.maxBytes.override",
                "kai.hostws.nonHeap.usedBytes.override",
                "kai.hostws.direct.bytes.override",
                "kai.hostws.mapped.bytes.override",
                "kai.hostws.mapped.capacityBytes.override",
                "kai.model.ram.gpuPrimaryTransientExecutionReserveBytes"
        };
        String[] old = new String[keys.length];
        for (int i = 0; i < keys.length; i++) old[i] = System.getProperty(keys[i]);

        Path model = Files.createTempFile("kai-v6544-direct-bridge-", ".gguf");
        final long total = 16_989_728_768L;
        final long free = 2_405_191_680L;
        final long modelBytes = 5_027_785_824L;
        final long vramFree = 7_451_181_056L;
        final long vramTotal = 8_585_216_000L;

        try {
            // Sparse file: placement preflight deliberately reads KAIModelKey.size().
            try (RandomAccessFile raf = new RandomAccessFile(model.toFile(), "rw")) {
                raf.setLength(modelBytes);
            }
            KAIModelKey llm = KAIModelKey.of("LLM_GGUF", model);

            System.setProperty("kai.ram.totalBytes.override", Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));
            System.setProperty("kai.cuda.memory.freeBytes.override", Long.toString(vramFree));
            System.setProperty("kai.cuda.memory.totalBytes.override", Long.toString(vramTotal));
            System.setProperty("kai.cuda.memory.deviceName.override", "RTX-4060-SELFTEST");
            System.setProperty("kai.cuda.driver.certified", "true");
            System.clearProperty("kai.cuda.compute.ready");
            System.setProperty("kai.cuda.production.failed", "false");
            System.clearProperty("kai.model.placement.force");
            System.setProperty("kai.model.ram.autoGpuPrimaryFromGeneric", "true");
            System.setProperty("kai.llama.deviceOrdinal", "0");
            System.setProperty("kai.commit.headroomBytes.override", Long.toString(8L << 30));
            System.setProperty("kai.hostws.heap.usedBytes.override", Long.toString(900L << 20));
            System.setProperty("kai.hostws.heap.committedBytes.override", Long.toString(1100L << 20));
            System.setProperty("kai.hostws.heap.maxBytes.override", Long.toString(4096L << 20));
            System.setProperty("kai.hostws.nonHeap.usedBytes.override", Long.toString(180L << 20));
            System.setProperty("kai.hostws.direct.bytes.override", Long.toString(128L << 20));
            System.setProperty("kai.hostws.mapped.bytes.override", "0");
            System.setProperty("kai.hostws.mapped.capacityBytes.override", "0");
            System.clearProperty("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes");
            KAIHostWorkingSetEstimator.resetLearnedForTests(llm.id());

            KAIModelPlacementDecision placement = KAIModelPlacementPolicy.decide(llm, 0);
            require(placement.gpu(), "reproduced RTX 4060 preflight must select GPU");

            KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forTotalBytes(total);
            require(free < policy.transientExecutionFloorBytes(),
                    "fixture must remain below the generic transient floor");

            // This is the exact API shape used by the external TestLab caller.
            KAIResourceManager.HostExecutionAdmission bridged =
                    KAIResourceManager.admitHostForExecution(
                            llm, modelBytes, KAIModelRetentionMode.CACHED, true);

            require(bridged.effectiveRetention() == KAIModelRetentionMode.TRANSIENT,
                    "legacy generic caller must be bridged to transient GPU-primary admission");
            require(!bridged.fullPageInAllowed(),
                    "bridged low-RAM execution must not full-page-in the GGUF");
            require(bridged.executionFloorBytes() < policy.transientExecutionFloorBytes(),
                    "bridged execution must use the adaptive GPU-primary floor");
            require(bridged.executionFloorBytes() <= free,
                    "adaptive floor must fit reproduced physical RAM");

            // Explicit opt-out restores old generic semantics.
            System.setProperty("kai.model.ram.autoGpuPrimaryFromGeneric", "false");
            requireGenericReject(llm, modelBytes, "bridge opt-out must preserve generic rejection");

            // Production failure also disables the bridge even if the driver probe passed.
            System.setProperty("kai.model.ram.autoGpuPrimaryFromGeneric", "true");
            System.setProperty("kai.cuda.production.failed", "true");
            requireGenericReject(llm, modelBytes, "failed CUDA production must not use GPU floor");

            System.setProperty("kai.cuda.production.failed", "false");
            System.setProperty("kai.model.placement.force", "CPU");
            requireGenericReject(llm, modelBytes, "forced CPU placement must not use GPU floor");

            System.out.println("[KAI-LEGACY-DIRECT-GPU-BRIDGE-SELFTEST] PASS " + KAIVersion.VERSION
                    + " modelBytes=" + modelBytes
                    + " free=" + free
                    + " genericFloor=" + policy.transientExecutionFloorBytes()
                    + " bridgedFloor=" + bridged.executionFloorBytes()
                    + " vramRequired=" + placement.requiredVramBytes()
                    + " vramFree=" + placement.freeVramBytes()
                    + " retention=" + bridged.effectiveRetention()
                    + " fullPageInAllowed=" + bridged.fullPageInAllowed());
        } finally {
            for (int i = 0; i < keys.length; i++) restore(keys[i], old[i]);
            try { Files.deleteIfExists(model); } catch (Exception ignored) { }
        }
    }

    private static void requireGenericReject(KAIModelKey key, long modelBytes, String message) {
        boolean rejected = false;
        try {
            KAIResourceManager.admitHostForExecution(
                    key, modelBytes, KAIModelRetentionMode.CACHED, true);
        } catch (KAILocalResourceAdmissionException expected) {
            rejected = "INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM".equals(expected.reasonCode());
        }
        require(rejected, message);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
