package cl.mc3d.kai;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * v6.54.5 routing-closure certification for host admission.
 *
 * <p>Proves that only an eligible legacy LLM caller can auto-bridge to the
 * GPU-primary floor, while explicit generic/CPU-fallback paths and non-LLM
 * resources remain fail-closed under the reproduced low-RAM fixture.</p>
 */
public final class KAIHostAdmissionRoutingClosureSelfTest {
    private KAIHostAdmissionRoutingClosureSelfTest() { }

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
                "kai.model.ram.mmprojMappedAdmission.enabled",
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

        Path model = Files.createTempFile("kai-v6545-routing-closure-", ".gguf");
        final long total = 16_989_728_768L;
        final long free = 2_405_191_680L;
        final long modelBytes = 5_027_785_824L;
        final long vramFree = 7_451_181_056L;
        final long vramTotal = 8_585_216_000L;

        try {
            try (RandomAccessFile raf = new RandomAccessFile(model.toFile(), "rw")) {
                raf.setLength(modelBytes);
            }

            KAIModelKey llm = KAIModelKey.of("LLM_GGUF", model);
            KAIModelKey mmproj = KAIModelKey.of("MMPROJ_GGUF", model);
            KAIModelKey embedding = KAIModelKey.of("TEXT_EMBEDDING_GGUF", model);

            configure(total, free, vramFree, vramTotal);
            KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forTotalBytes(total);
            require(free < policy.transientExecutionFloorBytes(),
                    "fixture must be below generic transient floor");
            KAIModelPlacementDecision placement = KAIModelPlacementPolicy.decide(llm, 0);
            require(placement.gpu(), "fixture must independently select GPU");

            // Legacy/direct LLM API is the only implicit bridge.
            KAIResourceManager.HostExecutionAdmission bridged =
                    KAIResourceManager.admitHostForExecution(
                            llm, modelBytes, KAIModelRetentionMode.CACHED, true);
            require(bridged.transientExecution(), "eligible legacy LLM must bridge to TRANSIENT");
            require(!bridged.fullPageInAllowed(), "bridged low-RAM LLM must not full-page-in");
            require(bridged.executionFloorBytes() < policy.transientExecutionFloorBytes(),
                    "legacy bridge must use GPU-primary adaptive floor");

            // Explicit CPU/generic authority must never auto-bridge.
            requireGenericReject(() -> KAIResourceManager.admitGenericHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "explicit generic LLM must reject under generic floor");
            requireGenericReject(() -> KAIResourceManager.admitCpuFallbackHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.CACHED, true, "SELFTEST_CUDA_FAILURE"),
                    "CPU fallback revalidation must reject under generic floor");

            // This test isolates the legacy LLM GPU-primary bridge: the new
            // Windows-only mapped MMProj profile is intentionally disabled.
            requireGenericReject(() -> KAIResourceManager.admitHostForExecution(
                    mmproj, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "MMPROJ must not inherit LLM compatibility bridge");
            requireGenericReject(() -> KAIResourceManager.admitHostForExecution(
                    embedding, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "embedding runtime must request GPU-primary admission explicitly");

            // Explicit GPU-primary embeddings remain supported by the common estimator.
            KAIResourceManager.HostExecutionAdmission explicitEmbedding =
                    KAIResourceManager.admitGpuPrimaryHostForExecution(
                            embedding, modelBytes, KAIModelRetentionMode.CACHED, true,
                            placement.requiredVramBytes(), placement.freeVramBytes());
            require(explicitEmbedding.transientExecution(),
                    "explicit embedding GPU-primary admission should remain available");
            require(!explicitEmbedding.fullPageInAllowed(),
                    "explicit embedding transient path must not full-page-in");

            // PINNED never degrades, even for an otherwise bridge-eligible LLM.
            requirePinnedReject(() -> KAIResourceManager.admitHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.PINNED, true),
                    "PINNED must require cache-safe RAM");

            // Insufficient VRAM must leave the old caller on the generic path.
            System.setProperty("kai.cuda.memory.freeBytes.override", Long.toString(1L << 30));
            requireGenericReject(() -> KAIResourceManager.admitHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "insufficient VRAM must not use GPU-primary host floor");

            // Restore GPU fixture, then verify certification/production gates.
            System.setProperty("kai.cuda.memory.freeBytes.override", Long.toString(vramFree));
            System.setProperty("kai.cuda.driver.certified", "false");
            requireGenericReject(() -> KAIResourceManager.admitHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "uncertified CUDA must not bridge");

            System.setProperty("kai.cuda.driver.certified", "true");
            System.setProperty("kai.cuda.production.failed", "true");
            requireGenericReject(() -> KAIResourceManager.admitHostForExecution(
                    llm, modelBytes, KAIModelRetentionMode.CACHED, true),
                    "failed CUDA production must not bridge");

            System.out.println("[KAI-HOST-ADMISSION-ROUTING-CLOSURE-SELFTEST] PASS "
                    + KAIVersion.VERSION
                    + " genericFloor=" + policy.transientExecutionFloorBytes()
                    + " bridgedFloor=" + bridged.executionFloorBytes()
                    + " free=" + free
                    + " vramRequired=" + placement.requiredVramBytes()
                    + " vramFree=" + placement.freeVramBytes());
        } finally {
            KAIHostWorkingSetEstimator.resetLearnedForTests(KAIModelKey.of("LLM_GGUF", model).id());
            KAIHostWorkingSetEstimator.resetLearnedForTests(KAIModelKey.of("TEXT_EMBEDDING_GGUF", model).id());
            for (int i = 0; i < keys.length; i++) restore(keys[i], old[i]);
            try { Files.deleteIfExists(model); } catch (Exception ignored) { }
        }
    }

    private static void configure(long total, long free, long vramFree, long vramTotal) {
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
        System.setProperty("kai.model.ram.mmprojMappedAdmission.enabled", "false");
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
    }

    private static void requireGenericReject(ThrowingAction action, String message) {
        boolean rejected = false;
        try {
            action.run();
        } catch (KAILocalResourceAdmissionException expected) {
            rejected = "INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM".equals(expected.reasonCode());
        } catch (Exception other) {
            throw new AssertionError(message + ": unexpected " + other, other);
        }
        require(rejected, message);
    }

    private static void requirePinnedReject(ThrowingAction action, String message) {
        boolean rejected = false;
        try {
            action.run();
        } catch (KAILocalResourceAdmissionException expected) {
            rejected = "PINNED_REQUIRES_CACHE_SAFE_RAM".equals(expected.reasonCode());
        } catch (Exception other) {
            throw new AssertionError(message + ": unexpected " + other, other);
        }
        require(rejected, message);
    }

    @FunctionalInterface
    private interface ThrowingAction { void run() throws Exception; }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
