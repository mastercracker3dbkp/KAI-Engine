package cl.mc3d.kai;

import java.nio.file.Path;

/** Certifies v6.54.3 adaptive/learned GPU-primary host working-set admission. */
public final class KAIAdaptiveHostWorkingSetSelfTest {
    private static final long MIB = 1024L * 1024L;

    private KAIAdaptiveHostWorkingSetSelfTest() { }

    public static void main(String[] args) {
        String[] keys = {
                "kai.ram.freeBytes.override",
                "kai.ram.totalBytes.override",
                "kai.commit.headroomBytes.override",
                "kai.hostws.heap.usedBytes.override",
                "kai.hostws.heap.committedBytes.override",
                "kai.hostws.heap.maxBytes.override",
                "kai.hostws.nonHeap.usedBytes.override",
                "kai.hostws.direct.bytes.override",
                "kai.hostws.mapped.bytes.override",
                "kai.hostws.mapped.capacityBytes.override",
                "kai.model.ram.gpuPrimaryTransientExecutionReserveBytes",
                "kai.model.ram.gpuPrimaryHeapBurstReserveBytes",
                "kai.model.ram.gpuPrimaryNativeBurstReserveBytes",
                "kai.model.ram.gpuPrimaryHostStagingReserveBytes",
                "kai.model.ram.gpuPrimaryLearnedMarginBytes",
                "kai.model.ram.gpuPrimaryLearnedMultiplier"
        };
        String[] old = new String[keys.length];
        for (int i = 0; i < keys.length; i++) old[i] = System.getProperty(keys[i]);

        final long total = 16_989_728_768L;
        final long free = 2_314_362_880L;
        final long modelBytes = 5_027_785_824L;
        final long vramRequired = 6_167_000_000L;
        final long vramFree = 7_451_181_056L;
        KAIModelKey key = KAIModelKey.of("LLM_GGUF", Path.of("adaptive-host-ws-selftest.gguf"));

        try {
            System.setProperty("kai.ram.totalBytes.override", Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));
            System.setProperty("kai.commit.headroomBytes.override", Long.toString(8L * 1024L * MIB));
            System.setProperty("kai.hostws.heap.usedBytes.override", Long.toString(900L * MIB));
            System.setProperty("kai.hostws.heap.committedBytes.override", Long.toString(1100L * MIB));
            System.setProperty("kai.hostws.heap.maxBytes.override", Long.toString(4096L * MIB));
            System.setProperty("kai.hostws.nonHeap.usedBytes.override", Long.toString(180L * MIB));
            System.setProperty("kai.hostws.direct.bytes.override", Long.toString(128L * MIB));
            System.setProperty("kai.hostws.mapped.bytes.override", "0");
            System.setProperty("kai.hostws.mapped.capacityBytes.override", "0");
            System.clearProperty("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes");
            KAIHostWorkingSetEstimator.resetLearnedForTests(key.id());

            KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forTotalBytes(total);
            KAIHostWorkingSetEstimator.Estimate bootstrap =
                    KAIHostWorkingSetEstimator.estimateGpuPrimary(
                            key, policy, modelBytes, vramRequired, vramFree);

            require("BOOTSTRAP_ADAPTIVE".equals(bootstrap.source()), "first estimate must be bootstrap adaptive");
            require(bootstrap.executionFloorBytes() < policy.transientExecutionFloorBytes(),
                    "adaptive GPU floor must be below generic floor for reproduced machine");
            require(bootstrap.executionFloorBytes() < free,
                    "bootstrap adaptive floor must admit reproduced available RAM");
            require(bootstrap.hostWorkingSetEstimateBytes() > 0L,
                    "host working-set estimate must be explicit");
            require(bootstrap.commitHeadroomBytes() == 8L * 1024L * MIB,
                    "commit headroom override must be surfaced");
            require(bootstrap.vramRequiredBytes() == vramRequired && bootstrap.vramFreeBytes() == vramFree,
                    "VRAM diagnostics must be preserved");

            // Simulate one successful request that consumes 640 MiB of available
            // physical headroom at its PREFILL high-watermark.  The tracker must
            // learn that peak even though the GGUF itself remains file-backed.
            KAIHostWorkingSetEstimator.ExecutionTracker tracker =
                    KAIHostWorkingSetEstimator.beginExecution(key.id());
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free - 640L * MIB));
            tracker.sample("PREFILL");
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free - 256L * MIB));
            tracker.finish("DECODE_FINISH");

            KAIHostWorkingSetEstimator.LearnedPeak learned =
                    KAIHostWorkingSetEstimator.learnedPeak(key.id());
            require(learned.peakBytes() >= 640L * MIB,
                    "physical high-watermark was not learned");
            require("PREFILL".equals(learned.peakStage()),
                    "peak stage must identify PREFILL");

            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));
            KAIHostWorkingSetEstimator.Estimate adaptive =
                    KAIHostWorkingSetEstimator.estimateGpuPrimary(
                            key, policy, modelBytes, vramRequired, vramFree);
            require("LEARNED_HIGH_WATERMARK".equals(adaptive.source()),
                    "second estimate must use learned high-watermark");
            require(adaptive.learnedPeakBytes() >= 640L * MIB,
                    "learned peak must be visible in admission diagnostics");
            require(adaptive.executionFloorBytes() >= bootstrap.executionFloorBytes(),
                    "learned pressure must not reduce the protected floor");
            require(adaptive.executionFloorBytes() < free,
                    "learned floor must still admit the reproduced machine");

            KAIResourceManager.HostExecutionAdmission admission =
                    KAIResourceManager.admitGpuPrimaryHostForExecution(
                            key, modelBytes, KAIModelRetentionMode.CACHED, true,
                            vramRequired, vramFree);
            require(admission.effectiveRetention() == KAIModelRetentionMode.TRANSIENT,
                    "low-RAM learned path must still downgrade CACHED to TRANSIENT");
            require(!admission.fullPageInAllowed(),
                    "adaptive transient path must never eager-page the whole GGUF");

            System.out.println("[KAI-ADAPTIVE-HOST-WS-SELFTEST] PASS " + KAIVersion.VERSION
                    + " bootstrapFloor=" + bootstrap.executionFloorBytes()
                    + " learnedFloor=" + adaptive.executionFloorBytes()
                    + " learnedPeak=" + adaptive.learnedPeakBytes()
                    + " commitHeadroom=" + adaptive.commitHeadroomBytes()
                    + " vramRequired=" + adaptive.vramRequiredBytes()
                    + " vramFree=" + adaptive.vramFreeBytes()
                    + " retention=" + admission.effectiveRetention());
        } finally {
            KAIHostWorkingSetEstimator.resetLearnedForTests(key.id());
            for (int i = 0; i < keys.length; i++) restore(keys[i], old[i]);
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
