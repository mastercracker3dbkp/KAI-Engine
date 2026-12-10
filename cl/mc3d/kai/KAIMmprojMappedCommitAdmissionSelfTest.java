package cl.mc3d.kai;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;

/** Deterministic host-admission regression for file-backed MMProj on Windows. */
public final class KAIMmprojMappedCommitAdmissionSelfTest {
    private KAIMmprojMappedCommitAdmissionSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldFree = System.getProperty("kai.ram.freeBytes.override");
        String oldTotal = System.getProperty("kai.ram.totalBytes.override");
        Path model = Files.createTempFile("kai-mmproj-commit-", ".gguf");
        long total = 16_989_728_768L;
        long free = 1_577_824_256L; // reproduced MMProj rejection on Windows 11
        long modelBytes = 1_159_030_368L;
        try {
            try (RandomAccessFile file = new RandomAccessFile(model.toFile(), "rw")) {
                file.setLength(modelBytes); // sparse, does not allocate a 1.1 GiB heap
            }
            System.setProperty("kai.ram.totalBytes.override", Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));
            KAIModelKey mmproj = KAIModelKey.of("MMPROJ_GGUF", model);
            KAIModelKey llm = KAIModelKey.of("LLM_GGUF", model);

            expectReject("INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM", () ->
                    KAIResourceManager.admitGenericHostForExecution(mmproj, modelBytes,
                            KAIModelRetentionMode.CACHED, true), "generic floor must still reject");

            KAIResourceManager.HostExecutionAdmission mapped =
                    KAIResourceManager.admitMappedMmprojHostForExecution(mmproj, modelBytes,
                            KAIModelRetentionMode.CACHED, true, 8L << 30, "TEST_INJECTED");
            check(mapped.transientExecution(), "mapped MMProj must execute TRANSIENT under pressure");
            check(!mapped.fullPageInAllowed(), "mapped MMProj must not eager page-in GGUF");
            check(mapped.executionFloorBytes() < free, "MMProj execution floor should fit reproduced RAM");
            check(mapped.executionFloorBytes() < KAINodeMemoryPolicy.forTotalBytes(total).transientExecutionFloorBytes(),
                    "mmap profile must be narrower than generic");

            // The GGUF can exceed currently available physical RAM: demand
            // paging is allowed; native/heap working set is still reserved.
            KAIResourceManager.HostExecutionAdmission larger =
                    KAIResourceManager.admitMappedMmprojHostForExecution(mmproj, 2_300_000_000L,
                            KAIModelRetentionMode.CACHED, true, 8L << 30, "TEST_INJECTED");
            check(larger.transientExecution() && !larger.fullPageInAllowed(),
                    "model size larger than physical free RAM must not force residency");

            expectReject("INSUFFICIENT_COMMIT_HEADROOM", () ->
                    KAIResourceManager.admitMappedMmprojHostForExecution(mmproj, modelBytes,
                            KAIModelRetentionMode.CACHED, true, 256L << 20, "TEST_INJECTED"),
                    "low commit must fail closed");

            System.setProperty("kai.ram.freeBytes.override", Long.toString(512L << 20));
            expectReject("INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM", () ->
                    KAIResourceManager.admitMappedMmprojHostForExecution(mmproj, modelBytes,
                            KAIModelRetentionMode.CACHED, true, 8L << 30, "TEST_INJECTED"),
                    "physical emergency reserve must be protected");
            System.setProperty("kai.ram.freeBytes.override", Long.toString(free));

            expectReject("PINNED_REQUIRES_CACHE_SAFE_RAM", () ->
                    KAIResourceManager.admitHostForExecution(mmproj, modelBytes,
                            KAIModelRetentionMode.PINNED, true), "pinned must never degrade");
            expectReject("INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM", () ->
                    KAIResourceManager.admitGenericHostForExecution(llm, modelBytes,
                            KAIModelRetentionMode.CACHED, true), "other generic kinds unchanged");
            boolean wrongKind = false;
            try {
                KAIResourceManager.admitMappedMmprojHostForExecution(llm, modelBytes,
                        KAIModelRetentionMode.CACHED, true, 8L << 30, "TEST_INJECTED");
            } catch (IllegalArgumentException expected) { wrongKind = true; }
            check(wrongKind, "MMProj-specific profile must reject other kinds");

            System.out.println("[KAI-MMPROJ-MAPPED-COMMIT-SELFTEST] PASS " + KAIVersion.VERSION
                    + " genericFloor=" + KAINodeMemoryPolicy.forTotalBytes(total).transientExecutionFloorBytes()
                    + " mappedFloor=" + mapped.executionFloorBytes()
                    + " commitGuard=ENFORCED retention=" + mapped.effectiveRetention());
        } finally {
            restore("kai.ram.totalBytes.override", oldTotal);
            restore("kai.ram.freeBytes.override", oldFree);
            Files.deleteIfExists(model);
        }
    }

    @FunctionalInterface private interface Check { void run(); }

    private static void expectReject(String reason, Check check, String description) {
        try { check.run(); }
        catch (KAILocalResourceAdmissionException rejected) {
            if (reason.equals(rejected.reasonCode())) return;
            throw new AssertionError(description + ": wrong reason " + rejected.reasonCode(), rejected);
        }
        throw new AssertionError(description + ": unexpectedly admitted");
    }
    private static void check(boolean pass, String reason) {
        if (!pass) throw new AssertionError(reason);
    }
    private static void restore(String key, String previous) {
        if (previous == null) System.clearProperty(key);
        else System.setProperty(key, previous);
    }
}
