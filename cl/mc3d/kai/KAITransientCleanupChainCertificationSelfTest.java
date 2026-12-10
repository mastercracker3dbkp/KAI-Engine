package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.51.6 deterministic cleanup certification.
 *
 * <p>Certifies the lifecycle that matters on low-RAM nodes without requiring a
 * real GGUF/CUDA device: a TRANSIENT GPU-resident owner serves one inference,
 * reaches active=0/0/0 under concurrent metadata heartbeat, executes its full
 * runtime-eviction callback, disappears from residency, and only then is the
 * next (Kokoro-like) model admitted. The chain is repeated to detect leaked
 * owners/registrations between tasks.</p>
 */
public final class KAITransientCleanupChainCertificationSelfTest {
    private KAITransientCleanupChainCertificationSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        String oldRetries = System.getProperty("kai.model.metadata.moveRetries");
        String oldBase = System.getProperty("kai.model.metadata.retryBaseMs");
        String oldMax = System.getProperty("kai.model.metadata.retryMaxMs");
        String oldReleaseTimeout = System.getProperty("kai.model.transient.release.timeout.ms");

        Path home = Files.createTempDirectory("kai-transient-cleanup-cert-");
        AtomicBoolean heartbeatStop = new AtomicBoolean(false);
        AtomicReference<Throwable> heartbeatFailure = new AtomicReference<>();
        KAINodeRuntime runtime = null;
        Thread heartbeat = null;
        final int cycles = 12;
        try {
            System.setProperty("kai.home", home.toString());
            System.setProperty("kai.instance.id", "cleanup-cert-instance");
            System.setProperty("kai.node.id", "cleanup-cert-node");
            System.setProperty("kai.model.metadata.moveRetries", "12");
            System.setProperty("kai.model.metadata.retryBaseMs", "1");
            System.setProperty("kai.model.metadata.retryMaxMs", "16");
            System.setProperty("kai.model.transient.release.timeout.ms", "5000");

            KAIHome.initialize();
            runtime = KAINodeRuntime.start();
            final KAINodeRuntime activeRuntime = runtime;

            Path llmFile = home.resolve("deepseek-selftest.gguf");
            Path kokoroFile = home.resolve("kokoro-selftest.pth");
            Files.write(llmFile, new byte[64 * 1024]);
            Files.write(kokoroFile, new byte[8 * 1024]);
            KAIModelKey llmKey = KAIModelKey.of("LLM_GGUF", llmFile);
            KAIModelKey kokoroKey = KAIModelKey.of("KOKORO", kokoroFile);

            heartbeat = new Thread(() -> {
                try {
                    while (!heartbeatStop.get()) {
                        KAIModelResidencyManager.refreshOwnedLeases(activeRuntime.runtimeId());
                        Thread.sleep(1L);
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (Throwable t) {
                    heartbeatFailure.compareAndSet(null, t);
                }
            }, "kai-cleanup-cert-heartbeat");
            heartbeat.setDaemon(true);
            heartbeat.start();

            for (int cycle = 1; cycle <= cycles; cycle++) {
                final int cycleNo = cycle;
                KAIModelLease llmLease = KAIModelResidencyManager.tryAcquire(llmKey, runtime)
                        .orElseThrow(() -> new AssertionError("cycle " + cycleNo + ": cannot acquire LLM lease"));
                llmLease.configurePressureRetention(KAIModelRetentionMode.TRANSIENT, "CERT_LOW_RAM");
                llmLease.markPlacement(new KAIModelPlacementDecision(
                        KAIModelPlacement.GPU, 0, "CERT_GPU", llmKey.size(),
                        llmKey.size() + 1024L, llmKey.size() + 4096L,
                        llmKey.size() + 8192L, 512L, 512L, "CERT_GPU_RESIDENT"));
                llmLease.markState(KAIModelResidencyState.GPU_RESIDENT);

                AtomicLong simulatedHostBytes = new AtomicLong(llmKey.size());
                AtomicLong simulatedVramBytes = new AtomicLong(llmKey.size() + 1024L);
                AtomicBoolean evictionCallback = new AtomicBoolean(false);

                try (KAIModelRuntimeRegistry.Registration registration = KAIModelRuntimeRegistry.register(llmLease, () -> {
                            simulatedHostBytes.set(0L);
                            simulatedVramBytes.set(0L);
                            evictionCallback.set(true);
                        });
                     KAILocalModelServer server = KAILocalModelServer.start(llmLease, request -> {
                            require(llmLease.activeTasks() == 1, "cycle " + cycleNo + ": remote task not active");
                            require(llmLease.activeConsumers() == 1, "cycle " + cycleNo + ": remote consumer not active");
                            return KAILocalInferenceResponse.ok(request, "LLM_OK_" + cycleNo,
                                    activeRuntime.instanceId(), activeRuntime.runtimeId(), 1L);
                        })) {

                    Optional<KAIModelResidency> owner = KAIModelResidencyManager.find(llmKey);
                    require(owner.isPresent(), "cycle " + cycleNo + ": LLM owner metadata missing");
                    require(!KAIModelResidencyManager.ownerLeaseReleased(llmKey),
                            "cycle " + cycleNo + ": LLM lease lock was not held during residency");
                    require(owner.get().retentionMode() == KAIModelRetentionMode.TRANSIENT,
                            "cycle " + cycleNo + ": LLM not TRANSIENT");

                    KAILocalInferenceResponse response = KAILocalModelClient.infer(owner.get(),
                            KAILocalInferenceRequest.text(llmKey.id(), "prompt-" + cycleNo, true));
                    require(response.success(), "cycle " + cycleNo + ": LLM inference failed: " + response.error());
                    require(("LLM_OK_" + cycleNo).equals(response.output()), "cycle " + cycleNo + ": wrong LLM output");
                    require(evictionCallback.get(), "cycle " + cycleNo + ": eviction callback did not run");
                    require(simulatedHostBytes.get() == 0L, "cycle " + cycleNo + ": host model bytes not released");
                    require(simulatedVramBytes.get() == 0L, "cycle " + cycleNo + ": VRAM bytes not released");
                    require(!llmLease.isOpen(), "cycle " + cycleNo + ": transient LLM lease remains open");
                    require(KAIModelResidencyManager.ownerLeaseReleased(llmKey),
                            "cycle " + cycleNo + ": authoritative lease lock remains held after release");
                    require(KAIModelResidencyManager.find(llmKey).isEmpty(), "cycle " + cycleNo + ": LLM owner remains resident");
                    require(!KAIModelRuntimeRegistry.registered(llmKey.id()), "cycle " + cycleNo + ": runtime registry leaked LLM");
                    Path ownerFile = KAIModelResidencyManager.residencyHome(llmKey).resolve("owner.properties");
                    require(!Files.exists(ownerFile), "cycle " + cycleNo + ": owner.properties survived release");
                    Path audit = KAIModelResidencyManager.residencyHome(llmKey).resolve("eviction.properties");
                    require(Files.isRegularFile(audit), "cycle " + cycleNo + ": eviction audit missing");

                    System.out.println("[KAI-TRANSIENT-CLEANUP-CERT] cycle=" + cycleNo
                            + " stage=LLM_RELEASED active=0/0/0 hostReleased=true vramReleased=true ownerAbsent=true");
                }

                // The next model stage is deliberately acquired only after infer() returned.
                // If the release barrier or metadata cleanup regresses, this sequential chain fails.
                KAIModelLease kokoroLease = KAIModelResidencyManager.tryAcquire(kokoroKey, runtime)
                        .orElseThrow(() -> new AssertionError("cycle " + cycleNo + ": next model cannot acquire residency"));
                kokoroLease.configureResidencyPolicy(new KAIModelResidencyPolicy.Decision(
                        KAIModelRetentionMode.CACHED, false, true, 0, true, "CERT_NEXT_MODEL"));
                kokoroLease.markState(KAIModelResidencyState.CPU_RESIDENT);
                try (KAIModelUse use = kokoroLease.beginTask()) {
                    require(kokoroLease.activeTasks() == 1, "cycle " + cycleNo + ": Kokoro task not active");
                }
                require(kokoroLease.activeTasks() == 0, "cycle " + cycleNo + ": Kokoro task leaked");
                kokoroLease.close();
                require(KAIModelResidencyManager.find(kokoroKey).isEmpty(), "cycle " + cycleNo + ": Kokoro owner leaked");
                require(KAIModelResidencyManager.listOwnedByNode().isEmpty(),
                        "cycle " + cycleNo + ": residual model owner after sequential chain");
                if (heartbeatFailure.get() != null) {
                    throw new AssertionError("cycle " + cycleNo + ": metadata heartbeat escaped lifecycle", heartbeatFailure.get());
                }
                System.out.println("[KAI-TRANSIENT-CLEANUP-CERT] cycle=" + cycleNo
                        + " stage=NEXT_MODEL_ADMITTED kind=KOKORO residualOwners=0");
            }

            heartbeatStop.set(true);
            heartbeat.join(TimeUnit.SECONDS.toMillis(5));
            require(!heartbeat.isAlive(), "metadata heartbeat did not stop");
            if (heartbeatFailure.get() != null) throw new AssertionError("metadata heartbeat failed", heartbeatFailure.get());
            require(KAIModelResidencyManager.listOwnedByNode().isEmpty(), "owners remain after all cycles");

            System.out.println("[KAI-TRANSIENT-CLEANUP-CERT] PASS version=" + KAIVersion.VERSION
                    + " cycles=" + cycles
                    + " sequence=INFER->ACTIVE_ZERO->EVICT->HOST_VRAM_RELEASE->NEXT_MODEL");
        } finally {
            heartbeatStop.set(true);
            if (heartbeat != null) {
                heartbeat.interrupt();
                try { heartbeat.join(TimeUnit.SECONDS.toMillis(2)); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
            if (runtime != null) runtime.close();
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
            restore("kai.node.id", oldNode);
            restore("kai.model.metadata.moveRetries", oldRetries);
            restore("kai.model.metadata.retryBaseMs", oldBase);
            restore("kai.model.metadata.retryMaxMs", oldMax);
            restore("kai.model.transient.release.timeout.ms", oldReleaseTimeout);
            deleteTree(home);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }

    private static void deleteTree(Path root) {
        if (root == null || !Files.exists(root)) return;
        try (var stream = Files.walk(root)) {
            stream.sorted(Comparator.reverseOrder()).forEach(path -> {
                try { Files.deleteIfExists(path); } catch (Exception ignored) { }
            });
        } catch (Exception ignored) { }
    }
}
