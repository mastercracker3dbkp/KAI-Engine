package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;

/** Regression test for low-RAM TRANSIENT owner release before the next model stage. */
public final class KAILocalTransientReleaseSelfTest {
    private KAILocalTransientReleaseSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        Path home = Files.createTempDirectory("kai-transient-release-");
        try {
            System.setProperty("kai.home", home.toString());
            System.setProperty("kai.instance.id", "owner-transient");
            System.setProperty("kai.node.id", "transient-node");
            KAIHome.initialize();
            KAINodeRuntime runtime = KAINodeRuntime.start();
            Path model = home.resolve("transient.gguf");
            Files.writeString(model, "fake-model");
            KAIModelKey key = KAIModelKey.of("LLM_GGUF", model);
            KAIModelLease lease = KAIModelResidencyManager.tryAcquire(key, runtime)
                    .orElseThrow(() -> new IllegalStateException("lease not acquired"));
            lease.configurePressureRetention(KAIModelRetentionMode.TRANSIENT, "SELFTEST_LOW_RAM");
            lease.markState(KAIModelResidencyState.CPU_RESIDENT);
            AtomicBoolean evictorCalled = new AtomicBoolean(false);
            try (KAIModelRuntimeRegistry.Registration registration = KAIModelRuntimeRegistry.register(lease, () -> {
                        evictorCalled.set(true);
                    });
                 KAILocalModelServer server = KAILocalModelServer.start(lease, request -> {
                        check(lease.activeTasks() == 1, "remote task counter not active");
                        check(lease.activeConsumers() == 1, "remote consumer counter not active");
                        return KAILocalInferenceResponse.ok(request, "OK", runtime.instanceId(), runtime.runtimeId(), 1L);
                    })) {
                Optional<KAIModelResidency> found = KAIModelResidencyManager.find(key);
                check(found.isPresent(), "owner metadata missing");
                check(found.get().retentionMode() == KAIModelRetentionMode.TRANSIENT, "owner is not transient");
                KAILocalInferenceResponse response = KAILocalModelClient.infer(found.get(),
                        KAILocalInferenceRequest.text(key.id(), "hello", true));
                check(response.success(), "inference failed: " + response.error());
                check(evictorCalled.get(), "transient eviction callback did not run");
                check(!lease.isOpen(), "transient lease still open after infer returned");
                check(KAIModelResidencyManager.find(key).isEmpty(), "transient owner still resident after infer returned");
            }
            runtime.close();
            System.out.println("KAI-LOCAL-TRANSIENT-RELEASE-SELFTEST PASS");
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
            restore("kai.node.id", oldNode);
            deleteTree(home);
        }
    }

    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }

    private static void deleteTree(Path root) {
        try (var stream = Files.walk(root)) {
            stream.sorted(java.util.Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) { } });
        } catch (Exception ignored) { }
    }
}
