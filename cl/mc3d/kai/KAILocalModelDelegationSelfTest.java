package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

/** Loopback delegation contract test; requires no model, GPU or Ignite. */
public final class KAILocalModelDelegationSelfTest {
    private KAILocalModelDelegationSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        Path home = Files.createTempDirectory("kai-local-delegation-");
        try {
            System.setProperty("kai.home", home.toString());
            System.setProperty("kai.instance.id", "owner-01");
            System.setProperty("kai.node.id", "selftest-node");
            KAIHome.initialize();
            KAINodeRuntime runtime = KAINodeRuntime.start();
            Path model = home.resolve("test.gguf");
            Files.writeString(model, "fake-model");
            KAIModelKey key = KAIModelKey.of("LLM_GGUF", model);
            KAIModelLease lease = KAIModelResidencyManager.tryAcquire(key, runtime)
                    .orElseThrow(() -> new IllegalStateException("lease not acquired"));
            lease.markState(KAIModelResidencyState.CPU_RESIDENT);
            final KAIModelLease activeLease = lease;
            try (KAILocalModelServer server = KAILocalModelServer.start(lease, request -> {
                    check(activeLease.activeTasks() == 1, "remote task counter not active");
                    check(activeLease.activeConsumers() == 1, "remote consumer counter not active");
                    return KAILocalInferenceResponse.ok(request, "ECHO:" + request.prompt(),
                            runtime.instanceId(), runtime.runtimeId(), 1L);
                })) {
                Optional<KAIModelResidency> found = KAIModelResidencyManager.find(key);
                check(found.isPresent(), "owner metadata missing");
                check(found.get().hasLocalEndpoint(), "local endpoint missing");
                KAILocalInferenceRequest req = KAILocalInferenceRequest.text(key.id(), "hello", true);
                KAILocalInferenceResponse response = KAILocalModelClient.infer(found.get(), req);
                check(response.success(), "delegation response failed: " + response.error());
                check("ECHO:hello".equals(response.output()), "unexpected output: " + response.output());
                check(runtime.instanceId().equals(response.ownerInstanceId()), "wrong owner instance");
                check(lease.activeTasks() == 0 && lease.activeConsumers() == 0, "remote usage counters did not return to zero");
                check(lease.totalTasks() >= 1 && lease.totalConsumers() >= 1, "remote usage totals not recorded");
            }
            lease.close();
            runtime.close();
            System.out.println("KAI-LOCAL-MODEL-DELEGATION-SELFTEST PASS");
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
