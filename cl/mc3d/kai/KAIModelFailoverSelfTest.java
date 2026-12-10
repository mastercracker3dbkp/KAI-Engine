package cl.mc3d.kai;

import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/** Failover test for stale/dead model owners; requires no GPU or Ignite. */
public final class KAIModelFailoverSelfTest {
    private KAIModelFailoverSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        Path home = Files.createTempDirectory("kai-model-failover-");
        KAINodeRuntime runtime = null;
        KAIModelLease lease = null;
        try {
            System.setProperty("kai.home", home.toString());
            System.setProperty("kai.instance.id", "survivor-02");
            System.setProperty("kai.node.id", "failover-node");
            KAIHome.initialize();
            runtime = KAINodeRuntime.start();
            Path model = home.resolve("failover.gguf");
            Files.writeString(model, "fake-model-for-failover");
            KAIModelKey key = KAIModelKey.of("LLM_GGUF", model);

            Path modelHome = KAIModelResidencyManager.residencyHome(key);
            Files.createDirectories(modelHome);
            Properties stale = new Properties();
            stale.setProperty("kai.node.id", "failover-node");
            stale.setProperty("kai.instance.id", "dead-owner-01");
            stale.setProperty("kai.runtime.id", "dead-owner-runtime");
            stale.setProperty("process.pid", "99999999");
            stale.setProperty("model.id", key.id());
            stale.setProperty("model.fingerprint", key.fingerprint());
            stale.setProperty("residency.state", KAIModelResidencyState.LOADING_GPU.name());
            stale.setProperty("claimedAtEpochMs", "1");
            stale.setProperty("heartbeat.epochMs", "1");
            try (OutputStream out = Files.newOutputStream(modelHome.resolve("owner.properties"))) {
                stale.store(out, "stale owner selftest");
            }

            check(KAIModelResidencyManager.find(key).isEmpty(), "stale owner must not be active");
            check(KAIModelResidencyManager.findSnapshot(key).isPresent(), "stale snapshot missing");
            lease = KAIModelFailoverManager.tryTakeover(key, runtime)
                    .orElseThrow(() -> new AssertionError("survivor did not acquire released lease"));
            check(lease.failoverRecovery(), "takeover not marked as recovery");
            check("dead-owner-runtime".equals(lease.recoveredFromRuntimeId()), "wrong recovered runtime");
            check("LOADING_GPU".equals(lease.recoveredFromState()), "abandoned LOADING state not recorded");
            KAIModelResidency now = KAIModelResidencyManager.find(key)
                    .orElseThrow(() -> new AssertionError("new owner not visible"));
            check(now.ownedBy(runtime), "survivor is not active owner");
            System.out.println("KAI-MODEL-FAILOVER-SELFTEST PASS model=" + key.id());
        } finally {
            if (lease != null) lease.close();
            if (runtime != null) runtime.close();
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
            stream.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                try { Files.deleteIfExists(p); } catch (Exception ignored) { }
            });
        } catch (Exception ignored) { }
    }
}
