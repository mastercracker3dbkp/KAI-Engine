package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Self-test for local node identity and same-node JVM presence detection. */
public final class KAINodeSelfTest {
    private KAINodeSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        String oldTtl = System.getProperty("kai.node.heartbeat.ttl.ms");
        Path tmp = Files.createTempDirectory("kai-node-selftest-");
        try {
            System.setProperty("kai.home", tmp.toString());
            System.setProperty("kai.instance.id", "kai-a");
            System.setProperty("kai.node.id", "node-selftest");
            System.setProperty("kai.node.heartbeat.ttl.ms", "1000");
            KAIHome.initialize();
            KAINodeManager.initializeNode();

            long now = System.currentTimeMillis();
            long pid = ProcessHandle.current().pid();
            KAINodeManager.writeHeartbeat("kai-a", "kai-a-runtime", pid, now - 100, now);
            KAINodeManager.writeHeartbeat("kai-b", "kai-b-runtime", pid, now - 100, now);

            List<KAINodeInstance> active = KAINodeManager.listActiveInstances(now);
            if (active.size() != 2) throw new AssertionError("Expected 2 active local instances, got " + active);
            if (!KAINodeManager.hasOtherActiveInstance("kai-a-runtime")) {
                throw new AssertionError("Second local instance was not detected");
            }

            KAINodeManager.writeHeartbeat("kai-stale", "stale-runtime", pid, now - 10_000, now - 10_000);
            active = KAINodeManager.listActiveInstances(now);
            if (active.stream().anyMatch(p -> p.runtimeId().equals("stale-runtime"))) {
                throw new AssertionError("Stale runtime must not be active");
            }

            if (!Files.isRegularFile(KAINodeManager.currentNode().nodePropertiesFile())) {
                throw new AssertionError("node.properties was not created");
            }
            System.out.println("[KAI-NODE-SELFTEST] PASS node=" + KAINodeManager.getNodeId()
                    + " active=" + active.size());
        } finally {
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
            restore("kai.node.id", oldNode);
            restore("kai.node.heartbeat.ttl.ms", oldTtl);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
