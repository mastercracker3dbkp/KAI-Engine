package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

/** Self-test for exclusive node-local model ownership and lease release. */
public final class KAIModelResidencySelfTest {
    private KAIModelResidencySelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome = System.getProperty("kai.home");
        String oldInstance = System.getProperty("kai.instance.id");
        String oldNode = System.getProperty("kai.node.id");
        String oldFreeOverride = System.getProperty("kai.cuda.memory.freeBytes.override");
        String oldTotalOverride = System.getProperty("kai.cuda.memory.totalBytes.override");
        Path tmp = Files.createTempDirectory("kai-model-residency-selftest-");
        KAINodeRuntime runtime = null;
        KAIModelLease lease = null;
        try {
            System.setProperty("kai.home", tmp.toString());
            System.setProperty("kai.instance.id", "kai-owner");
            System.setProperty("kai.node.id", "node-residency-selftest");
            Path model = tmp.resolve("model.gguf");
            Files.writeString(model, "fake-model-for-residency-selftest");

            runtime = KAINodeRuntime.start();
            KAIModelKey key = KAIModelKey.of("LLM_GGUF", model);
            Optional<KAIModelLease> acquired = KAIModelResidencyManager.tryAcquire(key, runtime);
            if (acquired.isEmpty()) throw new AssertionError("first owner could not acquire lease");
            lease = acquired.get();

            KAIModelResidency residency = KAIModelResidencyManager.find(key)
                    .orElseThrow(() -> new AssertionError("owner metadata not visible"));
            if (!residency.ownerRuntimeId().equals(runtime.runtimeId())) {
                throw new AssertionError("unexpected owner runtime: " + residency);
            }
            if (residency.state() != KAIModelResidencyState.RESERVED) {
                throw new AssertionError("expected RESERVED state: " + residency.state());
            }
            System.setProperty("kai.cuda.memory.freeBytes.override", "0");
            System.setProperty("kai.cuda.memory.totalBytes.override", "0");
            KAIModelPlacementDecision placement = KAIModelPlacementPolicy.decide(key, 0);
            lease.markPlacement(placement);
            residency = KAIModelResidencyManager.find(key)
                    .orElseThrow(() -> new AssertionError("placement metadata not visible"));
            if (residency.placement() != KAIModelPlacement.CPU
                    || residency.state() != KAIModelResidencyState.LOADING_CPU) {
                throw new AssertionError("CPU placement metadata mismatch: " + residency);
            }

            // Same JVM/key returns the already-held lease and never duplicates ownership.
            KAIModelLease same = KAIModelResidencyManager.tryAcquire(key, runtime)
                    .orElseThrow(() -> new AssertionError("same runtime lost its own lease"));
            if (same != lease) throw new AssertionError("duplicate local lease object created");

            if (KAIModelResidencyManager.listOwnedByNode().size() != 1) {
                throw new AssertionError("expected exactly one node-local model owner");
            }

            lease.close();
            lease = null;
            if (KAIModelResidencyManager.find(key).isPresent()) {
                throw new AssertionError("released lease must not remain as active owner");
            }

            // Reacquisition after release proves the lock is actually released.
            lease = KAIModelResidencyManager.tryAcquire(key, runtime)
                    .orElseThrow(() -> new AssertionError("lease was not reacquirable after release"));

            System.out.println("[KAI-MODEL-RESIDENCY-SELFTEST] PASS model=" + key.id()
                    + " owner=" + runtime.runtimeId());
        } finally {
            if (lease != null) lease.close();
            if (runtime != null) runtime.close();
            restore("kai.home", oldHome);
            restore("kai.instance.id", oldInstance);
            restore("kai.node.id", oldNode);
            restore("kai.cuda.memory.freeBytes.override", oldFreeOverride);
            restore("kai.cuda.memory.totalBytes.override", oldTotalOverride);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key); else System.setProperty(key, value);
    }
}
