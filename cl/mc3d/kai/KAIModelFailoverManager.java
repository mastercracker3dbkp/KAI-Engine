package cl.mc3d.kai;

import java.util.Optional;

/**
 * Node-local model failover coordinator.
 *
 * <p>The filesystem lease remains authoritative. This class never steals a
 * lease held by a live JVM. A takeover is possible only after the previous
 * process has disappeared and the operating system has released its lock.</p>
 */
public final class KAIModelFailoverManager {
    private KAIModelFailoverManager() { }

    /**
     * Attempts to become the new owner only when no live owner is visible.
     * A stale owner snapshot is retained as recovery metadata on the new lease.
     */
    public static Optional<KAIModelLease> tryTakeover(KAIModelKey key, KAINodeRuntime runtime) {
        if (key == null) throw new IllegalArgumentException("model key is null");
        if (runtime == null) throw new IllegalArgumentException("runtime is null");
        Optional<KAIModelResidency> live = KAIModelResidencyManager.find(key);
        if (live.isPresent() && !live.get().ownedBy(runtime)) return Optional.empty();

        KAIModelResidency previous = KAIModelResidencyManager.findSnapshot(key).orElse(null);
        Optional<KAIModelLease> acquired = KAIModelResidencyManager.tryAcquire(key, runtime);
        if (acquired.isEmpty()) return Optional.empty();
        KAIModelLease lease = acquired.get();
        if (previous != null && !previous.ownerRuntimeId().equals(runtime.runtimeId())) {
            lease.markFailoverRecovery(previous);
        }
        return Optional.of(lease);
    }

    /** Waits for whichever JVM won recovery to publish a resident, delegated endpoint. */
    public static Optional<KAIModelResidency> awaitReadyOwner(KAIModelKey key, long timeoutMs) {
        long deadline = System.nanoTime() + Math.max(1L, timeoutMs) * 1_000_000L;
        long sleepMs = Math.max(25L, Long.getLong("kai.model.failover.poll.ms", 200L));
        do {
            Optional<KAIModelResidency> current = KAIModelResidencyManager.find(key);
            if (current.isPresent()) {
                KAIModelResidency r = current.get();
                if ((r.state() == KAIModelResidencyState.GPU_RESIDENT
                        || r.state() == KAIModelResidencyState.CPU_RESIDENT)
                        && r.hasLocalEndpoint()) {
                    return current;
                }
            }
            try { Thread.sleep(sleepMs); }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return Optional.empty();
            }
        } while (System.nanoTime() < deadline);
        return Optional.empty();
    }

    public static long recoveryWaitTimeoutMs() {
        return Math.max(5_000L, Long.getLong("kai.model.failover.wait.ms", 180_000L));
    }
}
