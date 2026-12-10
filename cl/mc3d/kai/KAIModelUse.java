package cl.mc3d.kai;

import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Scoped usage registration for a node-local model residency.
 * Closing the handle decrements the counters published by the owner lease.
 */
public final class KAIModelUse implements AutoCloseable {
    private final KAIModelLease lease;
    private final int tasks;
    private final int sessions;
    private final int consumers;
    private final long startedAtEpochMs;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    KAIModelUse(KAIModelLease lease, int tasks, int sessions, int consumers) {
        this.lease = lease;
        this.tasks = tasks;
        this.sessions = sessions;
        this.consumers = consumers;
        this.startedAtEpochMs = System.currentTimeMillis();
    }

    public KAIModelKey modelKey() { return lease.modelKey(); }
    public long startedAtEpochMs() { return startedAtEpochMs; }
    public boolean closed() { return closed.get(); }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        lease.endUse(tasks, sessions, consumers);
    }
}
