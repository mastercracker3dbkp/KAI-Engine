package cl.mc3d.kai;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Process-held exclusive ownership lease for one node-local model resource.
 * Closing the lease releases the OS file lock immediately.
 *
 * <p>V6.43.0 also makes this lease the node-local source of truth for live
 * usage and eviction policy metadata. Counters are published to
 * {@code owner.properties} so sibling JVMs can make later resource-management
 * decisions without touching the model runtime itself.</p>
 */
public final class KAIModelLease implements AutoCloseable {
    private final KAIModelKey modelKey;
    private final KAINodeRuntime runtime;
    private final FileChannel channel;
    private final FileLock lock;
    private final long claimedAtEpochMs;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private volatile KAIModelResidencyState state = KAIModelResidencyState.RESERVED;
    private volatile KAIModelPlacementDecision placement;
    private volatile String localEndpointHost = "";
    private volatile int localEndpointPort = -1;
    private volatile String localEndpointProtocol = "";
    private volatile String localEndpointToken = "";
    private volatile boolean failoverRecovery;
    private volatile String recoveredFromInstanceId = "";
    private volatile String recoveredFromRuntimeId = "";
    private volatile String recoveredFromState = "";
    private volatile long recoveredAtEpochMs;

    private final AtomicInteger activeTasks = new AtomicInteger();
    private final AtomicInteger activeSessions = new AtomicInteger();
    private final AtomicInteger activeConsumers = new AtomicInteger();
    private final AtomicLong totalTasks = new AtomicLong();
    private final AtomicLong totalSessions = new AtomicLong();
    private final AtomicLong totalConsumers = new AtomicLong();
    private final AtomicLong lastUsedEpochMs;
    private volatile KAIModelRetentionMode retentionMode;
    private volatile boolean pinned;
    private volatile boolean evictable;
    private volatile int priority;

    KAIModelLease(KAIModelKey modelKey, KAINodeRuntime runtime, FileChannel channel,
            FileLock lock, long claimedAtEpochMs) {
        this.modelKey = modelKey;
        this.runtime = runtime;
        this.channel = channel;
        this.lock = lock;
        this.claimedAtEpochMs = claimedAtEpochMs;
        this.lastUsedEpochMs = new AtomicLong(claimedAtEpochMs);
        KAIModelResidencyPolicy.Decision policy = KAIModelResidencyPolicy.resolve(modelKey);
        this.retentionMode = policy.mode();
        this.pinned = policy.pinned();
        this.evictable = policy.evictable();
        this.priority = policy.priority();
    }

    public KAIModelKey modelKey() { return modelKey; }
    public KAINodeRuntime runtime() { return runtime; }
    public long claimedAtEpochMs() { return claimedAtEpochMs; }
    public KAIModelResidencyState state() { return state; }
    public boolean isOpen() { return !closed.get() && lock.isValid(); }
    public KAIModelPlacementDecision placement() { return placement; }
    public String localEndpointHost() { return localEndpointHost; }
    public int localEndpointPort() { return localEndpointPort; }
    public String localEndpointProtocol() { return localEndpointProtocol; }
    public String localEndpointToken() { return localEndpointToken; }
    public boolean failoverRecovery() { return failoverRecovery; }
    public String recoveredFromInstanceId() { return recoveredFromInstanceId; }
    public String recoveredFromRuntimeId() { return recoveredFromRuntimeId; }
    public String recoveredFromState() { return recoveredFromState; }
    public long recoveredAtEpochMs() { return recoveredAtEpochMs; }

    public int activeTasks() { return activeTasks.get(); }
    public int activeSessions() { return activeSessions.get(); }
    public int activeConsumers() { return activeConsumers.get(); }
    public long totalTasks() { return totalTasks.get(); }
    public long totalSessions() { return totalSessions.get(); }
    public long totalConsumers() { return totalConsumers.get(); }
    public long lastUsedEpochMs() { return lastUsedEpochMs.get(); }
    public KAIModelRetentionMode retentionMode() { return retentionMode; }
    public boolean retainOnHandleClose() { return retentionMode.retainOnHandleClose(); }
    public boolean pinned() { return pinned; }
    public boolean evictable() { return evictable; }
    public int priority() { return priority; }
    public boolean idle() { return activeTasks() == 0 && activeSessions() == 0 && activeConsumers() == 0; }
    public boolean canEvict() { return isOpen() && idle() && evictable && !pinned; }

    /** Local owner work which actively uses model weights. */
    public KAIModelUse beginTask() { return beginUse(1, 0, 0); }

    /** Long-lived logical session that must prevent eviction while active. */
    public KAIModelUse beginSession() { return beginUse(0, 1, 0); }

    /** Remote/proxy execution: counts both one task and one active consumer. */
    public KAIModelUse beginRemoteTask() { return beginUse(1, 0, 1); }

    /** Updates LRU activity without creating an active usage scope. */
    public void touch() {
        if (!isOpen()) return;
        lastUsedEpochMs.set(System.currentTimeMillis());
        KAIModelResidencyManager.refresh(this);
    }

    /**
     * Configures future eviction decisions. Pinned always wins over evictable.
     * V6.43.0 uses this metadata to gate real CPU/RAM eviction; busy or pinned leases remain protected.
     */
    public void configureEvictionPolicy(boolean pinned, boolean evictable, int priority) {
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        this.retentionMode = pinned ? KAIModelRetentionMode.PINNED : KAIModelRetentionMode.CACHED;
        this.pinned = pinned;
        this.evictable = evictable;
        this.priority = priority;
        KAIModelResidencyManager.refresh(this);
    }

    /** Applies the generic node-local policy resolved independently of model type. */
    public void configureResidencyPolicy(KAIModelResidencyPolicy.Decision decision) {
        if (decision == null) throw new IllegalArgumentException("residency policy is null");
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        this.retentionMode = decision.mode();
        this.pinned = decision.pinned();
        this.evictable = decision.evictable();
        this.priority = decision.priority();
        KAIModelResidencyManager.refresh(this);
    }

    /**
     * Runtime-only retention override used by adaptive memory admission.
     * It never upgrades a model to PINNED; it is intended to downgrade CACHED
     * to TRANSIENT when the node can execute the request but cannot safely cache
     * the model afterwards.
     */
    public void configurePressureRetention(KAIModelRetentionMode mode, String reason) {
        if (mode == null) throw new IllegalArgumentException("retention mode is null");
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        if (mode == KAIModelRetentionMode.PINNED && retentionMode != KAIModelRetentionMode.PINNED) {
            throw new IllegalArgumentException("pressure retention cannot promote to PINNED");
        }
        KAIModelRetentionMode previous = this.retentionMode;
        this.retentionMode = mode;
        this.pinned = mode == KAIModelRetentionMode.PINNED;
        if (mode == KAIModelRetentionMode.TRANSIENT) this.evictable = true;
        KAIModelResidencyManager.refresh(this);
        System.out.println("[KAI-MODEL-RETENTION] model=" + modelKey.id()
                + " stage=PRESSURE_OVERRIDE"
                + " previous=" + previous
                + " effective=" + mode
                + " reason=" + (reason == null ? "" : reason));
    }

    private KAIModelUse beginUse(int tasks, int sessions, int consumers) {
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        if (tasks > 0) { activeTasks.addAndGet(tasks); totalTasks.addAndGet(tasks); }
        if (sessions > 0) { activeSessions.addAndGet(sessions); totalSessions.addAndGet(sessions); }
        if (consumers > 0) { activeConsumers.addAndGet(consumers); totalConsumers.addAndGet(consumers); }
        lastUsedEpochMs.set(System.currentTimeMillis());
        KAIModelResidencyManager.refresh(this);
        return new KAIModelUse(this, tasks, sessions, consumers);
    }

    void endUse(int tasks, int sessions, int consumers) {
        if (tasks > 0) decrement(activeTasks, tasks);
        if (sessions > 0) decrement(activeSessions, sessions);
        if (consumers > 0) decrement(activeConsumers, consumers);
        lastUsedEpochMs.set(System.currentTimeMillis());
        // Cleanup authority is the in-memory counters + lease.lock. owner.properties
        // is descriptive only, so a transient Windows sharing violation must not
        // escape from KAIModelUse.close() or block a subsequent TRANSIENT eviction.
        if (isOpen()) KAIModelResidencyManager.refreshBestEffort(this, "END_USE_METADATA");
    }

    private static void decrement(AtomicInteger counter, int delta) {
        int value = counter.addAndGet(-delta);
        if (value < 0) counter.set(0);
    }

    /** Records that this lease replaced a stale/dead owner after the OS lock became available. */
    public void markFailoverRecovery(KAIModelResidency previous) {
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        this.failoverRecovery = previous != null;
        if (previous != null) {
            this.recoveredFromInstanceId = previous.ownerInstanceId();
            this.recoveredFromRuntimeId = previous.ownerRuntimeId();
            this.recoveredFromState = previous.state().name();
            this.recoveredAtEpochMs = System.currentTimeMillis();
        }
        KAIModelResidencyManager.refresh(this);
    }

    /** Publishes a loopback-only endpoint for consumers on the same physical node. */
    public void markLocalEndpoint(String host, int port, String protocol, String token) {
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        if (host == null || host.isBlank()) throw new IllegalArgumentException("endpoint host is blank");
        if (port <= 0 || port > 65535) throw new IllegalArgumentException("endpoint port invalid: " + port);
        this.localEndpointHost = host.trim();
        this.localEndpointPort = port;
        this.localEndpointProtocol = protocol == null ? "" : protocol.trim();
        this.localEndpointToken = token == null ? "" : token.trim();
        KAIModelResidencyManager.refresh(this);
    }

    public void clearLocalEndpoint() {
        if (!isOpen()) return;
        this.localEndpointHost = "";
        this.localEndpointPort = -1;
        this.localEndpointProtocol = "";
        this.localEndpointToken = "";
        KAIModelResidencyManager.refresh(this);
    }

    /** Selects node-local GPU/CPU placement and publishes it with the owner lease. */
    public void markPlacement(KAIModelPlacementDecision decision) {
        if (decision == null) throw new IllegalArgumentException("placement decision is null");
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        this.placement = decision;
        this.state = decision.gpu() ? KAIModelResidencyState.LOADING_GPU : KAIModelResidencyState.LOADING_CPU;
        touch();
    }

    /** Publishes an explicit residency lifecycle transition for this owned model. */
    public void markState(KAIModelResidencyState newState) {
        if (newState == null) throw new IllegalArgumentException("newState is null");
        if (!isOpen()) throw new IllegalStateException("model lease is closed: " + modelKey.id());
        this.state = newState;
        touch();
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        KAIModelResidencyManager.release(this);
        try { if (lock.isValid()) lock.release(); } catch (IOException ignored) { }
        try { channel.close(); } catch (IOException ignored) { }
    }
}
