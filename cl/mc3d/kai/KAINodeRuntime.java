package cl.mc3d.kai;

import java.lang.management.ManagementFactory;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * JVM-local lifecycle for KAI node presence.
 *
 * <p>One daemon heartbeat is registered per JVM. It is intentionally independent
 * from Ignite. Model ownership leases reuse this heartbeat lifecycle but model
 * loading/placement remains outside this class.</p>
 */
public final class KAINodeRuntime implements AutoCloseable {
    private static final Object LOCK = new Object();
    private static volatile KAINodeRuntime CURRENT;

    private final String instanceId;
    private final String runtimeId;
    private final long pid;
    private final long startedAtEpochMs;
    private final ScheduledExecutorService scheduler;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private KAINodeRuntime() {
        this.instanceId = KAIHome.getInstanceId();
        this.pid = ProcessHandle.current().pid();
        this.startedAtEpochMs = ManagementFactory.getRuntimeMXBean().getStartTime();
        this.runtimeId = KAINodeManager.newRuntimeId(instanceId, pid);
        this.scheduler = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "KAI-NodeHeartbeat-" + instanceId);
            t.setDaemon(true);
            return t;
        });
    }

    public static KAINodeRuntime start() {
        KAINodeRuntime current = CURRENT;
        if (current != null && !current.closed.get()) return current;
        synchronized (LOCK) {
            current = CURRENT;
            if (current != null && !current.closed.get()) return current;
            KAIHome.initialize();
            KAINodeManager.initializeNode();
            current = new KAINodeRuntime();
            current.heartbeat();
            long interval = KAINodeManager.heartbeatIntervalMs();
            current.scheduler.scheduleAtFixedRate(current::heartbeatSafely, interval, interval, TimeUnit.MILLISECONDS);
            KAINodeRuntime toClose = current;
            Runtime.getRuntime().addShutdownHook(new Thread(toClose::close, "KAI-NodeHeartbeat-Shutdown"));
            CURRENT = current;
            return current;
        }
    }

    public static KAINodeRuntime current() { return CURRENT; }

    public String instanceId() { return instanceId; }
    public String runtimeId() { return runtimeId; }
    public long pid() { return pid; }
    public KAINode node() { return KAINodeManager.currentNode(); }
    public List<KAINodeInstance> activeLocalInstances() { return KAINodeManager.listActiveInstances(); }
    public List<KAINodeInstance> otherActiveLocalInstances() { return KAINodeManager.listOtherActiveInstances(runtimeId); }
    public boolean hasOtherActiveLocalInstance() { return KAINodeManager.hasOtherActiveInstance(runtimeId); }

    private void heartbeatSafely() {
        try { heartbeat(); }
        catch (RuntimeException e) {
            System.err.println("[KAI-NODE] heartbeat warning: " + e.getMessage());
        }
    }

    private void heartbeat() {
        if (closed.get()) return;
        KAINodeManager.writeHeartbeat(instanceId, runtimeId, pid, startedAtEpochMs, System.currentTimeMillis());
        KAIModelResidencyManager.refreshOwnedLeases(runtimeId);
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        scheduler.shutdownNow();
        KAIModelResidencyManager.releaseOwnedLeases(runtimeId);
        KAINodeManager.removeHeartbeat(instanceId, runtimeId);
        synchronized (LOCK) {
            if (CURRENT == this) CURRENT = null;
        }
    }
}
