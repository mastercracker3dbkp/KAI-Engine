package cl.mc3d.kai;

import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/** JVM-local lifecycle hooks for heavy runtimes owned by node-local model leases. */
public final class KAIModelRuntimeRegistry {
    public static final String CONTROL_EVICT_CPU = "kai.control.evict-cpu"; // compatibility
    public static final String CONTROL_EVICT_ANY = "kai.control.evict";
    public static final String CONTROL_DEMOTE_GPU_TO_CPU = "kai.control.demote-gpu-to-cpu";

    @FunctionalInterface public interface Evictor { void evict() throws Exception; }
    @FunctionalInterface public interface Demoter { void demoteToCpu() throws Exception; }

    private static final ConcurrentHashMap<String, Entry> ENTRIES = new ConcurrentHashMap<>();
    private KAIModelRuntimeRegistry() { }

    public static Registration register(KAIModelLease lease, Evictor evictor) {
        return register(lease, evictor, null);
    }
    public static Registration register(KAIModelLease lease, Evictor evictor, Demoter demoter) {
        Objects.requireNonNull(lease, "lease"); Objects.requireNonNull(evictor, "evictor");
        if (!lease.isOpen()) throw new IllegalStateException("model lease is closed: " + lease.modelKey().id());
        Entry entry = new Entry(lease, evictor, demoter);
        Entry previous = ENTRIES.put(lease.modelKey().id(), entry);
        if (previous != null && previous.lease != lease) {
            ENTRIES.put(lease.modelKey().id(), previous);
            throw new IllegalStateException("another local runtime is already registered for " + lease.modelKey().id());
        }
        return new Registration(lease.modelKey().id(), entry);
    }

    public static boolean registered(String modelId) {
        Entry e = modelId == null ? null : ENTRIES.get(modelId); return e != null && e.lease.isOpen();
    }
    public static boolean supportsDemotion(String modelId) {
        Entry e = modelId == null ? null : ENTRIES.get(modelId); return e != null && e.lease.isOpen() && e.demoter != null;
    }

    /** Demotes an idle GPU owner to CPU while preserving the lease and local endpoint. */
    public static boolean demoteLocal(String modelId) {
        Entry entry = modelId == null ? null : ENTRIES.get(modelId);
        if (entry == null || entry.demoter == null) return false;
        synchronized (entry) {
            if (entry.transitionStarted.get()) return false;
            KAIModelLease lease = entry.lease;
            if (!lease.isOpen() || (lease.state() != KAIModelResidencyState.GPU_RESIDENT
                    && lease.state() != KAIModelResidencyState.DEMOTING_GPU_TO_CPU) || !lease.canEvict()) return false;
            if (!entry.transitionStarted.compareAndSet(false, true)) return false;
            try {
                if (lease.state() != KAIModelResidencyState.DEMOTING_GPU_TO_CPU)
                    lease.markState(KAIModelResidencyState.DEMOTING_GPU_TO_CPU);
                entry.demoter.demoteToCpu();
                KAIModelPlacementDecision cpu = KAIModelPlacementPolicy.cpuFallback(lease.modelKey(),
                        lease.placement() == null ? 0 : lease.placement().deviceOrdinal(), "GPU_DEMOTED_TO_CPU");
                lease.markPlacement(cpu);
                lease.markState(KAIModelResidencyState.CPU_RESIDENT);
                KAIModelResidencyManager.recordDemotion(lease, "VRAM_PRESSURE");
                entry.transitionStarted.set(false);
                return true;
            } catch (Throwable failure) {
                if (lease.isOpen()) try { lease.markState(KAIModelResidencyState.FAILED); } catch (Throwable ignored) { }
                entry.transitionStarted.set(false);
                throw failure instanceof RuntimeException r ? r : new IllegalStateException("Cannot demote local model " + modelId, failure);
            }
        }
    }

    /**
     * Aborts a local owner that has remained in LOADING_CPU/LOADING_GPU for too
     * long without any active task/session/consumer. This is deliberately
     * separate from normal eviction so a healthy model load cannot be evicted
     * merely because it has not reached RESIDENT yet.
     */
    public static boolean evictStaleLoadingLocal(String modelId) {
        Entry entry = modelId == null ? null : ENTRIES.get(modelId);
        if (entry == null) return false;
        synchronized (entry) {
            if (entry.transitionStarted.get()) return false;
            KAIModelLease lease = entry.lease;
            if (!lease.isOpen()) return false;
            KAIModelResidencyState prior = lease.state();
            if (prior != KAIModelResidencyState.LOADING_CPU
                    && prior != KAIModelResidencyState.LOADING_GPU) return false;
            if (!lease.canEvict()) return false;
            long staleMs = Math.max(5_000L, Long.getLong("kai.model.loading.stale.ms", 120_000L));
            long ageMs = Math.max(0L, System.currentTimeMillis() - lease.lastUsedEpochMs());
            if (ageMs < staleMs) return false;
            if (!entry.transitionStarted.compareAndSet(false, true)) return false;
            try {
                System.out.println("[KAI-MODEL-RECOVERY] model=" + modelId
                        + " stage=STALE_LOADING_EVICT_BEGIN state=" + prior
                        + " ageMs=" + ageMs + " thresholdMs=" + staleMs);
                lease.markState(KAIModelResidencyState.EVICTING);
                entry.evictor.evict();
                if (lease.isOpen()) {
                    lease.markState(KAIModelResidencyState.EVICTED);
                    KAIModelResidencyManager.recordEviction(lease, "STALE_LOADING_OWNER");
                    lease.close();
                }
                ENTRIES.remove(modelId, entry);
                System.out.println("[KAI-MODEL-RECOVERY] model=" + modelId
                        + " stage=STALE_LOADING_EVICT_COMPLETE");
                return true;
            } catch (Throwable failure) {
                if (lease.isOpen()) try { lease.markState(KAIModelResidencyState.FAILED); } catch (Throwable ignored) { }
                entry.transitionStarted.set(false);
                throw failure instanceof RuntimeException r ? r
                        : new IllegalStateException("Cannot recover stale loading model " + modelId, failure);
            }
        }
    }

    /** Fully unloads an idle CPU or GPU owner and releases its lease. */
    public static boolean evictLocal(String modelId) {
        Entry entry = modelId == null ? null : ENTRIES.get(modelId); if (entry == null) return false;
        synchronized (entry) {
            if (entry.transitionStarted.get()) return false;
            KAIModelLease lease = entry.lease; KAIModelResidencyState prior = lease.state();
            if (!lease.isOpen() || !(prior == KAIModelResidencyState.CPU_RESIDENT || prior == KAIModelResidencyState.GPU_RESIDENT
                    || prior == KAIModelResidencyState.EVICTING) || !lease.canEvict()) return false;
            if (!entry.transitionStarted.compareAndSet(false, true)) return false;
            try {
                if (lease.state() != KAIModelResidencyState.EVICTING) lease.markState(KAIModelResidencyState.EVICTING);
                entry.evictor.evict();
                if (lease.isOpen()) {
                    lease.markState(KAIModelResidencyState.EVICTED);
                    KAIModelResidencyManager.recordEviction(lease, prior == KAIModelResidencyState.GPU_RESIDENT ? "GPU_VRAM" : "CPU_RAM");
                    lease.close();
                }
                ENTRIES.remove(modelId, entry); return true;
            } catch (Throwable failure) {
                if (lease.isOpen()) try { lease.markState(KAIModelResidencyState.FAILED); } catch (Throwable ignored) { }
                entry.transitionStarted.set(false);
                throw failure instanceof RuntimeException r ? r : new IllegalStateException("Cannot evict local model runtime " + modelId, failure);
            }
        }
    }

    static void unregister(String modelId, Entry expected) { if (modelId != null && expected != null) ENTRIES.remove(modelId, expected); }
    private static final class Entry {
        final KAIModelLease lease; final Evictor evictor; final Demoter demoter; final AtomicBoolean transitionStarted=new AtomicBoolean(false);
        Entry(KAIModelLease l,Evictor e,Demoter d){lease=l;evictor=e;demoter=d;}
    }
    public static final class Registration implements AutoCloseable {
        private final String modelId; private final Entry entry; private final AtomicBoolean closed=new AtomicBoolean(false);
        private Registration(String m,Entry e){modelId=m;entry=e;}
        @Override public void close(){if(closed.compareAndSet(false,true)) unregister(modelId,entry);}
    }
}
