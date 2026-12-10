package cl.mc3d.kai;

import java.util.ArrayList;

/** Executes RAM eviction and hierarchical VRAM demotion/eviction against owner JVMs. */
public final class KAIModelEvictionExecutor {
    private KAIModelEvictionExecutor() { }

    public static KAIModelEvictionResult execute(KAIModelEvictionPlan plan) {
        if (plan == null) throw new IllegalArgumentException("eviction plan is null");
        if (!"RAM".equals(plan.resource()) && !"VRAM".equals(plan.resource()))
            throw new IllegalArgumentException("unsupported eviction resource: " + plan.resource());
        boolean vram = "VRAM".equals(plan.resource());
        ArrayList<String> evicted = new ArrayList<>(), demoted = new ArrayList<>(), rejected = new ArrayList<>();
        long released = 0L;
        for (KAIModelEvictionCandidate candidate : plan.candidates()) {
            if (released >= plan.bytesToFree()) break;
            String id = candidate.modelKey().id();
            KAIModelResidency current = KAIModelResidencyManager.find(candidate.modelKey()).orElse(null);
            boolean stateEligible = current != null && (vram
                    ? current.state() == KAIModelResidencyState.GPU_RESIDENT
                    : (current.state() == KAIModelResidencyState.CPU_RESIDENT
                    || current.state() == KAIModelResidencyState.GPU_RESIDENT));
            if (!stateEligible || !current.canEvict()) { rejected.add(id); continue; }

            System.out.println("[KAI-MODEL-EVICTION] resource=" + plan.resource()
                    + " model=" + id + " state=" + current.state()
                    + " releasableBytes=" + candidate.releasableBytes()
                    + " action=" + (vram ? "DEMOTE_OR_EVICT" : "FULL_EVICTION"));
            boolean accepted = false;
            if (vram) {
                // Prefer GPU -> CPU. CPU admission may evict older CPU models first.
                try {
                    KAIResourceManager.ensureHostRam(candidate.modelKey(), candidate.modelKey().size());
                    accepted = requestDemotion(current);
                    if (accepted && awaitState(candidate.modelKey(), KAIModelResidencyState.CPU_RESIDENT, false)) {
                        demoted.add(id); released = saturatingAdd(released, candidate.releasableBytes()); continue;
                    }
                } catch (RuntimeException ignored) { /* RAM cannot host demotion: fall through to full eviction. */ }
                current = KAIModelResidencyManager.find(candidate.modelKey()).orElse(current);
                accepted = requestEviction(current);
            } else {
                accepted = requestEviction(current);
            }
            if (!accepted || !awaitState(candidate.modelKey(), KAIModelResidencyState.EVICTED, true)) {
                rejected.add(id); continue;
            }
            evicted.add(id); released = saturatingAdd(released, candidate.releasableBytes());
        }
        return new KAIModelEvictionResult(plan.bytesToFree(), released, evicted, demoted, rejected);
    }

    private static boolean requestDemotion(KAIModelResidency owner) {
        KAINodeRuntime runtime = KAINodeRuntime.start();
        if (owner.ownerRuntimeId().equals(runtime.runtimeId())) return KAIModelRuntimeRegistry.demoteLocal(owner.modelKey().id());
        if (KAIStandaloneTestScope.active() || !owner.hasLocalEndpoint()) return false;
        if (KAILocalResourceProtocol.NAME.equals(owner.localEndpointProtocol())) return KAILocalResourceClient.requestGpuDemotion(owner);
        if (KAILocalModelProtocol.NAME.equals(owner.localEndpointProtocol())) return KAILocalModelClient.requestGpuDemotion(owner);
        return false;
    }

    private static boolean requestEviction(KAIModelResidency owner) {
        if (owner == null) return false;
        KAINodeRuntime runtime = KAINodeRuntime.start();
        if (owner.ownerRuntimeId().equals(runtime.runtimeId())) return KAIModelRuntimeRegistry.evictLocal(owner.modelKey().id());
        if (KAIStandaloneTestScope.active() || !owner.hasLocalEndpoint()) return false;
        if (KAILocalResourceProtocol.NAME.equals(owner.localEndpointProtocol())) return KAILocalResourceClient.requestEviction(owner);
        if (KAILocalModelProtocol.NAME.equals(owner.localEndpointProtocol())) return KAILocalModelClient.requestEviction(owner);
        return false;
    }

    private static boolean awaitState(KAIModelKey key, KAIModelResidencyState state, boolean allowNoOwner) {
        long timeoutMs = Math.max(500L, Long.getLong("kai.model.eviction.timeout.ms", 15_000L));
        long deadline = System.nanoTime() + timeoutMs * 1_000_000L;
        do {
            KAIModelResidency active = KAIModelResidencyManager.find(key).orElse(null);
            KAIModelResidency snap = KAIModelResidencyManager.findSnapshot(key).orElse(null);
            if (allowNoOwner && active == null) return true;
            if (active != null && active.state() == state) return true;
            if (snap != null && snap.state() == state) return true;
            try { Thread.sleep(25L); } catch (InterruptedException e) { Thread.currentThread().interrupt(); return false; }
        } while (System.nanoTime() < deadline);
        return false;
    }

    private static long saturatingAdd(long a, long b) {
        if (b <= 0L) return a;
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
