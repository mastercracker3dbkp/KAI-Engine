package cl.mc3d.kai;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Deterministic node-local RAM/VRAM pressure candidate selection. */
public final class KAIModelEvictionPolicy {
    private KAIModelEvictionPolicy() { }

    public static KAIModelEvictionPlan planForRam(long bytesToFree, KAIModelKey requiredModel) {
        return plan(bytesToFree, requiredModel, KAIModelResidencyManager.listOwnedByNode(), false);
    }

    static KAIModelEvictionPlan planForRam(long bytesToFree, KAIModelKey requiredModel,
            List<KAIModelResidency> residencies) {
        return plan(bytesToFree, requiredModel, residencies, false);
    }

    public static KAIModelEvictionPlan planForVram(long bytesToFree, KAIModelKey requiredModel) {
        return plan(bytesToFree, requiredModel, KAIModelResidencyManager.listOwnedByNode(), true);
    }

    static KAIModelEvictionPlan planForVram(long bytesToFree, KAIModelKey requiredModel,
            List<KAIModelResidency> residencies) {
        return plan(bytesToFree, requiredModel, residencies, true);
    }

    private static KAIModelEvictionPlan plan(long bytesToFree, KAIModelKey requiredModel,
            List<KAIModelResidency> residencies, boolean vram) {
        if (bytesToFree < 0) throw new IllegalArgumentException("bytesToFree must be >= 0");
        String resource = vram ? "VRAM" : "RAM";
        String requiredId = requiredModel == null ? "" : requiredModel.id();
        if (bytesToFree == 0L) return new KAIModelEvictionPlan(resource, 0L, requiredId, List.of(), 0L, 0);

        List<KAIModelResidency> eligible = new ArrayList<>();
        if (residencies != null) for (KAIModelResidency r : residencies) {
            if (r == null) continue;
            if (!requiredId.isEmpty() && requiredId.equals(r.modelKey().id())) continue;
            if (vram) {
                if (r.state() != KAIModelResidencyState.GPU_RESIDENT) continue;
            } else {
                // A GPU resident model can still keep its GGUF/checkpoint mmap
                // and page-in resident in host RAM. RAM pressure therefore
                // considers both CPU and GPU residents for full eviction.
                if (r.state() != KAIModelResidencyState.CPU_RESIDENT
                        && r.state() != KAIModelResidencyState.GPU_RESIDENT) continue;
            }
            if (!r.canEvict()) continue;
            if ((vram ? estimatedVramBytes(r) : estimatedRamBytes(r)) <= 0L) continue;
            eligible.add(r);
        }

        Comparator<KAIModelResidency> order = Comparator
                .comparingInt(KAIModelResidency::priority)
                .thenComparingLong(KAIModelResidency::lastUsedEpochMs)
                .thenComparing(Comparator.comparingLong(vram ? KAIModelEvictionPolicy::estimatedVramBytes
                        : KAIModelEvictionPolicy::estimatedRamBytes).reversed())
                .thenComparing(r -> r.modelKey().id());
        eligible.sort(order);

        List<KAIModelEvictionCandidate> selected = new ArrayList<>();
        long total = 0L; int rank = 1;
        for (KAIModelResidency r : eligible) {
            if (total >= bytesToFree) break;
            long bytes = vram ? estimatedVramBytes(r) : estimatedRamBytes(r);
            selected.add(new KAIModelEvictionCandidate(r, bytes, rank++));
            total = saturatingAdd(total, bytes);
        }
        return new KAIModelEvictionPlan(resource, bytesToFree, requiredId, selected, total, eligible.size());
    }

    public static long estimatedRamBytes(KAIModelResidency r) {
        return r == null ? 0L : Math.max(0L, r.modelKey().size());
    }

    /** Conservative reclaim estimate: immutable model weights, never the safety reserve. */
    public static long estimatedVramBytes(KAIModelResidency r) {
        if (r == null) return 0L;
        long weights = Math.max(0L, r.modelKey().size());
        if (weights > 0L) return weights;
        return Math.max(0L, r.requiredVramBytes());
    }

    private static long saturatingAdd(long a, long b) {
        if (b <= 0L) return a;
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
