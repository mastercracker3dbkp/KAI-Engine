package cl.mc3d.kai;

import java.util.List;

/** Immutable node-local resource snapshot used by Grid admission diagnostics and predictive placement. */
public record KAINodeResourceSnapshot(
        long capturedAtEpochMs,
        boolean ramAvailable,
        long ramFreeBytes,
        long ramTotalBytes,
        long ramProtectedBytes,
        long ramModelBudgetBytes,
        long ramModelHeadroomBytes,
        boolean vramAvailable,
        long vramFreeBytes,
        long vramTotalBytes,
        String deviceName,
        int residentModels,
        int pinnedModels,
        int activeModels,
        int cachedModels,
        int reclaimableModels,
        long residentHostModelBytes,
        long pinnedHostModelBytes,
        long reclaimableHostModelBytes,
        long residentVramBytes,
        long reclaimableVramBytes) {

    public KAINodeResourceSnapshot {
        ramFreeBytes = Math.max(0L, ramFreeBytes);
        ramTotalBytes = Math.max(0L, ramTotalBytes);
        ramProtectedBytes = Math.max(0L, ramProtectedBytes);
        ramModelBudgetBytes = Math.max(0L, ramModelBudgetBytes);
        ramModelHeadroomBytes = Math.max(0L, ramModelHeadroomBytes);
        vramFreeBytes = Math.max(0L, vramFreeBytes);
        vramTotalBytes = Math.max(0L, vramTotalBytes);
        deviceName = deviceName == null ? "" : deviceName;
        residentModels = Math.max(0, residentModels);
        pinnedModels = Math.max(0, pinnedModels);
        activeModels = Math.max(0, activeModels);
        cachedModels = Math.max(0, cachedModels);
        reclaimableModels = Math.max(0, reclaimableModels);
        residentHostModelBytes = Math.max(0L, residentHostModelBytes);
        pinnedHostModelBytes = Math.max(0L, pinnedHostModelBytes);
        reclaimableHostModelBytes = Math.max(0L, reclaimableHostModelBytes);
        residentVramBytes = Math.max(0L, residentVramBytes);
        reclaimableVramBytes = Math.max(0L, reclaimableVramBytes);
    }

    public static KAINodeResourceSnapshot capture(int deviceOrdinal) {
        KAIRamInfo ram = KAIRamInfo.query();
        KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forRam(ram);
        KAIVramInfo vram = KAIVramInfo.query(deviceOrdinal);
        List<KAIModelResidency> models;
        try { models = KAIModelResidencyManager.listOwnedByNode(); }
        catch (Throwable ignored) { models = java.util.List.of(); }
        long host = 0L, pinnedHost = 0L, reclaimableHost = 0L;
        long residentVram = 0L, reclaimableVram = 0L;
        int pinned = 0, active = 0, cached = 0, reclaimable = 0;
        for (KAIModelResidency r : models) {
            if (r == null) continue;
            long modelBytes = Math.max(0L, r.modelKey().size());
            host = saturatingAdd(host, modelBytes);
            if (!r.idle()) active++;
            if (r.retentionMode() == KAIModelRetentionMode.CACHED) cached++;
            if (r.pinned()) {
                pinned++;
                pinnedHost = saturatingAdd(pinnedHost, modelBytes);
            }
            boolean gpuResident = r.placement() == KAIModelPlacement.GPU
                    || r.state() == KAIModelResidencyState.GPU_RESIDENT;
            long vramBytes = gpuResident ? Math.max(0L, r.requiredVramBytes()) : 0L;
            residentVram = saturatingAdd(residentVram, vramBytes);
            if (r.canEvict()) {
                reclaimable++;
                reclaimableHost = saturatingAdd(reclaimableHost, modelBytes);
                reclaimableVram = saturatingAdd(reclaimableVram, vramBytes);
            }
        }
        long headroom = ram.available()
                ? Math.max(0L, ram.freeBytes() - policy.protectedFreeBytes()) : 0L;
        return new KAINodeResourceSnapshot(System.currentTimeMillis(),
                ram.available(), ram.freeBytes(), ram.totalBytes(),
                policy.protectedFreeBytes(), policy.modelBudgetBytes(), headroom,
                vram.available(), vram.freeBytes(), vram.totalBytes(), vram.deviceName(),
                models.size(), pinned, active, cached, reclaimable,
                host, pinnedHost, reclaimableHost, residentVram, reclaimableVram);
    }

    /** RAM that can be made available without violating the protected node reserve. */
    public long effectiveRamHeadroomBytes() {
        return saturatingAdd(ramModelHeadroomBytes, reclaimableHostModelBytes);
    }

    /** VRAM currently free plus idle evictable/demotable model residency. */
    public long effectiveVramHeadroomBytes() {
        return saturatingAdd(vramFreeBytes, reclaimableVramBytes);
    }

    public String compact() {
        return "ramFree=" + ramFreeBytes + " ramTotal=" + ramTotalBytes
                + " ramProtected=" + ramProtectedBytes + " ramModelBudget=" + ramModelBudgetBytes
                + " ramHeadroom=" + ramModelHeadroomBytes + " ramEffectiveHeadroom=" + effectiveRamHeadroomBytes()
                + " vramFree=" + vramFreeBytes + " vramTotal=" + vramTotalBytes
                + " vramEffectiveHeadroom=" + effectiveVramHeadroomBytes()
                + " residentModels=" + residentModels + " pinnedModels=" + pinnedModels
                + " activeModels=" + activeModels + " reclaimableModels=" + reclaimableModels;
    }

    private static long saturatingAdd(long a, long b) {
        a = Math.max(0L, a); b = Math.max(0L, b);
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
