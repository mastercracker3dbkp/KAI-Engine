package cl.mc3d.kai;

import java.lang.management.ManagementFactory;

/** Physical RAM snapshot used by CPU model admission/eviction. */
public record KAIRamInfo(boolean available, long freeBytes, long totalBytes, String reason) {
    public KAIRamInfo {
        freeBytes = Math.max(0L, freeBytes);
        totalBytes = Math.max(0L, totalBytes);
        reason = reason == null ? "" : reason;
    }

    public static KAIRamInfo query() {
        String freeOverride = System.getProperty("kai.ram.freeBytes.override");
        String totalOverride = System.getProperty("kai.ram.totalBytes.override");
        if (freeOverride != null || totalOverride != null) {
            long free = parse(freeOverride, 0L);
            long total = parse(totalOverride, Math.max(0L, free));
            return new KAIRamInfo(true, free, total, "OVERRIDE");
        }
        try {
            java.lang.management.OperatingSystemMXBean base = ManagementFactory.getOperatingSystemMXBean();
            if (base instanceof com.sun.management.OperatingSystemMXBean os) {
                return new KAIRamInfo(true, os.getFreeMemorySize(), os.getTotalMemorySize(), "MXBEAN");
            }
            return new KAIRamInfo(false, 0L, 0L, "PHYSICAL_RAM_API_UNAVAILABLE");
        } catch (Throwable t) {
            Throwable root = t;
            while (root.getCause() != null) root = root.getCause();
            return new KAIRamInfo(false, 0L, 0L, root.toString());
        }
    }

    private static long parse(String text, long fallback) {
        if (text == null || text.isBlank()) return fallback;
        try { return Math.max(0L, Long.parseLong(text.trim())); }
        catch (RuntimeException e) { return fallback; }
    }
}
