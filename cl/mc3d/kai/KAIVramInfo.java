package cl.mc3d.kai;

import java.lang.reflect.Method;

/** JDK-21-safe facade over the Java-25 CUDA Driver memory probe. */
public record KAIVramInfo(boolean available, long freeBytes, long totalBytes,
        String deviceName, String reason) {

    public KAIVramInfo {
        freeBytes = Math.max(0L, freeBytes);
        totalBytes = Math.max(0L, totalBytes);
        deviceName = deviceName == null ? "" : deviceName;
        reason = reason == null ? "" : reason;
    }

    public static KAIVramInfo query(int deviceOrdinal) {
        String freeOverride = System.getProperty("kai.cuda.memory.freeBytes.override");
        String totalOverride = System.getProperty("kai.cuda.memory.totalBytes.override");
        if (freeOverride != null || totalOverride != null) {
            long free = parseLong(freeOverride, 0L);
            long total = parseLong(totalOverride, Math.max(free, 0L));
            return new KAIVramInfo(true, free, total,
                    System.getProperty("kai.cuda.memory.deviceName.override", "TEST-CUDA"), "OVERRIDE");
        }
        try {
            Class<?> type = Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaMemoryInfo");
            Method query = type.getMethod("query", int.class);
            Object snapshot = query.invoke(null, deviceOrdinal);
            Method available = snapshot.getClass().getMethod("available");
            Method freeBytes = snapshot.getClass().getMethod("freeBytes");
            Method totalBytes = snapshot.getClass().getMethod("totalBytes");
            Method deviceName = snapshot.getClass().getMethod("deviceName");
            Method reason = snapshot.getClass().getMethod("reason");
            return new KAIVramInfo((Boolean) available.invoke(snapshot),
                    (Long) freeBytes.invoke(snapshot), (Long) totalBytes.invoke(snapshot),
                    (String) deviceName.invoke(snapshot), (String) reason.invoke(snapshot));
        } catch (Throwable failure) {
            Throwable root = failure;
            while (root.getCause() != null) root = root.getCause();
            return new KAIVramInfo(false, 0L, 0L, "", root.toString());
        }
    }

    private static long parseLong(String text, long defaultValue) {
        if (text == null || text.isBlank()) return defaultValue;
        try { return Long.parseLong(text.trim()); }
        catch (RuntimeException e) { return defaultValue; }
    }
}
