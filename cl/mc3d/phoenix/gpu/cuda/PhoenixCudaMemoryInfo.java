package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** Direct CUDA Driver VRAM snapshot for one device ordinal. */
public final class PhoenixCudaMemoryInfo {
    private PhoenixCudaMemoryInfo() { }

    public static Snapshot query(int deviceOrdinal) {
        if (deviceOrdinal < 0) return new Snapshot(false, deviceOrdinal, "", 0L, 0L, "INVALID_DEVICE");
        try (PhoenixCudaDriver driver = PhoenixCudaDriver.open(); Arena arena = Arena.ofConfined()) {
            PhoenixCudaDriver.check((int) driver.cuInit.invokeExact(0), "cuInit");
            MemorySegment deviceOut = arena.allocate(ValueLayout.JAVA_INT);
            PhoenixCudaDriver.check((int) driver.cuDeviceGet.invokeExact(deviceOut, deviceOrdinal), "cuDeviceGet");
            int device = deviceOut.get(ValueLayout.JAVA_INT, 0);

            MemorySegment name = arena.allocate(256);
            PhoenixCudaDriver.check((int) driver.cuDeviceGetName.invokeExact(name, 256, device), "cuDeviceGetName");
            String deviceName = name.getString(0);

            MemorySegment ctxOut = arena.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) driver.cuCtxCreate.invokeExact(ctxOut, 0, device), "cuCtxCreate");
            MemorySegment ctx = ctxOut.get(ValueLayout.ADDRESS, 0);
            try {
                MemorySegment freeOut = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment totalOut = arena.allocate(ValueLayout.JAVA_LONG);
                PhoenixCudaDriver.check((int) driver.cuMemGetInfo.invokeExact(freeOut, totalOut), "cuMemGetInfo");
                long free = freeOut.get(ValueLayout.JAVA_LONG, 0);
                long total = totalOut.get(ValueLayout.JAVA_LONG, 0);
                return new Snapshot(true, deviceOrdinal, deviceName, free, total, "CUDA_DRIVER");
            } finally {
                try { PhoenixCudaDriver.check((int) driver.cuCtxDestroy.invokeExact(ctx), "cuCtxDestroy"); } catch (Throwable ignored) { }
            }
        } catch (Throwable failure) {
            Throwable root = failure;
            while (root.getCause() != null) root = root.getCause();
            return new Snapshot(false, deviceOrdinal, "", 0L, 0L, root.toString());
        }
    }

    public record Snapshot(boolean available, int deviceOrdinal, String deviceName,
            long freeBytes, long totalBytes, String reason) { }
}
