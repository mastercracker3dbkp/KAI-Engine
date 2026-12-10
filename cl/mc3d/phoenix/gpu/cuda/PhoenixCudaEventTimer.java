package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * V6.32.0 lightweight CUDA Driver event pair for measuring work on the
 * default stream. It uses only Java 25 FFM and the system NVIDIA driver.
 */
public final class PhoenixCudaEventTimer implements AutoCloseable {
    private final PhoenixCudaDriver cuda;
    private final MemorySegment start;
    private final MemorySegment end;
    private boolean started;
    private boolean stopped;
    private boolean closed;

    PhoenixCudaEventTimer(PhoenixCudaDriver cuda) {
        this.cuda = cuda;
        try (Arena call = Arena.ofConfined()) {
            MemorySegment out = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuEventCreate.invokeExact(out, 0), "cuEventCreate(start)");
            start = out.get(ValueLayout.ADDRESS, 0);
            PhoenixCudaDriver.check((int) cuda.cuEventCreate.invokeExact(out, 0), "cuEventCreate(end)");
            end = out.get(ValueLayout.ADDRESS, 0);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public void recordStart() {
        ensureOpen();
        try {
            PhoenixCudaDriver.check((int) cuda.cuEventRecord.invokeExact(start, MemorySegment.NULL), "cuEventRecord(start)");
            started = true;
            stopped = false;
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public void recordStop() {
        ensureOpen();
        if (!started) throw new IllegalStateException("CUDA event timer was not started");
        try {
            PhoenixCudaDriver.check((int) cuda.cuEventRecord.invokeExact(end, MemorySegment.NULL), "cuEventRecord(end)");
            stopped = true;
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** Synchronizes only the end event and returns device timeline milliseconds. */
    public float synchronizeAndElapsedMillis() {
        ensureOpen();
        if (!started || !stopped) throw new IllegalStateException("CUDA event timer is incomplete");
        try (Arena call = Arena.ofConfined()) {
            PhoenixCudaDriver.check((int) cuda.cuEventSynchronize.invokeExact(end), "cuEventSynchronize(end)");
            MemorySegment out = call.allocate(ValueLayout.JAVA_FLOAT);
            PhoenixCudaDriver.check((int) cuda.cuEventElapsedTime.invokeExact(out, start, end), "cuEventElapsedTime");
            return out.get(ValueLayout.JAVA_FLOAT, 0);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    private void ensureOpen() { if (closed) throw new IllegalStateException("CUDA event timer is closed"); }
    private static RuntimeException propagate(Throwable t) { return t instanceof RuntimeException r ? r : new IllegalStateException(t); }

    @Override public void close() {
        if (closed) return;
        closed = true;
        Throwable first = null;
        try { PhoenixCudaDriver.check((int) cuda.cuEventDestroy.invokeExact(start), "cuEventDestroy(start)"); }
        catch (Throwable t) { first = t; }
        try { PhoenixCudaDriver.check((int) cuda.cuEventDestroy.invokeExact(end), "cuEventDestroy(end)"); }
        catch (Throwable t) { if (first == null) first = t; }
        if (first != null) throw propagate(first);
    }
}
