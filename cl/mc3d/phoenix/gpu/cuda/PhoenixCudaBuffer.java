package cl.mc3d.phoenix.gpu.cuda;

/** Persistent CUDA VRAM allocation. */
public final class PhoenixCudaBuffer implements AutoCloseable {
    private final PhoenixCudaF32MatVec owner;
    private final long bytes;
    private final boolean owned;
    private long deviceAddress;

    PhoenixCudaBuffer(PhoenixCudaF32MatVec owner, long deviceAddress, long bytes) {
        this(owner, deviceAddress, bytes, true);
    }

    PhoenixCudaBuffer(PhoenixCudaF32MatVec owner, long deviceAddress, long bytes, boolean owned) {
        this.owner = owner;
        this.deviceAddress = deviceAddress;
        this.bytes = bytes;
        this.owned = owned;
    }

    long address() {
        if (deviceAddress == 0L) throw new IllegalStateException("CUDA buffer is closed");
        return deviceAddress;
    }

    public long byteSize() { return bytes; }
    /** Read-only CUDA device address for certified zero-copy handoffs across Phoenix/KAI runtimes. */
    public long deviceAddress() { return address(); }
    public boolean resident() { return deviceAddress != 0L; }

    @Override
    public synchronized void close() {
        if (deviceAddress != 0L) {
            long address = deviceAddress;
            deviceAddress = 0L;
            if (owned) owner.free(address);
        }
    }
}
