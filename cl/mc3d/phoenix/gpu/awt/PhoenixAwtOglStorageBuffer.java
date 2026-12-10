package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuBuffer;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

/** Physical GL_SHADER_STORAGE_BUFFER owned by the java.desktop bridge. */
final class PhoenixAwtOglStorageBuffer implements PhoenixGpuBuffer {
    private final long id;
    private final long nativeHandle;
    private final long sizeBytes;
    private final long physicalBytes;
    private final PhoenixGpuBufferUsage usage;
    private final String name;
    private volatile boolean released;

    PhoenixAwtOglStorageBuffer(long id, long nativeHandle, long sizeBytes,
                               long physicalBytes, PhoenixGpuBufferUsage usage,
                               String name) {
        if (id <= 0 || nativeHandle == 0 || sizeBytes < 0 || physicalBytes < sizeBytes) {
            throw new IllegalArgumentException("invalid storage buffer");
        }
        this.id = id;
        this.nativeHandle = nativeHandle;
        this.sizeBytes = sizeBytes;
        this.physicalBytes = physicalBytes;
        this.usage = usage;
        this.name = name != null ? name : "ssbo-" + id;
    }
    @Override public long id() { return id; }
    long nativeHandle() { ensureAlive(); return nativeHandle; }
    @Override public long sizeBytes() { return sizeBytes; }
    long physicalBytes() { return physicalBytes; }
    @Override public PhoenixGpuBufferUsage usage() { return usage; }
    @Override public String name() { return name; }
    @Override public boolean isReleased() { return released; }
    void markReleased() { released = true; }
    void ensureAlive() { if (released) throw new IllegalStateException("GPU storage buffer already released: " + name); }
}
