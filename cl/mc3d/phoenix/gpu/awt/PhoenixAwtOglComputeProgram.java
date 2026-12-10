package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuProgram;
import cl.mc3d.phoenix.gpu.PhoenixGpuProgramType;

/** Compute program physically compiled by the java.desktop OpenGL bridge. */
final class PhoenixAwtOglComputeProgram implements PhoenixGpuProgram {
    private final long id;
    private final long nativeHandle;
    private final String name;
    private final String buildLog;
    private volatile boolean released;

    PhoenixAwtOglComputeProgram(long id, long nativeHandle, String name, String buildLog) {
        this.id = id;
        this.nativeHandle = nativeHandle;
        this.name = name != null ? name : "compute-" + id;
        this.buildLog = buildLog != null ? buildLog : "";
    }
    @Override public long id() { return id; }
    long nativeHandle() { ensureAlive(); return nativeHandle; }
    @Override public String name() { return name; }
    @Override public PhoenixGpuProgramType type() { return PhoenixGpuProgramType.COMPUTE; }
    @Override public boolean isValid() { return nativeHandle != 0L && !released; }
    @Override public String buildLog() { return buildLog; }
    @Override public boolean isReleased() { return released; }
    void markReleased() { released = true; }
    void ensureAlive() { if (released) throw new IllegalStateException("GPU program already released: " + name); }
}
