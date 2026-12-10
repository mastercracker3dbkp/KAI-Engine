package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuBuffer;
import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import cl.mc3d.phoenix.gpu.PhoenixGpuInfo;
import cl.mc3d.phoenix.gpu.PhoenixGpuProgram;

import java.nio.ByteBuffer;

/**
 * Minimal PhoenixGpuCompute adapter for KAI's CUDA-direct/CPU-fallback runtime.
 *
 * <p>The current inference engines still accept PhoenixGpuCompute as a
 * compatibility boundary. CUDA execution does not pass through this object:
 * the KAICuda* runtimes own the CUDA driver/device path directly. Therefore
 * this adapter intentionally advertises no general graphics-compute support
 * and provides synchronization/lifecycle as no-ops for the CPU fallback.</p>
 *
 * <p>No AWT, Java2D or OpenGL context is created or required.</p>
 */
public final class KAICpuFallbackCompute implements PhoenixGpuCompute {

    private static final PhoenixGpuInfo INFO = new PhoenixGpuInfo(
            "KAI",
            "CUDA-direct / CPU fallback compatibility adapter",
            "1",
            "n/a",
            0, 0,
            false, false,
            0L,
            0, 0, 0,
            0, 0, 0,
            0);

    private volatile boolean initialized;

    @Override
    public void initialize() {
        initialized = true;
    }

    @Override
    public void shutdown() {
        initialized = false;
    }

    @Override
    public boolean isInitialized() {
        return initialized;
    }

    @Override
    public PhoenixGpuInfo getInfo() {
        return INFO;
    }

    @Override public boolean supportsCompute() { return false; }
    @Override public boolean supportsStorageBuffers() { return false; }
    @Override public long maxStorageBufferBytes() { return 0L; }
    @Override public int maxWorkGroupsX() { return 0; }
    @Override public int maxWorkGroupsY() { return 0; }
    @Override public int maxWorkGroupsZ() { return 0; }

    private static UnsupportedOperationException unsupported() {
        return new UnsupportedOperationException(
                "Phoenix graphics-compute is not an inference backend. "
                + "KAI uses direct CUDA when certified and CPU otherwise.");
    }

    @Override public PhoenixGpuBuffer createBuffer(long bytes) { throw unsupported(); }
    @Override public PhoenixGpuBuffer createBuffer(ByteBuffer data) { throw unsupported(); }
    @Override public void upload(PhoenixGpuBuffer buffer, ByteBuffer data) { throw unsupported(); }
    @Override public void upload(PhoenixGpuBuffer buffer, long destinationOffset, ByteBuffer data) { throw unsupported(); }
    @Override public ByteBuffer download(PhoenixGpuBuffer buffer) { throw unsupported(); }
    @Override public ByteBuffer download(PhoenixGpuBuffer buffer, long offset, long bytes) { throw unsupported(); }
    @Override public PhoenixGpuBuffer uploadTensor(String name, ByteBuffer data, long byteSize,
                                                    KAITensorType type, long[] shape) { throw unsupported(); }
    @Override public PhoenixGpuProgram compileCompute(String source) { throw unsupported(); }
    @Override public PhoenixGpuProgram compileCompute(String name, String source) { throw unsupported(); }
    @Override public void bindStorageBuffer(int binding, PhoenixGpuBuffer buffer) { throw unsupported(); }
    @Override public void setInt(PhoenixGpuProgram program, String name, int value) { throw unsupported(); }
    @Override public void setFloat(PhoenixGpuProgram program, String name, float value) { throw unsupported(); }
    @Override public void setInts(PhoenixGpuProgram program, String name, int... values) { throw unsupported(); }
    @Override public void setFloats(PhoenixGpuProgram program, String name, float... values) { throw unsupported(); }
    @Override public void dispatch(PhoenixGpuProgram program, int groupsX, int groupsY, int groupsZ) { throw unsupported(); }
    @Override public void memoryBarrier() { /* no queued graphics-compute work */ }
    @Override public void synchronize() { /* direct CUDA runtimes synchronize themselves; CPU is synchronous */ }
    @Override public void release(PhoenixGpuBuffer buffer) { /* no graphics buffers are owned */ }
    @Override public void release(PhoenixGpuProgram program) { /* no graphics programs are owned */ }
    @Override public void releaseModel(long modelId) { /* no graphics model resources are owned */ }
}
