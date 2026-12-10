package cl.mc3d.phoenix.gpu.awt;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * V6.32.0 optional bridge to a Phoenix compute extension compiled INSIDE
 * java.desktop. The application never links OpenGL, JNI, JNA, JOGL, LWJGL or
 * FFM directly. Every invocation is made while OGLUtilities has placed the
 * Java2D shared OpenGL context on the Queue Flusher thread.
 *
 * Stock JDKs simply report unavailable and continue on CPU. A JDK containing
 * sun.java2d.opengl.PhoenixOGLComputeBridge enables the physical SSBO/compute
 * path.
 */
final class PhoenixAwtOglNativeComputeBridge {

    private static final String BRIDGE_CLASS =
            "sun.java2d.opengl.PhoenixOGLComputeBridge";

    private final Class<?> bridgeClass;
    private final String discoveryDetail;
    private final Method queryCapabilities;
    private final Method createStorageBuffer;
    private final Method uploadStorageBuffer;
    private final Method downloadStorageBuffer;
    private final Method deleteStorageBuffer;
    private final Method compileCompute;
    private final Method deleteProgram;
    private final Method bindStorageBuffer;
    private final Method setInt;
    private final Method setFloat;
    private final Method setInts;
    private final Method setFloats;
    private final Method dispatch;
    private final Method memoryBarrier;
    private final Method finish;

    PhoenixAwtOglNativeComputeBridge() {
        Class<?> type = null;
        Method q = null, cb = null, ub = null, db = null, delb = null;
        Method cp = null, delp = null, bind = null, si = null, sf = null;
        Method sis = null, sfs = null, disp = null, barrier = null, fin = null;
        String detail;
        try {
            type = Class.forName(BRIDGE_CLASS, false, null);
            q = accessible(type.getDeclaredMethod("queryCapabilities"));
            cb = accessible(type.getDeclaredMethod("createStorageBuffer", long.class));
            ub = accessible(type.getDeclaredMethod("uploadStorageBuffer", long.class, long.class, ByteBuffer.class, int.class));
            db = accessible(type.getDeclaredMethod("downloadStorageBuffer", long.class, long.class, ByteBuffer.class, int.class));
            delb = accessible(type.getDeclaredMethod("deleteStorageBuffer", long.class));
            cp = accessible(type.getDeclaredMethod("compileCompute", String.class));
            delp = accessible(type.getDeclaredMethod("deleteProgram", long.class));
            bind = accessible(type.getDeclaredMethod("bindStorageBuffer", int.class, long.class));
            si = accessible(type.getDeclaredMethod("setInt", long.class, String.class, int.class));
            sf = accessible(type.getDeclaredMethod("setFloat", long.class, String.class, float.class));
            sis = accessible(type.getDeclaredMethod("setInts", long.class, String.class, int[].class));
            sfs = accessible(type.getDeclaredMethod("setFloats", long.class, String.class, float[].class));
            disp = accessible(type.getDeclaredMethod("dispatch", long.class, int.class, int.class, int.class));
            barrier = accessible(type.getDeclaredMethod("memoryBarrier"));
            fin = accessible(type.getDeclaredMethod("finish"));
            detail = "bridge class present in " + moduleName(type)
                    + "; java.home=" + System.getProperty("java.home", "");
        } catch (ClassNotFoundException ex) {
            type = null;
            detail = "java.desktop PhoenixOGLComputeBridge class absent; java.home="
                    + System.getProperty("java.home", "");
        } catch (NoSuchMethodException ex) {
            detail = "PhoenixOGLComputeBridge API mismatch: " + ex.getMessage()
                    + "; java.home=" + System.getProperty("java.home", "");
            type = null;
            q = cb = ub = db = delb = cp = delp = bind = si = sf = sis = sfs = disp = barrier = fin = null;
        } catch (RuntimeException ex) {
            detail = "PhoenixOGLComputeBridge inaccessible: " + ex.getClass().getSimpleName()
                    + ": " + safeMessage(ex)
                    + "; java.home=" + System.getProperty("java.home", "");
            type = null;
            q = cb = ub = db = delb = cp = delp = bind = si = sf = sis = sfs = disp = barrier = fin = null;
        }
        bridgeClass = type;
        discoveryDetail = detail;
        queryCapabilities = q;
        createStorageBuffer = cb;
        uploadStorageBuffer = ub;
        downloadStorageBuffer = db;
        deleteStorageBuffer = delb;
        compileCompute = cp;
        deleteProgram = delp;
        bindStorageBuffer = bind;
        setInt = si;
        setFloat = sf;
        setInts = sis;
        setFloats = sfs;
        dispatch = disp;
        memoryBarrier = barrier;
        finish = fin;
    }

    boolean isPresent() {
        return bridgeClass != null;
    }

    Capabilities probe() {
        PhoenixAwtComputeContext.requireActive();
        if (!isPresent()) return Capabilities.unavailable(discoveryDetail);
        final long[] values;
        try {
            values = (long[]) invoke(queryCapabilities);
        } catch (UnsatisfiedLinkError ex) {
            return Capabilities.unavailable(
                    "PhoenixOGLComputeBridge class present but native java.desktop implementation is missing: "
                    + safeMessage(ex) + "; java.home=" + System.getProperty("java.home", ""));
        }
        if (values == null || values.length < 11) {
            return Capabilities.unavailable("PhoenixOGLComputeBridge returned an invalid capability vector; "
                    + discoveryDetail);
        }
        boolean compute = values[0] != 0L;
        boolean ssbo = values[1] != 0L;
        boolean gl43 = values[10] != 0L;
        String detail = "java.desktop native compute bridge; compute=" + compute
                + ", ssbo=" + ssbo + ", gl43=" + gl43
                + "; " + discoveryDetail;
        return new Capabilities(
                compute,
                ssbo,
                values[2],
                toInt(values[3]), toInt(values[4]), toInt(values[5]),
                toInt(values[6]), toInt(values[7]), toInt(values[8]),
                toInt(values[9]),
                gl43,
                detail);
    }

    long createBuffer(long bytes) {
        requireActive();
        return ((Number) invoke(createStorageBuffer, bytes)).longValue();
    }

    void upload(long handle, long offset, ByteBuffer source) {
        requireActive();
        ByteBuffer direct = directCopy(source);
        invoke(uploadStorageBuffer, handle, offset, direct, direct.remaining());
    }

    ByteBuffer download(long handle, long offset, int bytes) {
        requireActive();
        ByteBuffer out = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
        invoke(downloadStorageBuffer, handle, offset, out, bytes);
        out.position(0).limit(bytes);
        return out;
    }

    void deleteBuffer(long handle) { requireActive(); invoke(deleteStorageBuffer, handle); }
    long compile(String source) { requireActive(); return ((Number) invoke(compileCompute, Objects.requireNonNull(source))).longValue(); }
    void deleteProgram(long handle) { requireActive(); invoke(deleteProgram, handle); }
    void bind(int binding, long handle) { requireActive(); invoke(bindStorageBuffer, binding, handle); }
    void setInt(long program, String name, int value) { requireActive(); invoke(setInt, program, name, value); }
    void setFloat(long program, String name, float value) { requireActive(); invoke(setFloat, program, name, value); }
    void setInts(long program, String name, int[] values) { requireActive(); invoke(setInts, program, name, values); }
    void setFloats(long program, String name, float[] values) { requireActive(); invoke(setFloats, program, name, values); }
    void dispatch(long program, int x, int y, int z) { requireActive(); invoke(dispatch, program, x, y, z); }
    void barrier() { requireActive(); invoke(memoryBarrier); }
    void finishGpu() { requireActive(); invoke(finish); }

    String discoveryDetail() {
        return discoveryDetail;
    }

    private static String moduleName(Class<?> type) {
        Module module = type.getModule();
        String name = module == null ? null : module.getName();
        return name == null ? "unnamed module" : "module " + name;
    }

    private static String safeMessage(Throwable error) {
        String message = error.getMessage();
        return message == null || message.isBlank() ? "<no message>" : message;
    }

    private void requireActive() {
        PhoenixAwtComputeContext.requireActive();
        if (!isPresent()) throw new IllegalStateException("Phoenix java.desktop compute bridge is unavailable");
    }

    private Object invoke(Method method, Object... args) {
        if (method == null) throw new IllegalStateException("Phoenix java.desktop compute bridge method unavailable");
        try {
            return method.invoke(null, args);
        } catch (IllegalAccessException ex) {
            throw new IllegalStateException("Cannot access Phoenix java.desktop compute bridge", ex);
        } catch (InvocationTargetException ex) {
            Throwable cause = ex.getCause();
            if (cause instanceof RuntimeException runtime) throw runtime;
            if (cause instanceof Error error) throw error;
            throw new IllegalStateException("Phoenix java.desktop compute bridge failed", cause);
        }
    }

    private static Method accessible(Method method) {
        if (!method.trySetAccessible()) {
            throw new IllegalStateException("Cannot open " + BRIDGE_CLASS + ". Add --add-opens=java.desktop/sun.java2d.opengl=ALL-UNNAMED");
        }
        return method;
    }

    private static ByteBuffer directCopy(ByteBuffer source) {
        ByteBuffer src = source.duplicate();
        if (src.isDirect()) return src;
        ByteBuffer direct = ByteBuffer.allocateDirect(src.remaining()).order(ByteOrder.nativeOrder());
        direct.put(src).flip();
        return direct;
    }

    private static int toInt(long value) {
        if (value < 0L || value > Integer.MAX_VALUE) return 0;
        return (int) value;
    }

    record Capabilities(
            boolean compute,
            boolean ssbo,
            long maxSsboBytes,
            int maxGroupsX,
            int maxGroupsY,
            int maxGroupsZ,
            int maxGroupSizeX,
            int maxGroupSizeY,
            int maxGroupSizeZ,
            int maxInvocations,
            boolean gl43,
            String detail) {
        static Capabilities unavailable(String detail) {
            return new Capabilities(false, false, 0L, 0, 0, 0, 0, 0, 0, 0, false, detail);
        }
        boolean ready() { return compute && ssbo && gl43; }
    }
}
