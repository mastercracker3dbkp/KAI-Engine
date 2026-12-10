package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.GraphicsConfiguration;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica el transporte de comandos de bajo nivel de Java2D
 * utilizando SU propio OGLRenderQueue/RenderBuffer.
 *
 * La prueba NO usa un opcode Phoenix todavía. Encola el opcode stock SYNC
 * dentro del Runnable ejecutado por OGLUtilities con el contexto compartido
 * activo. Al salir del Runnable, OGLUtilities encola INVALIDATE_CONTEXT y
 * fuerza el flush del mismo RenderQueue, por lo que SYNC es procesado por el
 * decoder nativo de java.desktop en la Queue Flusher.
 *
 * Esto demuestra el canal que después podrá transportar los opcodes Phoenix
 * de compute, sin JNI/FFM/JNA/JOGL/LWJGL desde la aplicación.
 */
public final class PhoenixAwtOglRenderQueueProbe {

    private static final String OGL_RENDER_QUEUE =
            "sun.java2d.opengl.OGLRenderQueue";

    private static final String RENDER_QUEUE =
            "sun.java2d.pipe.RenderQueue";

    private static final String RENDER_BUFFER =
            "sun.java2d.pipe.RenderBuffer";

    private static final String BUFFERED_OPCODES =
            "sun.java2d.pipe.BufferedOpCodes";

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;

    public PhoenixAwtOglRenderQueueProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gateway) {

        this.graphicsConfiguration = Objects.requireNonNull(
                graphicsConfiguration,
                "graphicsConfiguration");

        this.gateway = Objects.requireNonNull(
                gateway,
                "gateway");
    }

    public Result certify() {

        try {
            Class<?> oglRenderQueueClass =
                    Class.forName(OGL_RENDER_QUEUE);

            Class<?> renderQueueClass =
                    Class.forName(RENDER_QUEUE);

            Class<?> renderBufferClass =
                    Class.forName(RENDER_BUFFER);

            Class<?> bufferedOpCodesClass =
                    Class.forName(BUFFERED_OPCODES);

            Module javaDesktop = oglRenderQueueClass.getModule();
            Module phoenix = PhoenixAwtOglRenderQueueProbe.class.getModule();

            boolean pipeExported = javaDesktop.isExported(
                    "sun.java2d.pipe",
                    phoenix);

            boolean pipeOpen = javaDesktop.isOpen(
                    "sun.java2d.pipe",
                    phoenix);

            if (!pipeExported && !pipeOpen) {
                return Result.moduleAccessMissing(pipeExported, pipeOpen);
            }

            Method getInstance = oglRenderQueueClass.getMethod(
                    "getInstance");

            Method isQueueFlusherThread = oglRenderQueueClass.getMethod(
                    "isQueueFlusherThread");

            Method getBuffer = renderQueueClass.getMethod(
                    "getBuffer");

            Method ensureCapacity = renderQueueClass.getMethod(
                    "ensureCapacity",
                    int.class);

            Method position = renderBufferClass.getMethod(
                    "position");

            Method putInt = renderBufferClass.getMethod(
                    "putInt",
                    int.class);

            Field syncField = bufferedOpCodesClass.getField("SYNC");
            int syncOpcode = syncField.getInt(null);

            AtomicBoolean ranOnQft = new AtomicBoolean(false);
            AtomicBoolean encoded = new AtomicBoolean(false);
            AtomicInteger positionBefore = new AtomicInteger(-1);
            AtomicInteger positionAfter = new AtomicInteger(-1);
            AtomicReference<String> threadName = new AtomicReference<>("");
            AtomicReference<String> failure = new AtomicReference<>(null);

            boolean accepted = gateway.withSharedContext(
                    graphicsConfiguration,
                    () -> {
                        try {
                            Object queue = getInstance.invoke(null);
                            Object buffer = getBuffer.invoke(queue);

                            int before = ((Number) position.invoke(buffer)).intValue();
                            positionBefore.set(before);

                            ensureCapacity.invoke(queue, Integer.valueOf(4));
                            putInt.invoke(buffer, Integer.valueOf(syncOpcode));

                            int after = ((Number) position.invoke(buffer)).intValue();
                            positionAfter.set(after);

                            encoded.set(after - before == 4);
                            ranOnQft.set(Boolean.TRUE.equals(
                                    isQueueFlusherThread.invoke(null)));
                            threadName.set(Thread.currentThread().getName());

                        } catch (ReflectiveOperationException | RuntimeException ex) {
                            failure.set(describe(ex));
                        }
                    });

            if (!accepted) {
                return new Result(
                        false,
                        pipeExported,
                        pipeOpen,
                        syncOpcode,
                        0,
                        false,
                        false,
                        "",
                        "OGLUtilities rejected the shared-context command probe");
            }

            if (failure.get() != null) {
                return new Result(
                        false,
                        pipeExported,
                        pipeOpen,
                        syncOpcode,
                        bytesEncoded(positionBefore.get(), positionAfter.get()),
                        encoded.get(),
                        ranOnQft.get(),
                        threadName.get(),
                        failure.get());
            }

            /*
             * Segunda entrada limpia: si el flush de salida del probe anterior
             * dejó el RenderQueue/contexto en estado inválido, esto fallaría.
             */
            AtomicBoolean postFlushQft = new AtomicBoolean(false);

            boolean postFlushContextOk = gateway.withSharedContext(
                    graphicsConfiguration,
                    () -> {
                        try {
                            postFlushQft.set(Boolean.TRUE.equals(
                                    isQueueFlusherThread.invoke(null)));
                        } catch (ReflectiveOperationException ex) {
                            failure.set(describe(ex));
                        }
                    });

            boolean certified =
                    accepted
                    && syncOpcode == 76
                    && encoded.get()
                    && ranOnQft.get()
                    && postFlushContextOk
                    && postFlushQft.get()
                    && failure.get() == null;

            return new Result(
                    certified,
                    pipeExported,
                    pipeOpen,
                    syncOpcode,
                    bytesEncoded(positionBefore.get(), positionAfter.get()),
                    encoded.get(),
                    ranOnQft.get(),
                    threadName.get(),
                    certified
                            ? "Java2D OGLRenderQueue RenderBuffer -> native decoder transport certified"
                            : (failure.get() != null
                                    ? failure.get()
                                    : "RenderQueue command transport certification incomplete"));

        } catch (ReflectiveOperationException | RuntimeException ex) {

            return new Result(
                    false,
                    false,
                    false,
                    -1,
                    0,
                    false,
                    false,
                    "",
                    describe(ex));
        }
    }

    private static int bytesEncoded(int before, int after) {
        return before >= 0 && after >= before
                ? after - before
                : 0;
    }

    private static String describe(Throwable error) {
        Throwable current = error;

        if (current instanceof InvocationTargetException ite
                && ite.getCause() != null) {
            current = ite.getCause();
        }

        return current.getClass().getSimpleName()
                + ": "
                + current.getMessage();
    }

    public record Result(
            boolean certified,
            boolean pipeExported,
            boolean pipeOpen,
            int stockSyncOpcode,
            int encodedBytes,
            boolean opcodeEncoded,
            boolean queueFlusherThread,
            String threadName,
            String detail) {

        private static Result moduleAccessMissing(
                boolean pipeExported,
                boolean pipeOpen) {

            return new Result(
                    false,
                    pipeExported,
                    pipeOpen,
                    76,
                    0,
                    false,
                    false,
                    "",
                    "JPMS access to sun.java2d.pipe is missing. Add "
                    + "--add-exports=java.desktop/sun.java2d.pipe=ALL-UNNAMED "
                    + "and --add-opens=java.desktop/sun.java2d.pipe=ALL-UNNAMED");
        }
    }
}
