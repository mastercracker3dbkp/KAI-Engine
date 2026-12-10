package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.GraphicsConfiguration;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;

/**
 * Transporte Java real hacia el contexto OpenGL administrado por AWT/Java2D.
 *
 * Este transporte NO ejecuta OpenGL por sí mismo.
 *
 * Su responsabilidad es garantizar que una operación Phoenix:
 *
 *   Phoenix
 *      -> PhoenixAwtOglGateway
 *      -> OGLUtilities
 *      -> OGLRenderQueue.flushAndInvokeNow(...)
 *      -> Java2D Queue Flusher
 *      -> contexto OpenGL AWT current
 *
 * llegue efectivamente al hilo/contexto correctos.
 *
 * No usa:
 * - FFM/Panama
 * - JNI Phoenix
 * - JNA
 * - JOGL
 * - LWJGL
 * - opengl32.dll/libGL directamente
 */
public final class PhoenixAwtOglCommandTransport {

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;

    private final AtomicLong sequence =
            new AtomicLong();

    private volatile boolean certified;


    public PhoenixAwtOglCommandTransport(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gpuGateway) {

        this.graphicsConfiguration =
                Objects.requireNonNull(
                        graphicsConfiguration,
                        "graphicsConfiguration");

        this.gpuGateway =
                Objects.requireNonNull(
                        gpuGateway,
                        "gpuGateway");
    }


    public synchronized void certify() {

        if (certified) {
            return;
        }

        executeInternal(
                "transport-certification",
                () -> {

                    PhoenixAwtComputeContext.requireActive();

                    String thread =
                            Thread.currentThread().getName();

                    if (!thread.contains(
                            "Java2D Queue Flusher")) {

                        throw new IllegalStateException(
                                "Phoenix command did not reach "
                                + "Java2D Queue Flusher: "
                                + thread);
                    }

                    return null;
                });

        certified =
                true;

        System.out.println(
                "[PHOENIX-GPU] command.transport=READY");
    }


    public boolean isCertified() {

        return certified;
    }


    public long sequence() {

        return sequence.get();
    }


    public void execute(
            String name,
            Runnable operation) {

        Objects.requireNonNull(
                operation,
                "operation");

        invoke(
                name,
                () -> {

                    operation.run();

                    return null;
                });
    }


    public <T> T invoke(
            String name,
            Supplier<T> operation) {

        if (!certified) {

            throw new IllegalStateException(
                    "Phoenix AWT/OpenGL command transport "
                    + "is not certified");
        }

        return executeInternal(
                name,
                operation);
    }


    private <T> T executeInternal(
            String name,
            Supplier<T> operation) {

        Objects.requireNonNull(
                name,
                "name");

        Objects.requireNonNull(
                operation,
                "operation");

        long commandId =
                sequence.incrementAndGet();

        AtomicReference<T> result =
                new AtomicReference<>();

        AtomicReference<Throwable> failure =
                new AtomicReference<>();

        boolean entered =
                gpuGateway.withSharedContext(
                        graphicsConfiguration,
                        () -> {

                            try {

                                PhoenixAwtComputeContext.requireActive();

                                result.set(
                                        operation.get());

                            } catch (Throwable t) {

                                failure.set(
                                        t);
                            }
                        });

        if (!entered) {

            throw new IllegalStateException(
                    "AWT/OpenGL rejected Phoenix command "
                    + commandId
                    + " ("
                    + name
                    + ")");
        }

        Throwable problem =
                failure.get();

        if (problem != null) {

            if (problem instanceof RuntimeException runtime) {
                throw runtime;
            }

            if (problem instanceof Error error) {
                throw error;
            }

            throw new IllegalStateException(
                    "Phoenix command failed "
                    + commandId
                    + " ("
                    + name
                    + ")",
                    problem);
        }

        return result.get();
    }
}
