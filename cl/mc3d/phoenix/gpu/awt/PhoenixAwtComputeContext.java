package cl.mc3d.phoenix.gpu.awt;

import java.awt.GraphicsConfiguration;

/**
 * Marca el intervalo exacto en el que Phoenix está ejecutándose
 * dentro del contexto OpenGL administrado por AWT/Java2D.
 *
 * El estado es ThreadLocal porque OGLUtilities ejecuta la operación
 * en el Java2D Queue Flusher.
 */
public final class PhoenixAwtComputeContext {

    private static final ThreadLocal<State> CURRENT =
            new ThreadLocal<>();


    private PhoenixAwtComputeContext() {
    }


    public static void enter(
            GraphicsConfiguration configuration) {

        if (configuration == null) {

            throw new NullPointerException(
                    "configuration");
        }

        State current =
                CURRENT.get();

        if (current == null) {

            CURRENT.set(
                    new State(
                            configuration,
                            1));

        } else {

            CURRENT.set(
                    new State(
                            configuration,
                            current.depth() + 1));
        }
    }


    public static void exit() {

        State current =
                CURRENT.get();

        if (current == null) {

            throw new IllegalStateException(
                    "Phoenix AWT/OpenGL context is not active");
        }

        if (current.depth() > 1) {

            CURRENT.set(
                    new State(
                            current.configuration(),
                            current.depth() - 1));

        } else {

            CURRENT.remove();
        }
    }


    public static boolean isActive() {

        return CURRENT.get() != null;
    }


    public static int depth() {

        State current =
                CURRENT.get();

        return current != null
                ? current.depth()
                : 0;
    }


    public static GraphicsConfiguration graphicsConfiguration() {

        State current =
                CURRENT.get();

        if (current == null) {

            throw new IllegalStateException(
                    "Phoenix is outside the AWT/OpenGL context");
        }

        return current.configuration();
    }


    public static String threadName() {

        return Thread.currentThread()
                .getName();
    }


    public static void requireActive() {

        if (!isActive()) {

            throw new IllegalStateException(
                    "GPU operation attempted outside "
                    + "the Phoenix AWT/Java2D door");
        }
    }


    private record State(
            GraphicsConfiguration configuration,
            int depth) {
    }
}
