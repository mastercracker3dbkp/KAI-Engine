package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.Graphics;
import java.awt.GraphicsConfiguration;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Objects;

/**
 * Gateway Phoenix hacia el contexto OpenGL administrado
 * por AWT / Java2D.
 *
 *
 * Arquitectura:
 *
 * KAI
 *  ↓
 * PhoenixGpuCompute
 *  ↓
 * PhoenixAwtGpuGateway
 *  ↓
 * PhoenixAwtOglGateway
 *  ↓
 * AWT / Java2D
 *  ↓
 * sun.java2d.opengl.OGLUtilities
 *  ↓
 * contexto OpenGL current
 *  ↓
 * OpenGL
 *  ↓
 * GPU
 *
 *
 * IMPORTANTE:
 *
 * Esta clase NO crea un contexto OpenGL independiente.
 *
 * Utiliza el contexto que pertenece al pipeline OpenGL
 * de Java2D.
 *
 *
 * Java 21:
 *
 * Debe ejecutarse con:
 *
 * -Dsun.java2d.opengl=true
 *
 * --add-exports=java.desktop/sun.java2d.opengl=ALL-UNNAMED
 *
 * --add-opens=java.desktop/sun.java2d.opengl=ALL-UNNAMED
 */
public final class PhoenixAwtOglGateway
        implements PhoenixAwtGpuGateway {

    // =========================================================
    // INTERNAL OPENJDK CLASS
    // =========================================================

    private static final String OGL_UTILITIES_CLASS =
            "sun.java2d.opengl.OGLUtilities";


    // =========================================================
    // METHODS
    // =========================================================

    /**
     * OGLUtilities.invokeWithOGLContextCurrent(
     *      Graphics,
     *      Runnable)
     */
    private final Method surfaceContextMethod;

    /**
     * OGLUtilities.invokeWithOGLSharedContextCurrent(
     *      GraphicsConfiguration,
     *      Runnable)
     */
    private final Method sharedContextMethod;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    public PhoenixAwtOglGateway() {

        try {

            Class<?> oglUtilities =
                    Class.forName(
                            OGL_UTILITIES_CLASS);

            /*
             * IMPORTANTE:
             *
             * No basta con obtener el Method.
             *
             * En Java 21 debemos aplicar trySetAccessible()
             * sobre EL MISMO objeto Method que posteriormente
             * será usado por invoke().
             *
             * El Main puede haber probado otro Method,
             * pero el estado accessible pertenece a cada
             * instancia concreta de Method.
             */

            surfaceContextMethod =
                    resolveMethod(
                            oglUtilities,
                            "invokeWithOGLContextCurrent",
                            Graphics.class,
                            Runnable.class);

            sharedContextMethod =
                    resolveMethod(
                            oglUtilities,
                            "invokeWithOGLSharedContextCurrent",
                            GraphicsConfiguration.class,
                            Runnable.class);

            System.out.println(
                    "[PHOENIX-GPU] OGLUtilities available");

            System.out.println(
                    "[PHOENIX-GPU] surface context method="
                    + surfaceContextMethod);

            System.out.println(
                    "[PHOENIX-GPU] shared context method="
                    + sharedContextMethod);

        } catch (ClassNotFoundException ex) {

            throw new IllegalStateException(
                    "Java2D OpenGL support is unavailable: "
                    + OGL_UTILITIES_CLASS
                    + " was not found",
                    ex);
        }
    }


    // =========================================================
    // SURFACE CONTEXT
    // =========================================================

    /**
     * Ejecuta una operación con el contexto OpenGL
     * correspondiente a un Graphics Java2D.
     *
     *
     * Internamente:
     *
     * OGLUtilities.invokeWithOGLContextCurrent(...)
     */
    @Override
    public boolean withSurfaceContext(
            Graphics graphics,
            Runnable operation) {

        Objects.requireNonNull(
                graphics,
                "graphics");

        Objects.requireNonNull(
                operation,
                "operation");

        return invokeBoolean(
                surfaceContextMethod,
                graphics,
                operation);
    }


    // =========================================================
    // SHARED CONTEXT
    // =========================================================

    /**
     * Ejecuta una operación con el contexto OpenGL
     * compartido de Java2D.
     *
     * Esta es la ruta preferida para KAI porque no
     * depende de una superficie concreta.
     *
     *
     * Internamente:
     *
     * OGLUtilities.invokeWithOGLSharedContextCurrent(...)
     */
    @Override
    public boolean withSharedContext(
            GraphicsConfiguration configuration,
            Runnable operation) {

        Objects.requireNonNull(
                configuration,
                "configuration");

        Objects.requireNonNull(
                operation,
                "operation");

        return invokeBoolean(
                sharedContextMethod,
                configuration,
                operation);
    }


    // =========================================================
    // AVAILABILITY
    // =========================================================

    /**
     * Comprueba si Java2D puede activar el contexto
     * OpenGL compartido para esta GraphicsConfiguration.
     */
    @Override
    public boolean isAvailable(
            GraphicsConfiguration configuration) {

        if (configuration == null) {

            return false;
        }

        try {

            return withSharedContext(
                    configuration,
                    () -> {
                    });

        } catch (RuntimeException ex) {

            return false;
        }
    }


    // =========================================================
    // REFLECTION
    // =========================================================

    /**
     * Resuelve un método interno de OGLUtilities y hace
     * accesible exactamente la instancia Method que
     * utilizará posteriormente Phoenix.
     */
    private static Method resolveMethod(
            Class<?> type,
            String name,
            Class<?>... parameterTypes) {

        Objects.requireNonNull(
                type,
                "type");

        Objects.requireNonNull(
                name,
                "name");

        try {

            Method method =
                    type.getDeclaredMethod(
                            name,
                            parameterTypes);

            /*
             * Esta es la corrección crítica.
             *
             * Con:
             *
             * --add-opens=
             * java.desktop/sun.java2d.opengl=ALL-UNNAMED
             *
             * debe retornar true.
             */
            boolean accessible =
                    method.trySetAccessible();

            if (!accessible) {

                Module sourceModule =
                        type.getModule();

                Module targetModule =
                        PhoenixAwtOglGateway.class
                                .getModule();

                String packageName =
                        type.getPackageName();

                throw new IllegalStateException(
                        "Phoenix cannot access "
                        + type.getName()
                        + "."
                        + name
                        + " [sourceModule="
                        + sourceModule
                        + ", targetModule="
                        + targetModule
                        + ", package="
                        + packageName
                        + ", exported="
                        + sourceModule.isExported(
                                packageName,
                                targetModule)
                        + ", open="
                        + sourceModule.isOpen(
                                packageName,
                                targetModule)
                        + "]");
            }

            return method;

        } catch (NoSuchMethodException ex) {

            throw new IllegalStateException(
                    "Required Java2D OpenGL method not found: "
                    + type.getName()
                    + "."
                    + name,
                    ex);
        }
    }


    // =========================================================
    // INVOCATION
    // =========================================================

    /**
     * Invoca un método estático boolean de OGLUtilities.
     *
     * Los métodos utilizados tienen esta forma:
     *
     * public static boolean method(...);
     */
    private static boolean invokeBoolean(
            Method method,
            Object... arguments) {

        Objects.requireNonNull(
                method,
                "method");

        try {

            /*
             * static method:
             *
             * receiver = null
             */
            Object result =
                    method.invoke(
                            null,
                            arguments);

            if (!(result
                    instanceof Boolean value)) {

                throw new IllegalStateException(
                        "Unexpected return type from "
                        + method);
            }

            return value;

        } catch (IllegalAccessException ex) {

            /*
             * Si llegamos aquí después de que
             * trySetAccessible() retornó true,
             * tenemos información suficiente para
             * diagnosticar exactamente el módulo.
             */

            Class<?> owner =
                    method.getDeclaringClass();

            Module sourceModule =
                    owner.getModule();

            Module targetModule =
                    PhoenixAwtOglGateway.class
                            .getModule();

            String packageName =
                    owner.getPackageName();

            throw new IllegalStateException(
                    "Phoenix cannot access "
                    + owner.getName()
                    + "."
                    + method.getName()
                    + " [accessible="
                    + method.canAccess(null)
                    + ", sourceModule="
                    + sourceModule
                    + ", targetModule="
                    + targetModule
                    + ", exported="
                    + sourceModule.isExported(
                            packageName,
                            targetModule)
                    + ", open="
                    + sourceModule.isOpen(
                            packageName,
                            targetModule)
                    + "]",
                    ex);

        } catch (InvocationTargetException ex) {

            /*
             * Method.invoke() envuelve cualquier excepción
             * producida dentro de OGLUtilities.
             *
             * Debemos preservar la excepción original.
             */
            Throwable cause =
                    ex.getCause();

            if (cause
                    instanceof RuntimeException runtime) {

                throw runtime;
            }

            if (cause
                    instanceof Error error) {

                throw error;
            }

            throw new IllegalStateException(
                    "Java2D OpenGL invocation failed: "
                    + method.getName(),
                    cause);

        } catch (IllegalArgumentException ex) {

            throw new IllegalStateException(
                    "Invalid arguments invoking Java2D OpenGL method: "
                    + method,
                    ex);
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "PhoenixAwtOglGateway{" +
                "surfaceContextMethod=" +
                surfaceContextMethod.getName() +
                ", sharedContextMethod=" +
                sharedContextMethod.getName() +
                '}';
    }
}