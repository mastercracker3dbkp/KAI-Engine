package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;

/**
 * Inspecciona una superficie creada por Java2D usando exclusivamente
 * OGLUtilities.
 *
 * No importa clases sun.* directamente y no hace binding OpenGL.
 */
final class PhoenixAwtOglSurfaceInspector {

    private static final String OGL_UTILITIES =
            "sun.java2d.opengl.OGLUtilities";

    private final Method getSurfaceType;
    private final Method getTextureType;
    private final Method getSurfaceIdentifier;

    private final int undefined;
    private final int window;
    private final int texture;
    private final int flipBackbuffer;
    private final int fbObject;


    PhoenixAwtOglSurfaceInspector() {

        try {

            Class<?> type =
                    Class.forName(
                            OGL_UTILITIES);

            getSurfaceType =
                    accessible(
                            type.getDeclaredMethod(
                                    "getOGLSurfaceType",
                                    Graphics.class));

            getTextureType =
                    accessible(
                            type.getDeclaredMethod(
                                    "getOGLTextureType",
                                    Graphics.class));

            getSurfaceIdentifier =
                    accessible(
                            type.getDeclaredMethod(
                                    "getOGLSurfaceIdentifier",
                                    Graphics.class));

            undefined =
                    constant(
                            type,
                            "UNDEFINED");

            window =
                    constant(
                            type,
                            "WINDOW");

            texture =
                    constant(
                            type,
                            "TEXTURE");

            flipBackbuffer =
                    constant(
                            type,
                            "FLIP_BACKBUFFER");

            fbObject =
                    constant(
                            type,
                            "FBOBJECT");

        } catch (ReflectiveOperationException ex) {

            throw new IllegalStateException(
                    "Java2D OpenGL surface inspection unavailable",
                    ex);
        }
    }


    Result inspect(
            Graphics graphics) {

        try {

            int surfaceType =
                    ((Number) getSurfaceType.invoke(
                            null,
                            graphics))
                            .intValue();

            int textureTarget =
                    ((Number) getTextureType.invoke(
                            null,
                            graphics))
                            .intValue();

            return new Result(
                    surfaceType,
                    typeName(
                            surfaceType),
                    textureTarget);

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot access Java2D OGL surface information",
                    ex);

        } catch (InvocationTargetException ex) {

            Throwable cause =
                    ex.getCause();

            if (cause instanceof RuntimeException runtime) {
                throw runtime;
            }

            if (cause instanceof Error error) {
                throw error;
            }

            throw new IllegalStateException(
                    "Java2D OGL surface inspection failed",
                    cause);
        }
    }


    Object surfaceIdentifier(
            Graphics graphics) {

        try {

            Object value =
                    getSurfaceIdentifier.invoke(
                            null,
                            graphics);

            if (value == null) {

                throw new IllegalStateException(
                        "Java2D returned no OpenGL surface identifier");
            }

            return value;

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot access Java2D OGL surface identifier",
                    ex);

        } catch (InvocationTargetException ex) {

            Throwable cause =
                    ex.getCause();

            if (cause instanceof RuntimeException runtime) {
                throw runtime;
            }

            if (cause instanceof Error error) {
                throw error;
            }

            throw new IllegalStateException(
                    "Java2D OGL surface identifier query failed",
                    cause);
        }
    }


    private String typeName(
            int value) {

        if (value == undefined) {
            return "UNDEFINED";
        }

        if (value == window) {
            return "WINDOW";
        }

        if (value == texture) {
            return "TEXTURE";
        }

        if (value == flipBackbuffer) {
            return "FLIP_BACKBUFFER";
        }

        if (value == fbObject) {
            return "FBOBJECT";
        }

        return "UNKNOWN(" + value + ")";
    }


    private static Method accessible(
            Method method) {

        if (!method.trySetAccessible()) {

            throw new IllegalStateException(
                    "Cannot access Java2D method "
                    + method);
        }

        return method;
    }


    private static int constant(
            Class<?> type,
            String name)
            throws ReflectiveOperationException {

        Field field =
                type.getDeclaredField(
                        name);

        if (!field.trySetAccessible()) {

            throw new IllegalStateException(
                    "Cannot access Java2D constant "
                    + name);
        }

        return field.getInt(
                null);
    }


    record Result(
            int surfaceType,
            String surfaceTypeName,
            int textureTarget) {

        boolean isTextureBacked() {

            return "TEXTURE".equals(
                    surfaceTypeName)
                    || "FBOBJECT".equals(
                            surfaceTypeName);
        }
    }
}
