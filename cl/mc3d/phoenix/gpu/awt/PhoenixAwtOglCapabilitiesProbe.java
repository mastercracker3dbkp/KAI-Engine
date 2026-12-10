package cl.mc3d.phoenix.gpu.awt;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Locale;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Consulta información REAL del adaptador usando exclusivamente
 * una operación que YA pertenece al backend OpenGL de Java2D:
 *
 *   sun.java2d.opengl.OGLContext.getOGLIdString()
 *
 * Esa llamada debe ejecutarse dentro del Java2D Queue Flusher
 * con el contexto AWT current. Por eso se invoca exclusivamente
 * mediante PhoenixAwtOglCommandTransport.
 *
 * No se realiza ningún binding directo a OpenGL.
 */
public final class PhoenixAwtOglCapabilitiesProbe {

    private static final String OGL_CONTEXT_CLASS =
            "sun.java2d.opengl.OGLContext";

    private static final Pattern VERSION =
            Pattern.compile(
                    "^(\\d+)\\.(\\d+).*");

    private final Method getOGLIdString;


    public PhoenixAwtOglCapabilitiesProbe() {

        try {

            Class<?> oglContext =
                    Class.forName(
                            OGL_CONTEXT_CLASS);

            Method method =
                    oglContext.getDeclaredMethod(
                            "getOGLIdString");

            if (!method.trySetAccessible()) {

                throw new IllegalStateException(
                        "Cannot access Java2D OGLContext.getOGLIdString(). "
                        + "Keep "
                        + "--add-opens=java.desktop/sun.java2d.opengl=ALL-UNNAMED");
            }

            getOGLIdString =
                    method;

        } catch (ReflectiveOperationException ex) {

            throw new IllegalStateException(
                    "Java2D OpenGL capability probe unavailable",
                    ex);
        }
    }


    public Result probe(
            PhoenixAwtOglCommandTransport transport) {

        Objects.requireNonNull(
                transport,
                "transport");

        String adapterId =
                transport.invoke(
                        "java2d-ogl-adapter-id",
                        this::invokeAdapterId);

        return parse(
                adapterId);
    }


    private String invokeAdapterId() {

        PhoenixAwtComputeContext.requireActive();

        String thread =
                Thread.currentThread().getName();

        if (!thread.contains(
                "Java2D Queue Flusher")) {

            throw new IllegalStateException(
                    "OGLContext.getOGLIdString() must run "
                    + "on Java2D Queue Flusher");
        }

        try {

            Object value =
                    getOGLIdString.invoke(
                            null);

            if (!(value instanceof String text)
                    || text.isBlank()) {

                throw new IllegalStateException(
                        "Java2D returned an empty OpenGL adapter id");
            }

            return text;

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot invoke Java2D OGLContext.getOGLIdString()",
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
                    "Java2D OpenGL adapter query failed",
                    cause);
        }
    }


    private static Result parse(
            String adapterId) {

        String value =
                adapterId.trim();

        String version =
                "";

        String prefix =
                value;

        int versionStart =
                value.lastIndexOf(
                        " (");

        if (versionStart >= 0
                && value.endsWith(
                        ")")) {

            version =
                    value.substring(
                            versionStart + 2,
                            value.length() - 1)
                            .trim();

            prefix =
                    value.substring(
                            0,
                            versionStart)
                            .trim();
        }

        String vendor =
                detectVendor(
                        prefix);

        String renderer =
                prefix;

        if (!vendor.isBlank()
                && prefix.startsWith(
                        vendor)
                && prefix.length() > vendor.length()) {

            renderer =
                    prefix.substring(
                            vendor.length())
                            .trim();
        }

        int major = 0;
        int minor = 0;

        Matcher matcher =
                VERSION.matcher(
                        version);

        if (matcher.matches()) {

            major =
                    Integer.parseInt(
                            matcher.group(1));

            minor =
                    Integer.parseInt(
                            matcher.group(2));
        }

        return new Result(
                value,
                vendor,
                renderer,
                version,
                major,
                minor);
    }


    private static String detectVendor(
            String adapterPrefix) {

        String upper =
                adapterPrefix.toUpperCase(
                        Locale.ROOT);

        if (upper.startsWith(
                "NVIDIA CORPORATION ")) {

            return adapterPrefix.substring(
                    0,
                    "NVIDIA Corporation".length());
        }

        if (upper.startsWith(
                "NVIDIA ")) {

            return adapterPrefix.substring(
                    0,
                    "NVIDIA".length());
        }

        if (upper.startsWith(
                "INTEL ")) {

            return adapterPrefix.substring(
                    0,
                    "Intel".length());
        }

        if (upper.startsWith(
                "ATI TECHNOLOGIES INC. ")) {

            return adapterPrefix.substring(
                    0,
                    "ATI Technologies Inc.".length());
        }

        if (upper.startsWith(
                "ADVANCED MICRO DEVICES, INC. ")) {

            return adapterPrefix.substring(
                    0,
                    "Advanced Micro Devices, Inc.".length());
        }

        if (upper.startsWith(
                "AMD ")) {

            return adapterPrefix.substring(
                    0,
                    "AMD".length());
        }

        if (upper.startsWith(
                "MESA/X.ORG ")) {

            return adapterPrefix.substring(
                    0,
                    "Mesa/X.org".length());
        }

        /*
         * Java2D entrega vendor+renderer como una sola cadena.
         * Para proveedores desconocidos no inventamos separación.
         */
        return "Java2D/OpenGL";
    }


    public record Result(
            String adapterId,
            String vendor,
            String renderer,
            String version,
            int major,
            int minor) {

        public boolean isOpenGL43OrNewer() {

            return major > 4
                    || (major == 4
                    && minor >= 3);
        }
    }
}
