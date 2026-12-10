package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.AlphaComposite;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.Transparency;
import java.awt.image.BufferedImage;
import java.awt.image.BufferedImageOp;
import java.awt.image.RescaleOp;
import java.awt.image.VolatileImage;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Objects;

/**
 * Certifica la infraestructura de shaders que YA pertenece al pipeline
 * OpenGL de AWT/Java2D.
 *
 * La prueba usa el camino interno de BufferedImageOp acelerado por Java2D:
 *
 * Graphics2D / OGLDrawImage
 *      -> OGLBufImgOps.renderImageWithOp(...)
 *      -> OGLBlitLoops
 *      -> OGLBufImgOps_EnableRescaleOp(...)
 *      -> fragment shader de Java2D
 *      -> superficie OpenGL FBO/TEXTURE administrada por AWT
 *
 * Phoenix no compila GLSL ni llama a OpenGL directamente.  La compilación,
 * selección y ejecución del fragment shader la realiza el backend OpenGL de
 * java.desktop.
 *
 * Esta certificación NO equivale todavía a soporte de compute shader/SSBO.
 */
public final class PhoenixAwtOglShaderProbe {

    private static final int WIDTH = 16;
    private static final int HEIGHT = 16;
    private static final int MAX_ACCELERATION_ATTEMPTS = 4;
    private static final int MAX_ACCEPTED_CHANNEL_DELTA = 2;

    private static final String OGL_BUF_IMG_OPS =
            "sun.java2d.opengl.OGLBufImgOps";

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;
    private final PhoenixAwtOglSurfaceInspector surfaceInspector;

    private final Method renderImageWithOp;
    private final Method getContextCapabilities;


    public PhoenixAwtOglShaderProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gpuGateway,
            PhoenixAwtOglSurfaceInspector surfaceInspector) {

        this.graphicsConfiguration =
                Objects.requireNonNull(
                        graphicsConfiguration,
                        "graphicsConfiguration");

        this.gpuGateway =
                Objects.requireNonNull(
                        gpuGateway,
                        "gpuGateway");

        this.surfaceInspector =
                Objects.requireNonNull(
                        surfaceInspector,
                        "surfaceInspector");

        try {

            Class<?> sunGraphics2D =
                    Class.forName(
                            "sun.java2d.SunGraphics2D");

            Class<?> oglBufImgOps =
                    Class.forName(
                            OGL_BUF_IMG_OPS);

            Method render =
                    oglBufImgOps.getDeclaredMethod(
                            "renderImageWithOp",
                            sunGraphics2D,
                            BufferedImage.class,
                            BufferedImageOp.class,
                            int.class,
                            int.class);

            if (!render.trySetAccessible()) {

                throw new IllegalStateException(
                        "Cannot access Java2D OGLBufImgOps.renderImageWithOp(). "
                        + "Keep --add-opens=java.desktop/sun.java2d.opengl=ALL-UNNAMED");
            }

            renderImageWithOp = render;

            Method caps =
                    graphicsConfiguration
                            .getClass()
                            .getMethod(
                                    "getContextCapabilities");

            if (!caps.trySetAccessible()) {

                throw new IllegalStateException(
                        "Cannot access Java2D OpenGL context capabilities");
            }

            getContextCapabilities = caps;

        } catch (ReflectiveOperationException ex) {

            throw new IllegalStateException(
                    "Java2D OpenGL shader infrastructure unavailable",
                    ex);
        }
    }


    /**
     * Ejecuta una operación RescaleOp por el camino OGLBufImgOps.
     *
     * El boolean retornado por OGLBufImgOps.renderImageWithOp() es la prueba
     * Java2D de que la operación fue aceptada por la ruta acelerada; si no
     * puede acelerarla, OpenJDK retorna false y su OGLDrawImage haría fallback.
     * Phoenix rechaza ese fallback durante esta certificación.
     */
    public Result certify() {

        String capabilities =
                queryCapabilities();

        boolean biopShaderCap =
                capabilities.contains(
                        "CAPS_BIOP_SHADER");

        if (!biopShaderCap) {

            return new Result(
                    false,
                    false,
                    false,
                    "UNAVAILABLE",
                    0,
                    0,
                    capabilities,
                    "Java2D OpenGL context does not expose CAPS_BIOP_SHADER");
        }

        BufferedImage source =
                createSourceImage();

        RescaleOp shaderOperation =
                new RescaleOp(
                        new float[]{0.50f, 0.75f, 0.25f},
                        new float[]{32.0f, 16.0f, 48.0f},
                        null);

        BufferedImage expected =
                shaderOperation.filter(
                        source,
                        null);

        VolatileImage destination =
                graphicsConfiguration
                        .createCompatibleVolatileImage(
                                WIDTH,
                                HEIGHT,
                                Transparency.OPAQUE);

        if (destination == null) {

            return new Result(
                    true,
                    false,
                    false,
                    "UNAVAILABLE",
                    0,
                    0,
                    capabilities,
                    "Java2D could not create shader destination surface");
        }

        try {

            if (!destination.getCapabilities().isAccelerated()) {

                return new Result(
                        true,
                        false,
                        false,
                        "SOFTWARE",
                        0,
                        0,
                        capabilities,
                        "Java2D destination is not accelerated");
            }

            Graphics2D graphics =
                    destination.createGraphics();

            try {

                graphics.setComposite(
                        AlphaComposite.Src);

                PhoenixAwtOglSurfaceInspector.Result surface =
                        inspectSurface(
                                graphics);

                if (surface == null
                        || !surface.isTextureBacked()) {

                    return new Result(
                            true,
                            true,
                            false,
                            surface != null
                                    ? surface.surfaceTypeName()
                                    : "UNKNOWN",
                            surface != null
                                    ? surface.textureTarget()
                                    : 0,
                            0,
                            capabilities,
                            "Destination is not Java2D OpenGL TEXTURE/FBOBJECT");
                }

                boolean acceleratedPath =
                        false;

                /*
                 * El primer draw fuerza la promoción/cache de source como
                 * textura OpenGL administrada por Java2D.  Después invocamos
                 * directamente OGLBufImgOps.renderImageWithOp() para obtener
                 * su boolean real de aceptación de la ruta shader.
                 */
                for (int attempt = 1;
                        attempt <= MAX_ACCELERATION_ATTEMPTS;
                        attempt++) {

                    graphics.drawImage(
                            source,
                            0,
                            0,
                            null);

                    flushSurface(
                            graphics);

                    acceleratedPath =
                            invokeRenderImageWithOp(
                                    graphics,
                                    source,
                                    shaderOperation);

                    if (acceleratedPath) {
                        break;
                    }
                }

                if (!acceleratedPath) {

                    return new Result(
                            true,
                            true,
                            false,
                            surface.surfaceTypeName(),
                            surface.textureTarget(),
                            0,
                            capabilities,
                            "OGLBufImgOps rejected accelerated shader path");
                }

                /*
                 * Asegura que el comando shader ya encolado por Java2D sea
                 * procesado antes del readback.
                 */
                flushSurface(
                        graphics);

                BufferedImage actual =
                        destination.getSnapshot();

                int maxDelta =
                        maxRgbDelta(
                                expected,
                                actual);

                boolean outputVerified =
                        maxDelta <= MAX_ACCEPTED_CHANNEL_DELTA;

                return new Result(
                        true,
                        true,
                        outputVerified,
                        surface.surfaceTypeName(),
                        surface.textureTarget(),
                        maxDelta,
                        capabilities,
                        outputVerified
                                ? "Java2D RescaleOp fragment shader path certified"
                                : "Shader output differs from Java2D CPU reference");

            } finally {

                graphics.dispose();
            }

        } finally {

            destination.flush();
        }
    }


    private String queryCapabilities() {

        try {

            Object value =
                    getContextCapabilities.invoke(
                            graphicsConfiguration);

            if (value == null) {
                return "";
            }

            return value.toString();

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot access Java2D context capabilities",
                    ex);

        } catch (InvocationTargetException ex) {

            throw propagate(
                    "Java2D context capability query failed",
                    ex.getCause());
        }
    }


    private PhoenixAwtOglSurfaceInspector.Result inspectSurface(
            Graphics2D graphics) {

        final PhoenixAwtOglSurfaceInspector.Result[] result =
                new PhoenixAwtOglSurfaceInspector.Result[1];

        boolean entered =
                gpuGateway.withSurfaceContext(
                        graphics,
                        () -> {

                            PhoenixAwtComputeContext.requireActive();

                            result[0] =
                                    surfaceInspector.inspect(
                                            graphics);
                        });

        if (!entered) {

            throw new IllegalStateException(
                    "Java2D refused OpenGL shader destination context");
        }

        return result[0];
    }


    private void flushSurface(
            Graphics2D graphics) {

        boolean entered =
                gpuGateway.withSurfaceContext(
                        graphics,
                        PhoenixAwtComputeContext::requireActive);

        if (!entered) {

            throw new IllegalStateException(
                    "Java2D refused OpenGL shader surface synchronization");
        }
    }


    private boolean invokeRenderImageWithOp(
            Graphics2D graphics,
            BufferedImage source,
            BufferedImageOp operation) {

        try {

            Object value =
                    renderImageWithOp.invoke(
                            null,
                            graphics,
                            source,
                            operation,
                            0,
                            0);

            return Boolean.TRUE.equals(
                    value);

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot invoke Java2D OGLBufImgOps shader path",
                    ex);

        } catch (InvocationTargetException ex) {

            throw propagate(
                    "Java2D OGLBufImgOps shader path failed",
                    ex.getCause());
        }
    }


    private static BufferedImage createSourceImage() {

        BufferedImage image =
                new BufferedImage(
                        WIDTH,
                        HEIGHT,
                        BufferedImage.TYPE_INT_RGB);

        for (int y = 0;
                y < HEIGHT;
                y++) {

            for (int x = 0;
                    x < WIDTH;
                    x++) {

                int red =
                        (x * 13 + y * 7 + 31)
                        & 0xff;

                int green =
                        (x * 5 + y * 17 + 67)
                        & 0xff;

                int blue =
                        (x * 19 + y * 3 + 101)
                        & 0xff;

                image.setRGB(
                        x,
                        y,
                        (red << 16)
                        | (green << 8)
                        | blue);
            }
        }

        return image;
    }


    private static int maxRgbDelta(
            BufferedImage expected,
            BufferedImage actual) {

        int width =
                Math.min(
                        expected.getWidth(),
                        actual.getWidth());

        int height =
                Math.min(
                        expected.getHeight(),
                        actual.getHeight());

        int max =
                0;

        for (int y = 0;
                y < height;
                y++) {

            for (int x = 0;
                    x < width;
                    x++) {

                int e =
                        expected.getRGB(
                                x,
                                y);

                int a =
                        actual.getRGB(
                                x,
                                y);

                max =
                        Math.max(
                                max,
                                Math.abs(
                                        ((e >>> 16) & 0xff)
                                        - ((a >>> 16) & 0xff)));

                max =
                        Math.max(
                                max,
                                Math.abs(
                                        ((e >>> 8) & 0xff)
                                        - ((a >>> 8) & 0xff)));

                max =
                        Math.max(
                                max,
                                Math.abs(
                                        (e & 0xff)
                                        - (a & 0xff)));
            }
        }

        return max;
    }


    private static IllegalStateException propagate(
            String message,
            Throwable cause) {

        if (cause instanceof RuntimeException runtime) {
            throw runtime;
        }

        if (cause instanceof Error error) {
            throw error;
        }

        return new IllegalStateException(
                message,
                cause);
    }


    public record Result(
            boolean biopShaderCapability,
            boolean acceleratedSurface,
            boolean shaderOutputVerified,
            String surfaceType,
            int textureTarget,
            int maxRgbDelta,
            String contextCapabilities,
            String detail) {

        public boolean shaderPathCertified() {

            return biopShaderCapability
                    && acceleratedSurface
                    && shaderOutputVerified;
        }
    }
}
