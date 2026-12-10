package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.AlphaComposite;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.Transparency;
import java.awt.image.BufferedImage;
import java.awt.image.BufferedImageOp;
import java.awt.image.ByteLookupTable;
import java.awt.image.ConvolveOp;
import java.awt.image.Kernel;
import java.awt.image.LookupOp;
import java.awt.image.VolatileImage;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Objects;

/**
 * V6.32.0: certifica la familia completa de fragment shaders que Java2D 21
 * ya expone por OGLBufImgOps para BufferedImageOp.
 *
 * Familias certificadas en esta iteración:
 *
 *  - LookupOp      -> lookup-table shader
 *  - ConvolveOp 3x3 -> kernel shader de 9 coeficientes
 *  - ConvolveOp 5x5 -> kernel shader de 25 coeficientes
 *
 * RescaleOp ya fue certificado en V6.32.0 por PhoenixAwtOglShaderProbe.
 *
 * Todos los programas, uniforms, texturas auxiliares y ejecución pertenecen
 * al backend OpenGL de java.desktop. Phoenix no compila GLSL ni enlaza
 * OpenGL directamente.
 *
 * Esto amplía la superficie de cómputo fragment-shader reutilizable, pero
 * NO equivale a GL_COMPUTE_SHADER ni a SSBO.
 */
public final class PhoenixAwtOglShaderFamilyProbe {

    private static final int WIDTH = 32;
    private static final int HEIGHT = 32;
    private static final int MAX_ACCELERATION_ATTEMPTS = 4;
    private static final int MAX_ACCEPTED_CHANNEL_DELTA = 3;

    private static final String OGL_BUF_IMG_OPS =
            "sun.java2d.opengl.OGLBufImgOps";

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;
    private final PhoenixAwtOglSurfaceInspector surfaceInspector;

    private final Method renderImageWithOp;
    private final Method getContextCapabilities;


    public PhoenixAwtOglShaderFamilyProbe(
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
                    "Java2D OpenGL shader-family infrastructure unavailable",
                    ex);
        }
    }


    public Result certify() {

        String capabilities =
                queryCapabilities();

        boolean biopShaderCap =
                capabilities.contains(
                        "CAPS_BIOP_SHADER");

        if (!biopShaderCap) {

            PrimitiveResult unavailable =
                    PrimitiveResult.unavailable(
                            "Java2D OpenGL context does not expose CAPS_BIOP_SHADER");

            return new Result(
                    false,
                    unavailable.withName("LOOKUP"),
                    unavailable.withName("CONVOLVE_3X3"),
                    unavailable.withName("CONVOLVE_5X5"),
                    capabilities);
        }

        BufferedImage source =
                createSourceImage();

        PrimitiveResult lookup =
                certifyPrimitive(
                        "LOOKUP",
                        source,
                        createLookupOp());

        PrimitiveResult convolve3x3 =
                certifyPrimitive(
                        "CONVOLVE_3X3",
                        source,
                        createConvolve3x3());

        PrimitiveResult convolve5x5 =
                certifyPrimitive(
                        "CONVOLVE_5X5",
                        source,
                        createConvolve5x5());

        return new Result(
                true,
                lookup,
                convolve3x3,
                convolve5x5,
                capabilities);
    }


    private PrimitiveResult certifyPrimitive(
            String name,
            BufferedImage source,
            BufferedImageOp operation) {

        BufferedImage expected =
                operation.filter(
                        source,
                        null);

        VolatileImage destination =
                graphicsConfiguration
                        .createCompatibleVolatileImage(
                                WIDTH,
                                HEIGHT,
                                Transparency.OPAQUE);

        if (destination == null) {

            return new PrimitiveResult(
                    name,
                    false,
                    false,
                    "UNAVAILABLE",
                    0,
                    0,
                    "Java2D could not create destination surface");
        }

        try {

            if (!destination.getCapabilities().isAccelerated()) {

                return new PrimitiveResult(
                        name,
                        false,
                        false,
                        "SOFTWARE",
                        0,
                        0,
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

                    return new PrimitiveResult(
                            name,
                            false,
                            false,
                            surface != null
                                    ? surface.surfaceTypeName()
                                    : "UNKNOWN",
                            surface != null
                                    ? surface.textureTarget()
                                    : 0,
                            0,
                            "Destination is not Java2D OpenGL TEXTURE/FBOBJECT");
                }

                boolean acceleratedPath =
                        false;

                for (int attempt = 1;
                        attempt <= MAX_ACCELERATION_ATTEMPTS;
                        attempt++) {

                    /*
                     * Fuerza/calfienta la caché de source como textura OpenGL
                     * administrada por Java2D antes de pedir la ruta BIOP.
                     */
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
                                    operation);

                    if (acceleratedPath) {
                        break;
                    }
                }

                if (!acceleratedPath) {

                    return new PrimitiveResult(
                            name,
                            false,
                            false,
                            surface.surfaceTypeName(),
                            surface.textureTarget(),
                            0,
                            "OGLBufImgOps rejected accelerated shader path");
                }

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

                return new PrimitiveResult(
                        name,
                        true,
                        outputVerified,
                        surface.surfaceTypeName(),
                        surface.textureTarget(),
                        maxDelta,
                        outputVerified
                                ? name + " Java2D fragment-shader path certified"
                                : name + " shader output differs from CPU reference");

            } finally {

                graphics.dispose();
            }

        } finally {

            destination.flush();
        }
    }


    private LookupOp createLookupOp() {

        byte[][] table =
                new byte[3][256];

        for (int i = 0;
                i < 256;
                i++) {

            int red =
                    Math.min(
                            255,
                            (i * 3) / 4 + 32);

            int green =
                    255 - i;

            int blue =
                    Math.min(
                            255,
                            (i * i + 127) / 255);

            table[0][i] =
                    (byte) red;

            table[1][i] =
                    (byte) green;

            table[2][i] =
                    (byte) blue;
        }

        return new LookupOp(
                new ByteLookupTable(
                        0,
                        table),
                null);
    }


    private ConvolveOp createConvolve3x3() {

        float[] kernel =
                new float[]{
                        0.0f, 0.125f, 0.0f,
                        0.125f, 0.5f, 0.125f,
                        0.0f, 0.125f, 0.0f
                };

        return new ConvolveOp(
                new Kernel(
                        3,
                        3,
                        kernel),
                ConvolveOp.EDGE_NO_OP,
                null);
    }


    private ConvolveOp createConvolve5x5() {

        int[] gaussian =
                new int[]{
                        1, 4, 6, 4, 1,
                        4, 16, 24, 16, 4,
                        6, 24, 36, 24, 6,
                        4, 16, 24, 16, 4,
                        1, 4, 6, 4, 1
                };

        float[] kernel =
                new float[gaussian.length];

        for (int i = 0;
                i < gaussian.length;
                i++) {

            kernel[i] =
                    gaussian[i] / 256.0f;
        }

        return new ConvolveOp(
                new Kernel(
                        5,
                        5,
                        kernel),
                ConvolveOp.EDGE_NO_OP,
                null);
    }


    private String queryCapabilities() {

        try {

            Object value =
                    getContextCapabilities.invoke(
                            graphicsConfiguration);

            return value != null
                    ? value.toString()
                    : "";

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
                    "Java2D refused OpenGL shader-family destination context");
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
                    "Java2D refused OpenGL shader-family surface synchronization");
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
                    "Cannot invoke Java2D OGLBufImgOps shader-family path",
                    ex);

        } catch (InvocationTargetException ex) {

            throw propagate(
                    "Java2D OGLBufImgOps shader-family path failed",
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
                        (x * 11 + y * 7 + 29)
                        & 0xff;

                int green =
                        (x * 5 + y * 17 + 61)
                        & 0xff;

                int blue =
                        (x * 19 + y * 3 + 103)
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


    public record PrimitiveResult(
            String name,
            boolean acceleratedPathAccepted,
            boolean outputVerified,
            String surfaceType,
            int textureTarget,
            int maxRgbDelta,
            String detail) {

        static PrimitiveResult unavailable(
                String detail) {

            return new PrimitiveResult(
                    "UNAVAILABLE",
                    false,
                    false,
                    "UNAVAILABLE",
                    0,
                    0,
                    detail);
        }


        PrimitiveResult withName(
                String newName) {

            return new PrimitiveResult(
                    newName,
                    acceleratedPathAccepted,
                    outputVerified,
                    surfaceType,
                    textureTarget,
                    maxRgbDelta,
                    detail);
        }


        public boolean certified() {

            return acceleratedPathAccepted
                    && outputVerified;
        }
    }


    public record Result(
            boolean biopShaderCapability,
            PrimitiveResult lookup,
            PrimitiveResult convolve3x3,
            PrimitiveResult convolve5x5,
            String contextCapabilities) {

        public int certifiedCount() {

            int count = 0;

            if (lookup.certified()) {
                count++;
            }

            if (convolve3x3.certified()) {
                count++;
            }

            if (convolve5x5.certified()) {
                count++;
            }

            return count;
        }


        public int primitiveCount() {

            return 3;
        }


        public boolean allCertified() {

            return biopShaderCapability
                    && certifiedCount() == primitiveCount();
        }
    }
}
