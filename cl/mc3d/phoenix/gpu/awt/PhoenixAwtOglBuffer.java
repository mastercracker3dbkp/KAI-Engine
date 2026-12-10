package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;
import cl.mc3d.phoenix.gpu.PhoenixGpuBuffer;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.awt.AlphaComposite;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.Transparency;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.awt.image.VolatileImage;
import java.nio.ByteBuffer;
import java.util.Objects;

/**
 * Primer recurso GPU real de Phoenix creado exclusivamente por
 * AWT/Java2D.
 *
 * IMPORTANTE:
 *
 * Esto NO es todavía un SSBO.
 *
 * Es una superficie acelerada OpenGL (normalmente FBOBJECT) administrada
 * por Java2D y usada en V5 para certificar:
 *
 *   create -> upload -> GPU surface -> readback
 *
 * sin binding directo a OpenGL.
 *
 * Para preservar bytes arbitrarios durante la certificación se empaquetan
 * tres bytes por pixel RGB opaco.
 */
final class PhoenixAwtOglBuffer
        implements PhoenixGpuBuffer {

    static final long MAX_V5_SURFACE_BYTES =
            16L * 1024L * 1024L;

    private static final int BYTES_PER_PIXEL =
            3;

    private static final int MAX_WIDTH =
            2048;

    private final long id;
    private final long sizeBytes;
    private final PhoenixGpuBufferUsage usage;
    private final String name;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;
    private final PhoenixAwtOglSurfaceInspector inspector;

    private final int width;
    private final int height;

    private volatile VolatileImage surface;
    private volatile boolean released;
    private volatile boolean initializedContent;
    private volatile boolean accelerated;

    private volatile PhoenixAwtOglSurfaceInspector.Result surfaceInfo;

    /*
     * V6.32.0: VolatileImage puede devolver IMAGE_RESTORED en validate().
     * En ese caso Java2D conserva el recurso pero NO su contenido. Se mantiene
     * un shadow exacto de los bytes para poder re-renderizar el recurso
     * acelerado antes de cualquier readback. El readback sigue realizándose
     * desde la superficie GPU; el shadow no se devuelve como resultado.
     */
    private byte[] shadowContent;
    private int restorationCount;


    PhoenixAwtOglBuffer(
            long id,
            long sizeBytes,
            PhoenixGpuBufferUsage usage,
            String name,
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gpuGateway,
            PhoenixAwtOglSurfaceInspector inspector) {

        if (id <= 0) {
            throw new IllegalArgumentException("id must be > 0");
        }

        if (sizeBytes < 0) {
            throw new IllegalArgumentException("sizeBytes < 0");
        }

        if (sizeBytes > MAX_V5_SURFACE_BYTES) {

            throw new IllegalArgumentException(
                    "V5 Java2D surface buffer is limited to "
                    + MAX_V5_SURFACE_BYTES
                    + " bytes; requested="
                    + sizeBytes);
        }

        this.id = id;
        this.sizeBytes = sizeBytes;
        this.usage = Objects.requireNonNull(usage, "usage");
        this.name = name != null ? name : "awt-surface-buffer-" + id;

        this.graphicsConfiguration =
                Objects.requireNonNull(
                        graphicsConfiguration,
                        "graphicsConfiguration");

        this.gpuGateway =
                Objects.requireNonNull(
                        gpuGateway,
                        "gpuGateway");

        this.inspector =
                Objects.requireNonNull(
                        inspector,
                        "inspector");

        long pixels =
                Math.max(
                        1L,
                        (sizeBytes + BYTES_PER_PIXEL - 1L)
                        / BYTES_PER_PIXEL);

        /*
         * V6.32.0: un PhoenixGpuBuffer es conceptualmente lineal. La
         * distribución cuadrada usada hasta V6.32.0 introducía múltiples
         * cambios de scanline incluso para buffers pequeños (96 bytes ->
         * 6x6). En la certificación V6.32.0 los únicos bytes corruptos
         * aparecieron dentro de esa representación 2D, sin restauraciones
         * de VolatileImage.
         *
         * Para el transporte byte-exacto se usa ahora una disposición
         * lineal por filas: primero se llena una fila de hasta MAX_WIDTH
         * pixels y sólo entonces se avanza a la siguiente. Así, 96 bytes
         * son 32 pixels -> 32x1, eliminando cualquier dependencia del
         * empaquetado respecto de cortes de scanline artificiales.
         */
        width =
                Math.toIntExact(
                        Math.min(
                                (long) MAX_WIDTH,
                                pixels));

        height =
                Math.toIntExact(
                        (pixels + width - 1L)
                        / width);

        createSurface();
    }


    // =========================================================
    // PhoenixGpuBuffer
    // =========================================================

    @Override
    public long id() {
        return id;
    }


    @Override
    public long sizeBytes() {
        return sizeBytes;
    }


    @Override
    public PhoenixGpuBufferUsage usage() {
        return usage;
    }


    @Override
    public String name() {
        return name;
    }


    @Override
    public boolean isReleased() {
        return released;
    }


    // =========================================================
    // V5 RESOURCE INFO
    // =========================================================

    boolean isAccelerated() {

        ensureAlive();

        return accelerated;
    }


    String surfaceTypeName() {

        ensureAlive();

        PhoenixAwtOglSurfaceInspector.Result info =
                surfaceInfo;

        return info != null
                ? info.surfaceTypeName()
                : "UNKNOWN";
    }


    int textureTarget() {

        ensureAlive();

        PhoenixAwtOglSurfaceInspector.Result info =
                surfaceInfo;

        return info != null
                ? info.textureTarget()
                : 0;
    }


    int width() {
        return width;
    }


    int height() {
        return height;
    }


    int restorationCount() {
        return restorationCount;
    }


    // =========================================================
    // DATA TRANSPORT
    // =========================================================

    synchronized void upload(
            long destinationOffset,
            ByteBuffer source) {

        ensureAlive();

        Objects.requireNonNull(
                source,
                "source");

        if (destinationOffset < 0) {

            throw new IllegalArgumentException(
                    "destinationOffset < 0");
        }

        ByteBuffer data =
                source.duplicate();

        long end =
                Math.addExact(
                        destinationOffset,
                        data.remaining());

        if (end > sizeBytes) {

            throw new IllegalArgumentException(
                    "Upload exceeds buffer "
                    + name);
        }

        byte[] payload;

        if (destinationOffset == 0
                && data.remaining() == sizeBytes) {

            payload =
                    new byte[
                            Math.toIntExact(
                                    sizeBytes)];

        } else if (initializedContent
                && shadowContent != null) {

            payload =
                    shadowContent.clone();

        } else {

            payload =
                    new byte[
                            Math.toIntExact(
                                    sizeBytes)];
        }

        data.get(
                payload,
                Math.toIntExact(
                        destinationOffset),
                data.remaining());

        uploadWhole(
                payload);

        shadowContent =
                payload.clone();

        initializedContent =
                true;
    }


    synchronized ByteBuffer download(
            long offset,
            long bytes) {

        ensureAlive();

        if (offset < 0
                || bytes < 0) {

            throw new IllegalArgumentException(
                    "offset/bytes must be >= 0");
        }

        long end =
                Math.addExact(
                        offset,
                        bytes);

        if (end > sizeBytes) {

            throw new IllegalArgumentException(
                    "Readback exceeds buffer "
                    + name);
        }

        byte[] all =
                initializedContent
                        ? downloadWhole()
                        : new byte[
                                Math.toIntExact(
                                        sizeBytes)];

        ByteBuffer result =
                ByteBuffer.allocate(
                        Math.toIntExact(
                                bytes));

        result.put(
                all,
                Math.toIntExact(
                        offset),
                Math.toIntExact(
                        bytes));

        result.flip();

        return result;
    }


    // =========================================================
    // RELEASE
    // =========================================================

    synchronized void release() {

        if (released) {
            return;
        }

        VolatileImage current =
                surface;

        surface =
                null;

        if (current != null) {
            current.flush();
        }

        shadowContent =
                null;

        initializedContent =
                false;

        released =
                true;
    }


    // =========================================================
    // SURFACE
    // =========================================================

    private void createSurface() {

        VolatileImage created =
                graphicsConfiguration
                        .createCompatibleVolatileImage(
                                width,
                                height,
                                Transparency.OPAQUE);

        if (created == null) {

            throw new IllegalStateException(
                    "Java2D could not create VolatileImage");
        }

        surface =
                created;

        validateSurface();

        accelerated =
                created.getCapabilities()
                        .isAccelerated();

        if (!accelerated) {

            created.flush();

            throw new IllegalStateException(
                    "Java2D created a non-accelerated surface; "
                    + "Phoenix refuses CPU fallback");
        }

        inspectSurface();

        if (surfaceInfo == null
                || !surfaceInfo.isTextureBacked()) {

            created.flush();

            throw new IllegalStateException(
                    "Java2D surface is accelerated but not an "
                    + "OpenGL TEXTURE/FBOBJECT: "
                    + (surfaceInfo != null
                            ? surfaceInfo.surfaceTypeName()
                            : "UNKNOWN"));
        }

        System.out.println(
                "[PHOENIX-GPU] surface.buffer.create"
                + " id="
                + id
                + " bytes="
                + sizeBytes
                + " dimensions="
                + width
                + "x"
                + height
                + " accelerated="
                + accelerated
                + " type="
                + surfaceInfo.surfaceTypeName()
                + " textureTarget=0x"
                + Integer.toHexString(
                        surfaceInfo.textureTarget()));
    }


    private void inspectSurface() {

        Graphics2D graphics =
                surface.createGraphics();

        try {

            final PhoenixAwtOglSurfaceInspector.Result[] result =
                    new PhoenixAwtOglSurfaceInspector.Result[1];

            boolean entered =
                    gpuGateway.withSurfaceContext(
                            graphics,
                            () -> {

                                PhoenixAwtComputeContext.requireActive();

                                result[0] =
                                        inspector.inspect(
                                                graphics);
                            });

            if (!entered) {

                throw new IllegalStateException(
                        "Java2D refused OpenGL surface context");
            }

            surfaceInfo =
                    result[0];

        } finally {

            graphics.dispose();
        }
    }


    private boolean validateSurface() {

        VolatileImage current =
                surface;

        if (current == null) {

            throw new IllegalStateException(
                    "Surface already released");
        }

        int status =
                current.validate(
                        graphicsConfiguration);

        if (status
                == VolatileImage.IMAGE_INCOMPATIBLE) {

            current.flush();

            VolatileImage replacement =
                    graphicsConfiguration
                            .createCompatibleVolatileImage(
                                    width,
                                    height,
                                    Transparency.OPAQUE);

            if (replacement == null) {

                throw new IllegalStateException(
                        "Java2D could not recreate VolatileImage");
            }

            surface =
                    replacement;

            /*
             * Una superficie recién creada debe considerarse sin contenido
             * aun cuando validate() retorne IMAGE_OK.
             */
            replacement.validate(
                    graphicsConfiguration);

            accelerated =
                    replacement.getCapabilities()
                            .isAccelerated();

            inspectSurface();

            return true;
        }

        /*
         * IMAGE_RESTORED significa explícitamente que el contenido previo se
         * perdió y debe volver a renderizarse. V6.32.0 ignoraba este estado.
         */
        return status
                == VolatileImage.IMAGE_RESTORED;
    }



    private void uploadWhole(
            byte[] payload) {

        if (payload.length
                != sizeBytes) {

            throw new IllegalArgumentException(
                    "Payload size mismatch");
        }

        for (int attempt = 0;
                attempt < 3;
                attempt++) {

            validateSurface();

            BufferedImage staging =
                    new BufferedImage(
                            width,
                            height,
                            BufferedImage.TYPE_INT_RGB);

            int[] pixels =
                    ((DataBufferInt) staging
                            .getRaster()
                            .getDataBuffer())
                            .getData();

            pack(
                    payload,
                    pixels);

            Graphics2D graphics =
                    surface.createGraphics();

            try {

                graphics.setComposite(
                        AlphaComposite.Src);

                graphics.drawImage(
                        staging,
                        0,
                        0,
                        null);

                boolean entered =
                        gpuGateway.withSurfaceContext(
                                graphics,
                                () -> {

                                    PhoenixAwtComputeContext.requireActive();
                                });

                if (!entered) {

                    throw new IllegalStateException(
                            "Java2D refused GPU upload surface context");
                }

            } finally {

                graphics.dispose();
            }

            if (!surface.contentsLost()) {

                System.out.println(
                        "[PHOENIX-GPU] surface.buffer.upload"
                        + " id="
                        + id
                        + " bytes="
                        + payload.length
                        + " status=GPU");

                return;
            }
        }

        throw new IllegalStateException(
                "Java2D accelerated surface repeatedly lost during upload");
    }


    private byte[] downloadWhole() {

        for (int attempt = 0;
                attempt < 3;
                attempt++) {

            boolean hadContent =
                    initializedContent;

            byte[] restorePayload =
                    shadowContent != null
                            ? shadowContent.clone()
                            : null;

            boolean restored =
                    validateSurface();

            if (restored
                    && hadContent
                    && restorePayload != null) {

                restorationCount++;

                System.out.println(
                        "[PHOENIX-GPU] surface.buffer.restore"
                        + " id="
                        + id
                        + " count="
                        + restorationCount
                        + " action=REUPLOAD_SHADOW");

                /*
                 * Re-renderiza los bytes en la superficie acelerada y luego
                 * continúa con readback real desde GPU.
                 */
                uploadWhole(
                        restorePayload);

                initializedContent =
                        true;
            }

            /*
             * Flush/synchronize the destination surface first.
             */
            Graphics2D graphics =
                    surface.createGraphics();

            try {

                boolean entered =
                        gpuGateway.withSurfaceContext(
                                graphics,
                                () -> {

                                    PhoenixAwtComputeContext.requireActive();
                                });

                if (!entered) {

                    throw new IllegalStateException(
                            "Java2D refused GPU readback surface context");
                }

            } finally {

                graphics.dispose();
            }

            BufferedImage snapshot =
                    surface.getSnapshot();

            if (surface.contentsLost()) {

                System.out.println(
                        "[PHOENIX-GPU] surface.buffer.readback"
                        + " id="
                        + id
                        + " contentsLost=true retry="
                        + (attempt + 1));

                continue;
            }

            int[] pixels =
                    snapshot.getRGB(
                            0,
                            0,
                            width,
                            height,
                            null,
                            0,
                            width);

            byte[] payload =
                    new byte[
                            Math.toIntExact(
                                    sizeBytes)];

            unpack(
                    pixels,
                    payload);

            System.out.println(
                    "[PHOENIX-GPU] surface.buffer.readback"
                    + " id="
                    + id
                    + " bytes="
                    + payload.length
                    + " status=GPU");

            return payload;
        }

        throw new IllegalStateException(
                "Java2D accelerated surface repeatedly lost during readback");
    }


    private static void pack(
            byte[] payload,
            int[] pixels) {

        int source =
                0;

        for (int i = 0;
                i < pixels.length;
                i++) {

            int red =
                    source < payload.length
                            ? payload[source++] & 0xff
                            : 0;

            int green =
                    source < payload.length
                            ? payload[source++] & 0xff
                            : 0;

            int blue =
                    source < payload.length
                            ? payload[source++] & 0xff
                            : 0;

            pixels[i] =
                    (red << 16)
                    | (green << 8)
                    | blue;
        }
    }


    private static void unpack(
            int[] pixels,
            byte[] payload) {

        int target =
                0;

        for (int pixel : pixels) {

            if (target < payload.length) {
                payload[target++] =
                        (byte) ((pixel >>> 16) & 0xff);
            }

            if (target < payload.length) {
                payload[target++] =
                        (byte) ((pixel >>> 8) & 0xff);
            }

            if (target < payload.length) {
                payload[target++] =
                        (byte) (pixel & 0xff);
            }

            if (target >= payload.length) {
                return;
            }
        }
    }


    void ensureAlive() {

        if (released) {

            throw new IllegalStateException(
                    "GPU buffer already released: "
                    + name);
        }
    }
}
