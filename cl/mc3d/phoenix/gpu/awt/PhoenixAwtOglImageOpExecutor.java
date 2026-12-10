package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.AlphaComposite;
import java.awt.Graphics2D;
import java.awt.GraphicsConfiguration;
import java.awt.RenderingHints;
import java.awt.Transparency;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.awt.image.BufferedImageOp;
import java.awt.image.VolatileImage;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.Objects;

/**
 * Ejecuta PhoenixAwtGpuOp por las rutas OpenGL soportadas de Java2D.
 *
 * V6.32.0 deshabilita la invocación directa FBO/RTT -> BufferedImageOp -> FBO.
 * V6.32.0 demostró que forzar OGLBlitLoops.IsoBlit() con un BufferedImageOp
 * sobre una fuente FBO/RTT puede terminar en código nativo de awt.dll.
 *
 * Rutas mantenidas:
 *   BufferedImage -> Java2D managed TEXTURE -> OGLBufImgOps -> FBO
 *   FBO/RTT -> Graphics2D.drawImage(VolatileImage) -> FBO/RTT
 *
 * La composición multi-BIOP vuelve al HOST_BRIDGE seguro hasta que Phoenix
 * extienda la ruta Java2D interna para una fuente RTT de forma soportada.
 */
final class PhoenixAwtOglImageOpExecutor {

    static final int MAX_ACCEPTED_STAGE_DELTA = 3;

    private static final int MAX_ACCELERATION_ATTEMPTS = 4;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;
    private final PhoenixAwtOglSurfaceInspector surfaceInspector;
    private final Method renderImageWithOp;


    PhoenixAwtOglImageOpExecutor(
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
                            "sun.java2d.opengl.OGLBufImgOps");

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

            renderImageWithOp =
                    render;

        } catch (ReflectiveOperationException ex) {

            throw new IllegalStateException(
                    "Java2D OpenGL image-op executor unavailable",
                    ex);
        }
    }


    /**
     * Ruta de una sola etapa con readback inmediato.
     * Se mantiene para las certificaciones unitarias V5.1/V5.2.
     */
    StageExecution execute(
            BufferedImage source,
            PhoenixAwtGpuOp operation) {

        Objects.requireNonNull(
                source,
                "source");

        Objects.requireNonNull(
                operation,
                "operation");

        BufferedImage expected =
                operation.operation()
                        .filter(
                                source,
                                null);

        ResidentStageExecution resident =
                executeFirstResident(
                        source,
                        operation);

        if (!resident.certified()) {

            return StageExecution.failed(
                    operation,
                    resident.detail());
        }

        ResidentSurface result =
                resident.output();

        try {

            BufferedImage actual =
                    snapshot(
                            result);

            int maxDelta =
                    maxRgbDelta(
                            expected,
                            actual);

            boolean verified =
                    maxDelta <= MAX_ACCEPTED_STAGE_DELTA;

            return new StageExecution(
                    operation.name(),
                    operation.type(),
                    true,
                    verified,
                    result.surface().surfaceTypeName(),
                    result.surface().textureTarget(),
                    maxDelta,
                    actual,
                    verified
                            ? operation.name() + " accelerated Java2D stage certified"
                            : operation.name() + " output differs from CPU reference");

        } finally {

            result.close();
        }
    }


    /**
     * Primera etapa residente. La fuente inicial sigue siendo BufferedImage,
     * porque OGLBufImgOps es la puerta Java2D que crea/cachea su TEXTURE.
     * La salida queda viva como FBO y NO se lee al host.
     */
    ResidentStageExecution executeFirstResident(
            BufferedImage source,
            PhoenixAwtGpuOp operation) {

        Objects.requireNonNull(
                source,
                "source");

        Objects.requireNonNull(
                operation,
                "operation");

        ResidentSurface destination =
                createResidentSurface(
                        source.getWidth(),
                        source.getHeight());

        try {

            Graphics2D graphics =
                    destination.image()
                            .createGraphics();

            try {

                graphics.setComposite(
                        AlphaComposite.Src);

                boolean acceleratedPath =
                        false;

                for (int attempt = 1;
                        attempt <= MAX_ACCELERATION_ATTEMPTS;
                        attempt++) {

                    /*
                     * Calienta la caché Java2D de la fuente como TEXTURE.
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
                                    operation.operation());

                    if (acceleratedPath) {
                        break;
                    }
                }

                if (!acceleratedPath) {

                    destination.close();

                    return ResidentStageExecution.failed(
                            operation,
                            "OGLBufImgOps rejected accelerated first-stage path");
                }

                return new ResidentStageExecution(
                        operation.name(),
                        operation.type(),
                        true,
                        destination.surface().surfaceTypeName(),
                        destination.surface().textureTarget(),
                        destination,
                        operation.name()
                        + " queued HOST_TEXTURE->FBO by OGLBufImgOps");

            } finally {

                graphics.dispose();
            }

        } catch (RuntimeException | Error ex) {

            destination.close();
            throw ex;
        }
    }


    /**
     * V6.32.0 GPU-first: calienta/cachea varias fuentes BufferedImage como
     * TEXTURE Java2D usando un unico destino FBO y un unico flush del lote.
     * Esto conserva la puerta stock AWT/OGLBufImgOps y evita sincronizar una
     * vez por BIOP cuando varias operaciones independientes pertenecen al
     * mismo batch.
     */
    SourceBatchWarmup warmSourcesBatch(
            BufferedImage[] sources,
            int columns) {
        return warmSourcesBatch(sources, columns, 1);
    }


    /**
     * V6.32.0: repeat the managed-image warmup for freshly-created large
     * matrix textures.  SurfaceDataProxy promotion is demand driven; a single
     * draw/flush was enough for the persistent 16-row sources, but V6.32.0
     * creates a new matrix-wide BufferedImage for every chunk and the first
     * OGLBufImgOps lookup could still see the software surface.
     */
    private SourceBatchWarmup warmSourcesBatch(
            BufferedImage[] sources,
            int columns,
            int passes) {

        Objects.requireNonNull(sources, "sources");
        if (sources.length == 0) {
            return new SourceBatchWarmup(true, 0, 0, "empty source warmup batch");
        }
        if (columns <= 0) {
            throw new IllegalArgumentException("warmup columns must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException("all warmup sources must have equal dimensions");
            }
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        ResidentSurface warmAtlas = createResidentSurface(
                tileWidth * atlasColumns, tileHeight * atlasRows);
        Graphics2D graphics = warmAtlas.image().createGraphics();
        int warmPasses = Math.max(1, passes);
        int flushes = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int pass = 0; pass < warmPasses; pass++) {
                for (int i = 0; i < sources.length; i++) {
                    int x = (i % atlasColumns) * tileWidth;
                    int y = (i / atlasColumns) * tileHeight;
                    boolean drawn = graphics.drawImage(
                            sources[i], x, y, tileWidth, tileHeight, null);
                    if (!drawn) {
                        return new SourceBatchWarmup(
                                false, i, flushes,
                                "Java2D did not complete source warmup draw index=" + i
                                + " pass=" + (pass + 1));
                    }
                }
                /* Force SurfaceDataProxy promotion/cache before the next pass. */
                flushSurface(graphics);
                flushes++;
                if (warmAtlas.image().contentsLost()) {
                    return new SourceBatchWarmup(
                            false, sources.length, flushes,
                            "source warmup FBO contents lost after pass=" + (pass + 1));
                }
            }
            return new SourceBatchWarmup(
                    true, sources.length, flushes,
                    "batch source TEXTURE warmup passes=" + warmPasses
                    + " atlas=" + atlasColumns + "x" + atlasRows);
        } finally {
            graphics.dispose();
            warmAtlas.close();
        }
    }


    /**
     * V6.32.0: primera etapa cuando la fuente ya fue calentada por
     * warmSourcesBatch(). No fuerza drawImage+flush por stage. Si Java2D
     * rechaza el acceso preparado, vuelve a la ruta V6.32.0 certificada.
     */
    PreparedResidentStageExecution executeFirstResidentPrepared(
            BufferedImage source,
            PhoenixAwtGpuOp operation) {

        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(operation, "operation");

        ResidentSurface destination = createResidentSurface(
                source.getWidth(), source.getHeight());
        try {
            Graphics2D graphics = destination.image().createGraphics();
            try {
                graphics.setComposite(AlphaComposite.Src);
                boolean acceleratedPath = invokeRenderImageWithOp(
                        graphics, source, operation.operation());
                if (acceleratedPath) {
                    return new PreparedResidentStageExecution(
                            new ResidentStageExecution(
                                    operation.name(), operation.type(), true,
                                    destination.surface().surfaceTypeName(),
                                    destination.surface().textureTarget(),
                                    destination,
                                    operation.name()
                                    + " queued PREWARMED_TEXTURE->FBO by OGLBufImgOps"),
                            false);
                }
            } finally {
                graphics.dispose();
            }
        } catch (RuntimeException | Error ex) {
            destination.close();
            throw ex;
        }

        destination.close();
        return new PreparedResidentStageExecution(
                executeFirstResident(source, operation),
                true);
    }


    /**
     * V6.32.0 GPU-first: all independent HOST_TEXTURE -> OGLBufImgOps
     * submissions in the batch target one shared atlas FBO directly. This
     * removes the per-stage destination FBO allocation and the later
     * FBO->atlas resident copies used by V6.32.0/71. Sources are still
     * ordinary managed BufferedImage/TEXTURE objects, so the certified stock
     * Java2D BIOP source boundary remains unchanged.
     *
     * One source-cache warmup flush plus one atlas flush are used for the
     * whole batch. The final getSnapshot() is the single host readback.
     */
    DirectAtlasExecution executePreparedBatchDirectAtlas(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty direct atlas batch");
        }
        if (columns <= 0) {
            throw new IllegalArgumentException("direct atlas columns must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException("all direct-atlas sources must have equal dimensions");
            }
        }

        /* Warm each distinct BufferedImage only once even when pos/neg passes
         * share the same packed-G3 source object. */
        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "direct atlas source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        ResidentSurface atlas = createResidentSurface(
                tileWidth * atlasColumns, tileHeight * atlasRows);
        Graphics2D graphics = atlas.image().createGraphics();
        int submitted = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                if (!accepted) {
                    return new DirectAtlasExecution(
                            false, null, submitted, 0, tileWidth, tileHeight,
                            atlasColumns, atlasRows, warmup.flushes(), 0,
                            "OGLBufImgOps rejected direct-atlas submission index=" + i);
                }
                submitted++;
            }

            /* One queue/context synchronization for every BIOP in the atlas. */
            flushSurface(graphics);
            if (atlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0, tileWidth, tileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "direct atlas FBO contents lost after queue flush");
            }

            BufferedImage image = atlas.image().getSnapshot();
            return new DirectAtlasExecution(
                    true, image, submitted, 1, tileWidth, tileHeight,
                    atlasColumns, atlasRows, warmup.flushes(), 1,
                    "PREWARMED_TEXTURE BIOPs -> single shared atlas FBO; "
                    + "uniqueSources=" + uniqueCount
                    + " submissions=" + submitted
                    + " warmFlushes=" + warmup.flushes()
                    + " atlasFlushes=1 surface=" + atlas.surface().surfaceTypeName()
                    + " target=0x" + Integer.toHexString(atlas.surface().textureTarget()));
        } finally {
            graphics.dispose();
            atlas.close();
        }
    }


    /**
     * V6.32.0: direct-atlas BIOP submission followed by GPU-resident 5:1
     * centre compaction.  Each 5x5 logical tile contributes only its centre
     * pixel to KAI; compacting before getSnapshot() cuts host readback by 25x
     * while preserving the AWT/Java2D-only GPU boundary.
     */
    DirectAtlasExecution executePreparedBatchDirectAtlasCompactedCenters(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns,
            int centerStride) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty compact direct atlas batch");
        }
        if (columns <= 0 || centerStride <= 0) {
            throw new IllegalArgumentException("columns/centerStride must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        if ((tileWidth % centerStride) != 0 || (tileHeight % centerStride) != 0) {
            throw new IllegalArgumentException(
                    "source dimensions must be divisible by centerStride");
        }
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException(
                        "all compact direct-atlas sources must have equal dimensions");
            }
        }

        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "compact direct atlas source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        ResidentSurface fullAtlas = createResidentSurface(
                tileWidth * atlasColumns, tileHeight * atlasRows);
        Graphics2D graphics = fullAtlas.image().createGraphics();
        int submitted = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                int recoveryPasses = 0;
                while (!accepted && recoveryPasses < MAX_ACCELERATION_ATTEMPTS) {
                    /*
                     * Fresh matrix-wide BufferedImages can still miss the
                     * managed TEXTURE on the first source lookup. Re-touch the
                     * same source through Java2D and retry without leaving the
                     * AWT/OpenGL boundary.
                     */
                    SourceBatchWarmup retryWarmup = warmSourcesBatch(
                            new BufferedImage[]{sources[i]}, 1, 1);
                    if (!retryWarmup.certified()) {
                        break;
                    }
                    recoveryPasses++;
                    accepted = invokeRenderImageWithOp(
                            graphics, sources[i], operations[i].operation(), x, y);
                }
                if (!accepted) {
                    fullAtlas.close();
                    return new DirectAtlasExecution(
                            false, null, submitted, 0, 0, 0,
                            atlasColumns, atlasRows, warmup.flushes() + recoveryPasses, 0,
                            "OGLBufImgOps rejected compact direct-atlas submission index=" + i
                            + " after initialWarmPasses=" + warmup.flushes()
                            + " recoveryPasses=" + recoveryPasses
                            + " source=" + tileWidth + "x" + tileHeight
                            + " atlas=" + (tileWidth * atlasColumns) + "x"
                            + (tileHeight * atlasRows));
                }
                submitted++;
            }
            flushSurface(graphics);
            if (fullAtlas.image().contentsLost()) {
                fullAtlas.close();
                return new DirectAtlasExecution(
                        false, null, submitted, 0, 0, 0,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "full direct-atlas FBO contents lost before compaction");
            }
        } finally {
            graphics.dispose();
        }

        int compactTileWidth = tileWidth / centerStride;
        int compactTileHeight = tileHeight / centerStride;
        ResidentSurface compactAtlas = createResidentSurface(
                compactTileWidth * atlasColumns,
                compactTileHeight * atlasRows);
        Graphics2D compactGraphics = compactAtlas.image().createGraphics();
        try {
            compactGraphics.setComposite(AlphaComposite.Src);
            compactGraphics.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);

            for (int i = 0; i < sources.length; i++) {
                int srcX = (i % atlasColumns) * tileWidth;
                int srcY = (i / atlasColumns) * tileHeight;
                int dstX = (i % atlasColumns) * compactTileWidth;
                int dstY = (i / atlasColumns) * compactTileHeight;
                boolean drawn = compactGraphics.drawImage(
                        fullAtlas.image(),
                        dstX, dstY,
                        dstX + compactTileWidth, dstY + compactTileHeight,
                        srcX, srcY,
                        srcX + tileWidth, srcY + tileHeight,
                        null);
                if (!drawn) {
                    BufferedImage fullSnapshot = fullAtlas.image().getSnapshot();
                    BufferedImage hostCompact = compactCentersOnHost(
                            fullSnapshot, tileWidth, tileHeight, atlasColumns, atlasRows, centerStride);
                    return new DirectAtlasExecution(
                            true, hostCompact, submitted, 1,
                            compactTileWidth, compactTileHeight,
                            atlasColumns, atlasRows, warmup.flushes(), 1,
                            "GPU BIOP atlas certified; GPU centre-compaction drawImage incomplete at index="
                            + i + "; HOST_CENTER_COMPACTION_FALLBACK readback=full-atlas");
                }
            }
            flushSurface(compactGraphics);
            if (fullAtlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 2,
                        "full BIOP FBO contents lost during centre compaction");
            }
            if (compactAtlas.image().contentsLost()) {
                BufferedImage fullSnapshot = fullAtlas.image().getSnapshot();
                BufferedImage hostCompact = compactCentersOnHost(
                        fullSnapshot, tileWidth, tileHeight, atlasColumns, atlasRows, centerStride);
                return new DirectAtlasExecution(
                        true, hostCompact, submitted, 1,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 2,
                        "GPU BIOP atlas certified; compact FBO contents lost; "
                        + "HOST_CENTER_COMPACTION_FALLBACK readback=full-atlas");
            }

            BufferedImage image = compactAtlas.image().getSnapshot();
            return new DirectAtlasExecution(
                    true, image, submitted, 1,
                    compactTileWidth, compactTileHeight,
                    atlasColumns, atlasRows,
                    warmup.flushes(), 2,
                    "PREWARMED_TEXTURE BIOPs -> shared full FBO -> GPU nearest-neighbour "
                    + centerStride + ":1 centre compaction -> single compact snapshot; "
                    + "uniqueSources=" + uniqueCount
                    + " submissions=" + submitted
                    + " fullTile=" + tileWidth + "x" + tileHeight
                    + " compactTile=" + compactTileWidth + "x" + compactTileHeight
                    + " warmFlushes=" + warmup.flushes()
                    + " atlasFlushes=2");
        } finally {
            compactGraphics.dispose();
            compactAtlas.close();
            fullAtlas.close();
        }
    }


    /**
     * V6.32.0: physically phase-calibrated GPU centre compaction.
     *
     * Unlike the legacy rectangle-scale path, this applies one global
     * FBO->FBO nearest-neighbour affine transform to the entire regular atlas.
     * phaseX/phaseY are measured on the active Java2D/OpenGL stack before
     * production use.  The arithmetic remains in the ConvolveOp fragment path;
     * this method only reduces the readback surface.
     */
    DirectAtlasExecution executePreparedBatchDirectAtlasCompactedCentersPhased(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns,
            int centerStride,
            int phaseX,
            int phaseY) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty phased compact direct atlas batch");
        }
        if (columns <= 0 || centerStride <= 0) {
            throw new IllegalArgumentException("columns/centerStride must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        if ((tileWidth % centerStride) != 0 || (tileHeight % centerStride) != 0) {
            throw new IllegalArgumentException(
                    "source dimensions must be divisible by centerStride");
        }
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException(
                        "all phased compact direct-atlas sources must have equal dimensions");
            }
        }

        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "phased compact direct atlas source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        ResidentSurface fullAtlas = createResidentSurface(
                tileWidth * atlasColumns, tileHeight * atlasRows);
        Graphics2D graphics = fullAtlas.image().createGraphics();
        int submitted = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                int recoveryPasses = 0;
                while (!accepted && recoveryPasses < MAX_ACCELERATION_ATTEMPTS) {
                    SourceBatchWarmup retryWarmup = warmSourcesBatch(
                            new BufferedImage[]{sources[i]}, 1, 1);
                    if (!retryWarmup.certified()) {
                        break;
                    }
                    recoveryPasses++;
                    accepted = invokeRenderImageWithOp(
                            graphics, sources[i], operations[i].operation(), x, y);
                }
                if (!accepted) {
                    fullAtlas.close();
                    return new DirectAtlasExecution(
                            false, null, submitted, 0, 0, 0,
                            atlasColumns, atlasRows, warmup.flushes() + recoveryPasses, 0,
                            "OGLBufImgOps rejected phased compact direct-atlas submission index=" + i
                            + " phase=" + phaseX + "," + phaseY);
                }
                submitted++;
            }
            flushSurface(graphics);
            if (fullAtlas.image().contentsLost()) {
                fullAtlas.close();
                return new DirectAtlasExecution(
                        false, null, submitted, 0, 0, 0,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "full direct-atlas FBO contents lost before phased compaction");
            }
        } finally {
            graphics.dispose();
        }

        int compactTileWidth = tileWidth / centerStride;
        int compactTileHeight = tileHeight / centerStride;
        ResidentSurface compactAtlas = createResidentSurface(
                compactTileWidth * atlasColumns,
                compactTileHeight * atlasRows);
        Graphics2D compactGraphics = compactAtlas.image().createGraphics();
        try {
            compactGraphics.setComposite(AlphaComposite.Src);
            compactGraphics.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);

            AffineTransform tx = new AffineTransform();
            tx.scale(1.0 / centerStride, 1.0 / centerStride);
            tx.translate(-phaseX, -phaseY);
            boolean drawn = compactGraphics.drawImage(fullAtlas.image(), tx, null);
            if (!drawn) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "phased GPU centre-compaction drawImage incomplete phase="
                        + phaseX + "," + phaseY);
            }
            flushSurface(compactGraphics);

            if (fullAtlas.image().contentsLost() || compactAtlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 2,
                        "phased GPU centre-compaction FBO contents lost phase="
                        + phaseX + "," + phaseY);
            }

            BufferedImage image = compactAtlas.image().getSnapshot();
            return new DirectAtlasExecution(
                    true, image, submitted, 1,
                    compactTileWidth, compactTileHeight,
                    atlasColumns, atlasRows,
                    warmup.flushes(), 2,
                    "V6.32.0 GLOBAL_5X1_BLOCK_AFFINE_COMPACTION phase="
                    + phaseX + "," + phaseY
                    + " stride=" + centerStride
                    + " uniqueSources=" + uniqueCount
                    + " submissions=" + submitted
                    + " fullTile=" + tileWidth + "x" + tileHeight
                    + " compactTile=" + compactTileWidth + "x" + compactTileHeight
                    + " atlasFlushes=2");
        } finally {
            compactGraphics.dispose();
            compactAtlas.close();
            fullAtlas.close();
        }
    }




    /**
     * V6.32.0 direct compact-raster path.
     *
     * The Java2D OGLBufImgOps entry point forwards the current Graphics2D
     * transform and clip to OGLBlitLoops.IsoBlit.  Instead of rendering the
     * ConvolveOp at full source size and compacting a second FBO afterwards,
     * this path renders the BIOP directly into the 5:1 compact destination.
     *
     * One compact destination fragment therefore corresponds to one sampled
     * source location.  The ConvolveOp still performs its 5x5 neighbourhood
     * gather in the stock Java2D OpenGL fragment shader, but fragments that
     * would have been discarded by the later compaction are never generated.
     *
     * phaseX/phaseY are physically probe-calibrated against the exact centres
     * from the full-size BIOP atlas.  This remains entirely inside
     * AWT/Java2D -> OGLBufImgOps -> OGLBlitLoops; no direct OpenGL binding is
     * introduced.
     */
    DirectAtlasExecution executePreparedBatchDirectCompactRasterPhased(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns,
            int centerStride,
            int phaseX,
            int phaseY) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty direct compact-raster batch");
        }
        if (columns <= 0 || centerStride <= 0) {
            throw new IllegalArgumentException("columns/centerStride must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        if ((tileWidth % centerStride) != 0 || (tileHeight % centerStride) != 0) {
            throw new IllegalArgumentException(
                    "source dimensions must be divisible by centerStride");
        }
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException(
                        "all direct compact-raster sources must have equal dimensions");
            }
        }

        final long directTotalStart = System.nanoTime();

        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        final long sourceWarmupStart = System.nanoTime();
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        final long sourceWarmupNanos = System.nanoTime() - sourceWarmupStart;
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "direct compact-raster source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        int compactTileWidth = tileWidth / centerStride;
        int compactTileHeight = tileHeight / centerStride;

        final long surfaceCreateStart = System.nanoTime();
        ResidentSurface compactAtlas = createResidentSurface(
                compactTileWidth * atlasColumns,
                compactTileHeight * atlasRows);
        Graphics2D graphics = compactAtlas.image().createGraphics();
        final long surfaceCreateNanos = System.nanoTime() - surfaceCreateStart;
        int submitted = 0;
        int recoveryPasses = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            graphics.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);

            // Preserve the device transform and concatenate the compute-space
            // reduction.  uiScale=1.0 is probe-required for this path.
            AffineTransform compactTx = new AffineTransform();
            compactTx.scale(1.0 / centerStride, 1.0 / centerStride);
            compactTx.translate(-phaseX, -phaseY);
            graphics.transform(compactTx);

            final long submitStart = System.nanoTime();
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                int localRecovery = 0;
                while (!accepted && localRecovery < MAX_ACCELERATION_ATTEMPTS) {
                    SourceBatchWarmup retryWarmup = warmSourcesBatch(
                            new BufferedImage[]{sources[i]}, 1, 1);
                    if (!retryWarmup.certified()) {
                        break;
                    }
                    localRecovery++;
                    recoveryPasses++;
                    accepted = invokeRenderImageWithOp(
                            graphics, sources[i], operations[i].operation(), x, y);
                }
                if (!accepted) {
                    return new DirectAtlasExecution(
                            false, null, submitted, 0,
                            compactTileWidth, compactTileHeight,
                            atlasColumns, atlasRows,
                            warmup.flushes() + recoveryPasses, 0,
                            "OGLBufImgOps rejected direct compact-raster submission index=" + i
                            + " phase=" + phaseX + "," + phaseY);
                }
                submitted++;
            }
            final long submitNanos = System.nanoTime() - submitStart;

            final long flushStart = System.nanoTime();
            flushSurface(graphics);
            final long flushNanos = System.nanoTime() - flushStart;
            if (compactAtlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows,
                        warmup.flushes() + recoveryPasses, 1,
                        "direct compact-raster FBO contents lost phase="
                        + phaseX + "," + phaseY);
            }

            final long snapshotStart = System.nanoTime();
            BufferedImage image = compactAtlas.image().getSnapshot();
            final long snapshotNanos = System.nanoTime() - snapshotStart;
            final long directTotalNanos = System.nanoTime() - directTotalStart;
            return new DirectAtlasExecution(
                    true, image, submitted, 1,
                    compactTileWidth, compactTileHeight,
                    atlasColumns, atlasRows,
                    warmup.flushes() + recoveryPasses, 1,
                    "V6.32.0 DIRECT_COMPACT_RASTER_5X1 phase="
                    + phaseX + "," + phaseY
                    + " stride=" + centerStride
                    + " uniqueSources=" + uniqueCount
                    + " submissions=" + submitted
                    + " sourceTile=" + tileWidth + "x" + tileHeight
                    + " destinationTile=" + compactTileWidth + "x" + compactTileHeight
                    + " atlasFlushes=1"
                    + " fullAtlasAllocated=false"
                    + " postAffineCompaction=false"
                    + String.format(java.util.Locale.ROOT,
                            " sourceWarmupMs=%.3f surfaceCreateMs=%.3f submitMs=%.3f flushMs=%.3f snapshotMs=%.3f directTotalMs=%.3f",
                            sourceWarmupNanos / 1_000_000.0,
                            surfaceCreateNanos / 1_000_000.0,
                            submitNanos / 1_000_000.0,
                            flushNanos / 1_000_000.0,
                            snapshotNanos / 1_000_000.0,
                            directTotalNanos / 1_000_000.0));
        } finally {
            graphics.dispose();
            compactAtlas.close();
        }
    }


    /**
     * V6.32.0 rational-grid compaction.
     *
     * HiDPI scales such as 1.25 are represented as a small exact fraction
     * (5/4 on the current Windows configuration). The compact destination is
     * padded to a multiple of the logical denominator, so each macro-cell has
     * an integer device extent (4 logical -> 5 physical). One nearest-neighbour
     * affine FBO->FBO draw then performs the 5:1 centre compaction for the
     * whole atlas. The final readback uses the same rational macro-grid.
     *
     * This is intentionally probe-gated. If the runtime does not reproduce the
     * exact full-atlas centres, callers fall back to the exact-strip path or to
     * the full atlas.
     */
    DirectAtlasExecution executePreparedBatchDirectAtlasCompactedCentersRationalGrid(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns,
            int centerStride) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty rational-grid compact direct atlas batch");
        }
        if (columns <= 0 || centerStride <= 0) {
            throw new IllegalArgumentException("columns/centerStride must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        if ((tileWidth % centerStride) != 0 || (tileHeight % centerStride) != 0) {
            throw new IllegalArgumentException(
                    "source dimensions must be divisible by centerStride");
        }
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException(
                        "all rational-grid direct-atlas sources must have equal dimensions");
            }
        }

        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "rational-grid compact direct atlas source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        int fullWidth = tileWidth * atlasColumns;
        int fullHeight = tileHeight * atlasRows;

        ResidentSurface fullAtlas = createResidentSurface(fullWidth, fullHeight);
        Graphics2D graphics = fullAtlas.image().createGraphics();
        int submitted = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                int recoveryPasses = 0;
                while (!accepted && recoveryPasses < MAX_ACCELERATION_ATTEMPTS) {
                    SourceBatchWarmup retryWarmup = warmSourcesBatch(
                            new BufferedImage[]{sources[i]}, 1, 1);
                    if (!retryWarmup.certified()) {
                        break;
                    }
                    recoveryPasses++;
                    accepted = invokeRenderImageWithOp(
                            graphics, sources[i], operations[i].operation(), x, y);
                }
                if (!accepted) {
                    fullAtlas.close();
                    return new DirectAtlasExecution(
                            false, null, submitted, 0, 0, 0,
                            atlasColumns, atlasRows, warmup.flushes() + recoveryPasses, 0,
                            "OGLBufImgOps rejected rational-grid direct-atlas submission index=" + i);
                }
                submitted++;
            }
            flushSurface(graphics);
            if (fullAtlas.image().contentsLost()) {
                fullAtlas.close();
                return new DirectAtlasExecution(
                        false, null, submitted, 0, 0, 0,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "full direct-atlas FBO contents lost before rational-grid compaction");
            }
        } finally {
            graphics.dispose();
        }

        final int center = centerStride / 2;
        final int compactTileWidth = tileWidth / centerStride;
        final int compactTileHeight = tileHeight / centerStride;
        final int compactWidth = compactTileWidth * atlasColumns;
        final int compactHeight = compactTileHeight * atlasRows;

        AffineTransform device = graphicsConfiguration.getDefaultTransform();
        RationalScale rx = rationalScale(Math.abs(device.getScaleX()));
        RationalScale ry = rationalScale(Math.abs(device.getScaleY()));
        int paddedCompactWidth = roundUpToQuantum(compactWidth, rx.logical());
        int paddedCompactHeight = roundUpToQuantum(compactHeight, ry.logical());

        ResidentSurface compactAtlas =
                createResidentSurface(paddedCompactWidth, paddedCompactHeight);
        Graphics2D cg = compactAtlas.image().createGraphics();
        try {
            cg.setComposite(AlphaComposite.Src);
            cg.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
            cg.setClip(0, 0, compactWidth, compactHeight);

            AffineTransform tx = new AffineTransform();
            tx.scale(1.0 / centerStride, 1.0 / centerStride);
            tx.translate(-center, -center);

            boolean drawn = cg.drawImage(fullAtlas.image(), tx, null);
            if (!drawn) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "rational-grid affine centre compaction did not complete");
            }
            flushSurface(cg);

            if (fullAtlas.image().contentsLost() || compactAtlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 2,
                        "FBO contents lost during rational-grid affine compaction");
            }

            BufferedImage padded = snapshotDevicePixelCenters(
                    compactAtlas, paddedCompactWidth, paddedCompactHeight);
            BufferedImage image = new BufferedImage(
                    compactWidth, compactHeight, BufferedImage.TYPE_INT_RGB);
            int[] compactPixels = padded.getRGB(
                    0, 0, compactWidth, compactHeight, null, 0, compactWidth);
            image.setRGB(
                    0, 0, compactWidth, compactHeight,
                    compactPixels, 0, compactWidth);

            return new DirectAtlasExecution(
                    true, image, submitted, 1,
                    compactTileWidth, compactTileHeight,
                    atlasColumns, atlasRows,
                    warmup.flushes(), 2,
                    "V6.32.0 RATIONAL_DEVICE_GRID_AFFINE_COMPACTION"
                    + " stride=" + centerStride
                    + " center=" + center
                    + " scaleX=" + rx.device() + "/" + rx.logical()
                    + " scaleY=" + ry.device() + "/" + ry.logical()
                    + " logicalQuantum=" + rx.logical() + "x" + ry.logical()
                    + " deviceQuantum=" + rx.device() + "x" + ry.device()
                    + " full=" + fullWidth + "x" + fullHeight
                    + " compact=" + compactWidth + "x" + compactHeight
                    + " paddedCompact=" + paddedCompactWidth + "x" + paddedCompactHeight
                    + " readbackReduction=" + (centerStride * centerStride) + "x"
                    + " atlasFlushes=2");
        } finally {
            cg.dispose();
            compactAtlas.close();
            fullAtlas.close();
        }
    }


    /**
     * V6.32.0: exact GPU centre gather using integer translation + clip.
     *
     * The full BIOP atlas is first compacted horizontally by copying only the
     * one-pixel-wide centre columns (1:1 FBO->FBO blits), then vertically by
     * copying only the one-pixel-high centre rows.  There is no interpolation,
     * affine resampling, host arithmetic, or intermediate readback.
     *
     * For stride=5 this preserves exactly pixels (2+5*x, 2+5*y) while reducing
     * the final snapshot area by 25x.
     */
    DirectAtlasExecution executePreparedBatchDirectAtlasCompactedCentersExactStrips(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int columns,
            int centerStride) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new DirectAtlasExecution(
                    true, null, 0, 0, 0, 0, 0, 0,
                    0, 0, "empty translation-clip compact direct atlas batch");
        }
        if (columns <= 0 || centerStride <= 0) {
            throw new IllegalArgumentException("columns/centerStride must be > 0");
        }

        BufferedImage first = Objects.requireNonNull(sources[0], "source[0]");
        int tileWidth = first.getWidth();
        int tileHeight = first.getHeight();
        if ((tileWidth % centerStride) != 0 || (tileHeight % centerStride) != 0) {
            throw new IllegalArgumentException(
                    "source dimensions must be divisible by centerStride");
        }
        for (int i = 0; i < sources.length; i++) {
            BufferedImage source = Objects.requireNonNull(sources[i], "source[" + i + "]");
            Objects.requireNonNull(operations[i], "operation[" + i + "]");
            if (source.getWidth() != tileWidth || source.getHeight() != tileHeight) {
                throw new IllegalArgumentException(
                        "all exact-strip compact direct-atlas sources must have equal dimensions");
            }
        }

        java.util.IdentityHashMap<BufferedImage, Boolean> seen =
                new java.util.IdentityHashMap<>();
        BufferedImage[] uniqueTmp = new BufferedImage[sources.length];
        int uniqueCount = 0;
        for (BufferedImage source : sources) {
            if (seen.put(source, Boolean.TRUE) == null) {
                uniqueTmp[uniqueCount++] = source;
            }
        }
        BufferedImage[] uniqueSources = java.util.Arrays.copyOf(uniqueTmp, uniqueCount);
        SourceBatchWarmup warmup = warmSourcesBatch(uniqueSources, columns);
        if (!warmup.certified()) {
            return new DirectAtlasExecution(
                    false, null, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0,
                    "translation-clip compact direct atlas source warmup failed; " + warmup.detail());
        }

        int atlasColumns = Math.min(columns, sources.length);
        int atlasRows = (sources.length + atlasColumns - 1) / atlasColumns;
        int fullWidth = tileWidth * atlasColumns;
        int fullHeight = tileHeight * atlasRows;

        ResidentSurface fullAtlas = createResidentSurface(fullWidth, fullHeight);
        Graphics2D graphics = fullAtlas.image().createGraphics();
        int submitted = 0;
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < sources.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean accepted = invokeRenderImageWithOp(
                        graphics, sources[i], operations[i].operation(), x, y);
                int recoveryPasses = 0;
                while (!accepted && recoveryPasses < MAX_ACCELERATION_ATTEMPTS) {
                    SourceBatchWarmup retryWarmup = warmSourcesBatch(
                            new BufferedImage[]{sources[i]}, 1, 1);
                    if (!retryWarmup.certified()) {
                        break;
                    }
                    recoveryPasses++;
                    accepted = invokeRenderImageWithOp(
                            graphics, sources[i], operations[i].operation(), x, y);
                }
                if (!accepted) {
                    fullAtlas.close();
                    return new DirectAtlasExecution(
                            false, null, submitted, 0, 0, 0,
                            atlasColumns, atlasRows, warmup.flushes() + recoveryPasses, 0,
                            "OGLBufImgOps rejected exact-strip direct-atlas submission index=" + i);
                }
                submitted++;
            }
            flushSurface(graphics);
            if (fullAtlas.image().contentsLost()) {
                fullAtlas.close();
                return new DirectAtlasExecution(
                        false, null, submitted, 0, 0, 0,
                        atlasColumns, atlasRows, warmup.flushes(), 1,
                        "full direct-atlas FBO contents lost before exact-strip gather");
            }
        } finally {
            graphics.dispose();
        }

        final int center = centerStride / 2;
        final int compactTileWidth = tileWidth / centerStride;
        final int compactTileHeight = tileHeight / centerStride;
        final int compactWidth = compactTileWidth * atlasColumns;
        final int compactHeight = compactTileHeight * atlasRows;

        ResidentSurface horizontal = createResidentSurface(compactWidth, fullHeight);
        Graphics2D hg = horizontal.image().createGraphics();
        try {
            hg.setComposite(AlphaComposite.Src);
            for (int dx = 0; dx < compactWidth; dx++) {
                int tileX = dx / compactTileWidth;
                int localX = dx % compactTileWidth;
                int sx = tileX * tileWidth + localX * centerStride + center;
                // V6.32.0: pure integer translation + clip.  Do not use the
                // srcRect/dstRect drawImage overload because Java2D may route
                // that overload through TransformBlit/resampling even for 1:1.
                hg.setClip(dx, 0, 1, fullHeight);
                boolean drawn = hg.drawImage(fullAtlas.image(), dx - sx, 0, null);
                if (!drawn) {
                    horizontal.close();
                    fullAtlas.close();
                    return new DirectAtlasExecution(
                            false, null, submitted, 0,
                            compactTileWidth, compactTileHeight,
                            atlasColumns, atlasRows, warmup.flushes(), 1,
                            "exact-strip horizontal FBO gather incomplete at column=" + dx);
                }
            }
            flushSurface(hg);
            if (fullAtlas.image().contentsLost() || horizontal.image().contentsLost()) {
                horizontal.close();
                fullAtlas.close();
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 2,
                        "FBO contents lost during exact-strip horizontal gather");
            }
        } finally {
            hg.dispose();
        }

        ResidentSurface compactAtlas = createResidentSurface(compactWidth, compactHeight);
        Graphics2D vg = compactAtlas.image().createGraphics();
        try {
            vg.setComposite(AlphaComposite.Src);
            for (int dy = 0; dy < compactHeight; dy++) {
                int tileY = dy / compactTileHeight;
                int localY = dy % compactTileHeight;
                int sy = tileY * tileHeight + localY * centerStride + center;
                // Same rule vertically: only translate, then clip the one-pixel row.
                vg.setClip(0, dy, compactWidth, 1);
                boolean drawn = vg.drawImage(horizontal.image(), 0, dy - sy, null);
                if (!drawn) {
                    return new DirectAtlasExecution(
                            false, null, submitted, 0,
                            compactTileWidth, compactTileHeight,
                            atlasColumns, atlasRows, warmup.flushes(), 2,
                            "exact-strip vertical FBO gather incomplete at row=" + dy);
                }
            }
            flushSurface(vg);

            if (fullAtlas.image().contentsLost()
                    || horizontal.image().contentsLost()
                    || compactAtlas.image().contentsLost()) {
                return new DirectAtlasExecution(
                        false, null, submitted, 0,
                        compactTileWidth, compactTileHeight,
                        atlasColumns, atlasRows, warmup.flushes(), 3,
                        "FBO contents lost during exact-strip vertical gather");
            }

            BufferedImage image = snapshotDevicePixelCenters(
                    compactAtlas, compactWidth, compactHeight);
            return new DirectAtlasExecution(
                    true, image, submitted, 1,
                    compactTileWidth, compactTileHeight,
                    atlasColumns, atlasRows,
                    warmup.flushes(), 3,
                    "V6.32.0 EXACT_STRIPS_RATIONAL_DEVICE_READBACK stride=" + centerStride
                    + " center=" + center
                    + " uniqueSources=" + uniqueCount
                    + " submissions=" + submitted
                    + " columnStrips=" + compactWidth
                    + " rowStrips=" + compactHeight
                    + " full=" + fullWidth + "x" + fullHeight
                    + " compact=" + compactWidth + "x" + compactHeight
                    + " readbackReduction=" + (centerStride * centerStride) + "x"
                    + " atlasFlushes=3");
        } finally {
            vg.dispose();
            compactAtlas.close();
            horizontal.close();
            fullAtlas.close();
        }
    }



    /** V6.32.0 host fallback only for centre compaction; arithmetic stays GPU. */
    /**
     * V6.32.0: read a HiDPI VolatileImage on a rational device grid without
     * forcing sun.java2d.uiScale globally.
     *
     * VolatileImage.getSnapshot() draws the accelerated image into a logical
     * 1x BufferedImage. On a 125% desktop that introduces a device->logical
     * resample and can move a compacted centre to its neighbour. Here the
     * destination BufferedImage is sized in physical pixels and its Graphics2D
     * receives the same default device transform as the accelerated source.
     * The GPU->host copy is therefore device-scale matched. We then select one
     * physical pixel at the centre of each logical output cell on the host.
     * This is readback/extraction only; it never computes a tensor dot.
     */
    private BufferedImage snapshotDevicePixelCenters(
            ResidentSurface surface,
            int logicalWidth,
            int logicalHeight) {

        AffineTransform device = graphicsConfiguration.getDefaultTransform();
        double scaleX = Math.abs(device.getScaleX());
        double scaleY = Math.abs(device.getScaleY());
        if (!(scaleX > 0.0) || !(scaleY > 0.0)) {
            scaleX = 1.0;
            scaleY = 1.0;
        }

        if (Math.abs(scaleX - 1.0) < 1.0e-9
                && Math.abs(scaleY - 1.0) < 1.0e-9) {
            return surface.image().getSnapshot();
        }

        int physicalWidth = Math.max(
                1, (int) Math.ceil(logicalWidth * scaleX));
        int physicalHeight = Math.max(
                1, (int) Math.ceil(logicalHeight * scaleY));

        BufferedImage physical = new BufferedImage(
                physicalWidth,
                physicalHeight,
                BufferedImage.TYPE_INT_RGB);
        Graphics2D pg = physical.createGraphics();
        try {
            pg.setComposite(AlphaComposite.Src);
            pg.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
            pg.setTransform(AffineTransform.getScaleInstance(scaleX, scaleY));
            boolean drawn = pg.drawImage(surface.image(), 0, 0, null);
            if (!drawn) {
                throw new IllegalStateException(
                        "device-pixel compact FBO readback did not complete");
            }
        } finally {
            pg.dispose();
        }

        RationalScale rx = rationalScale(scaleX);
        RationalScale ry = rationalScale(scaleY);

        BufferedImage logical = new BufferedImage(
                logicalWidth,
                logicalHeight,
                BufferedImage.TYPE_INT_RGB);
        int[] pixels = new int[logicalWidth * logicalHeight];
        for (int y = 0; y < logicalHeight; y++) {
            int py = rationalDeviceIndex(y, ry, physicalHeight);
            for (int x = 0; x < logicalWidth; x++) {
                int px = rationalDeviceIndex(x, rx, physicalWidth);
                pixels[y * logicalWidth + x] = physical.getRGB(px, py);
            }
        }
        logical.setRGB(
                0, 0, logicalWidth, logicalHeight,
                pixels, 0, logicalWidth);
        return logical;
    }


    /** V6.32.0 small-denominator rationalization of the Java2D device scale. */
    private static RationalScale rationalScale(double scale) {
        if (!(scale > 0.0) || !Double.isFinite(scale)) {
            return new RationalScale(1, 1);
        }
        int bestDevice = Math.max(1, (int) Math.round(scale));
        int bestLogical = 1;
        double bestError = Math.abs(scale - ((double) bestDevice / bestLogical));
        for (int logical = 1; logical <= 8; logical++) {
            int device = Math.max(1, (int) Math.round(scale * logical));
            double error = Math.abs(scale - ((double) device / logical));
            if (error < bestError - 1.0e-12) {
                bestError = error;
                bestDevice = device;
                bestLogical = logical;
            }
            if (error <= 1.0e-9) {
                break;
            }
        }
        return new RationalScale(bestDevice, bestLogical);
    }

    private static int rationalDeviceIndex(
            int logicalIndex,
            RationalScale scale,
            int physicalLimit) {
        int group = logicalIndex / scale.logical();
        int phase = logicalIndex % scale.logical();
        int physical = group * scale.device()
                + (phase * scale.device()) / scale.logical();
        return Math.min(
                physicalLimit - 1,
                Math.max(0, physical));
    }

    private static int roundUpToQuantum(int value, int quantum) {
        if (quantum <= 1) return value;
        int remainder = value % quantum;
        return remainder == 0 ? value : value + (quantum - remainder);
    }

    private record RationalScale(int device, int logical) {
        RationalScale {
            if (device <= 0 || logical <= 0) {
                throw new IllegalArgumentException("rational scale terms must be > 0");
            }
        }
        double value() {
            return (double) device / logical;
        }
    }

    private static BufferedImage compactCentersOnHost(
            BufferedImage full,
            int tileWidth,
            int tileHeight,
            int atlasColumns,
            int atlasRows,
            int stride) {

        int compactTileWidth = tileWidth / stride;
        int compactTileHeight = tileHeight / stride;
        BufferedImage compact = new BufferedImage(
                compactTileWidth * atlasColumns,
                compactTileHeight * atlasRows,
                BufferedImage.TYPE_INT_RGB);
        int center = stride / 2;
        for (int tile = 0; tile < atlasColumns * atlasRows; tile++) {
            int srcBaseX = (tile % atlasColumns) * tileWidth;
            int srcBaseY = (tile / atlasColumns) * tileHeight;
            int dstBaseX = (tile % atlasColumns) * compactTileWidth;
            int dstBaseY = (tile / atlasColumns) * compactTileHeight;
            for (int y = 0; y < compactTileHeight; y++) {
                int sy = srcBaseY + y * stride + center;
                for (int x = 0; x < compactTileWidth; x++) {
                    int sx = srcBaseX + x * stride + center;
                    compact.setRGB(dstBaseX + x, dstBaseY + y, full.getRGB(sx, sy));
                }
            }
        }
        return compact;
    }


    /**
     * V6.32.0: frontera segura. Stock Java2D BIOP acelera desde OGL TEXTURE,
     * no desde FBO/RTT. La variante directa queda deshabilitada para evitar
     * volver a entrar en la ruta nativa que produjo el crash de V6.32.0.
     */
    ResidentStageExecution executeResident(
            ResidentSurface source,
            BufferedImage metadataImage,
            PhoenixAwtGpuOp operation) {

        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(metadataImage, "metadataImage");
        Objects.requireNonNull(operation, "operation");

        return ResidentStageExecution.failed(
                operation,
                "UNSUPPORTED_SAFE_BOUNDARY: stock Java2D BIOP requires managed TEXTURE source; "
                + "direct FBO/RTT BIOP invocation disabled in V6.32.0");
    }


    ResidentStageExecution executeResident(
            ResidentSurface source,
            BufferedImage metadataImage,
            PhoenixAwtGpuOp operation,
            boolean textureSource) {

        return executeResident(source, metadataImage, operation);
    }


    /**
     * V6.32.0: copia GPU-resident FBO/RTT -> FBO por la ruta pública AWT.
     *
     * V6.32.0 demostró que invocar OGLBlitLoops.IsoBlit() directamente no
     * reproduce correctamente la selección de primitivas que realiza
     * Graphics2D para un VolatileImage RTT/FBO. En esta versión dejamos que
     * Java2D seleccione su propia primitiva acelerada mediante:
     *
     *     destinationGraphics.drawImage(sourceVolatileImage, ...)
     *
     * Ambas superficies se certifican como FBOBJECT aceleradas antes de la
     * copia. No hay snapshot ni BufferedImage como parte del camino de datos;
     * el readback ocurre sólo después, en el probe de certificación.
     */
    ResidentCopyExecution copyResident(
            ResidentSurface source) {

        Objects.requireNonNull(
                source,
                "source");

        if (source.image().contentsLost()) {

            return ResidentCopyExecution.failed(
                    "Source FBO contents were lost before resident copy");
        }

        ResidentSurface destination =
                createResidentSurface(
                        source.width(),
                        source.height());

        Graphics2D graphics =
                destination.image()
                        .createGraphics();

        try {

            graphics.setComposite(
                    AlphaComposite.Src);

            boolean drawn =
                    graphics.drawImage(
                            source.image(),
                            0,
                            0,
                            source.width(),
                            source.height(),
                            null);

            if (!drawn) {

                destination.close();

                return ResidentCopyExecution.failed(
                        "Java2D drawImage did not complete the FBO/RTT resident copy");
            }

            /*
             * Fuerza el procesamiento de la cola Java2D conservando el
             * contexto administrado por AWT. No se hace readback aquí.
             */
            flushSurface(
                    graphics);

            if (source.image().contentsLost()
                    || destination.image().contentsLost()) {

                destination.close();

                return ResidentCopyExecution.failed(
                        "FBO contents were lost during Java2D resident copy");
            }

            return new ResidentCopyExecution(
                    true,
                    destination.surface().surfaceTypeName(),
                    destination.surface().textureTarget(),
                    destination,
                    "FBO/RTT->FBO submitted by Graphics2D.drawImage(VolatileImage); "
                    + "Java2D primitive auto-selection");

        } catch (RuntimeException | Error ex) {

            destination.close();
            throw ex;

        } finally {

            graphics.dispose();
        }
    }


    /**
     * V6.32.0: empaqueta varias salidas FBO residentes en un atlas FBO
     * mediante Graphics2D.drawImage(VolatileImage) y realiza UN solo
     * readback final. No usa FBO como fuente de BufferedImageOp; solamente
     * la ruta de copia residente AWT ya certificada desde V6.32.0.
     */
    AtlasSnapshot snapshotAtlas(
            ResidentSurface[] surfaces,
            int columns) {

        Objects.requireNonNull(surfaces, "surfaces");
        if (surfaces.length == 0) {
            throw new IllegalArgumentException("atlas requires at least one resident surface");
        }
        if (columns <= 0) {
            throw new IllegalArgumentException("atlas columns must be > 0");
        }

        ResidentSurface first = Objects.requireNonNull(surfaces[0], "surface[0]");
        int tileWidth = first.width();
        int tileHeight = first.height();
        for (int i = 0; i < surfaces.length; i++) {
            ResidentSurface surface = Objects.requireNonNull(
                    surfaces[i], "surface[" + i + "]");
            if (surface.width() != tileWidth || surface.height() != tileHeight) {
                throw new IllegalArgumentException("all atlas surfaces must have equal dimensions");
            }
            if (surface.image().contentsLost()) {
                throw new IllegalStateException(
                        "Resident FBO contents were lost before atlas copy index=" + i);
            }
        }

        int atlasColumns = Math.min(columns, surfaces.length);
        int atlasRows = (surfaces.length + atlasColumns - 1) / atlasColumns;
        ResidentSurface atlas = createResidentSurface(
                tileWidth * atlasColumns, tileHeight * atlasRows);
        Graphics2D graphics = atlas.image().createGraphics();
        try {
            graphics.setComposite(AlphaComposite.Src);
            for (int i = 0; i < surfaces.length; i++) {
                int x = (i % atlasColumns) * tileWidth;
                int y = (i / atlasColumns) * tileHeight;
                boolean drawn = graphics.drawImage(
                        surfaces[i].image(), x, y, tileWidth, tileHeight, null);
                if (!drawn) {
                    throw new IllegalStateException(
                            "Java2D did not complete resident atlas copy index=" + i);
                }
            }
            flushSurface(graphics);
        } finally {
            graphics.dispose();
        }

        try {
            if (atlas.image().contentsLost()) {
                throw new IllegalStateException("Atlas FBO contents lost before readback");
            }
            BufferedImage image = snapshot(atlas);
            return new AtlasSnapshot(
                    image, tileWidth, tileHeight, atlasColumns, atlasRows,
                    surfaces.length, atlas.surface().surfaceTypeName(),
                    atlas.surface().textureTarget());
        } finally {
            atlas.close();
        }
    }


    BufferedImage snapshot(
            ResidentSurface surface) {

        Objects.requireNonNull(
                surface,
                "surface");

        Graphics2D graphics =
                surface.image()
                        .createGraphics();

        try {

            /*
             * flushAndInvokeNow() procesa los comandos OGLRenderQueue pendientes
             * antes de este readback de certificación. En V6.32.0 puede
             * haber más de un readback diagnóstico, nunca usado como input.
             */
            flushSurface(
                    graphics);

        } finally {

            graphics.dispose();
        }

        if (surface.image().contentsLost()) {

            throw new IllegalStateException(
                    "Resident FBO contents were lost before final readback");
        }

        return surface.image()
                .getSnapshot();
    }


    void flushQueue() {

        boolean entered =
                gpuGateway.withSharedContext(
                        graphicsConfiguration,
                        PhoenixAwtComputeContext::requireActive);

        if (!entered) {

            throw new IllegalStateException(
                    "Java2D refused resident pipeline queue flush");
        }
    }


    private ResidentSurface createResidentSurface(
            int width,
            int height) {

        VolatileImage image =
                graphicsConfiguration
                        .createCompatibleVolatileImage(
                                width,
                                height,
                                Transparency.OPAQUE);

        if (image == null) {

            throw new IllegalStateException(
                    "Java2D could not create resident destination surface");
        }

        int validation =
                image.validate(
                        graphicsConfiguration);

        if (validation == VolatileImage.IMAGE_INCOMPATIBLE) {

            image.flush();

            throw new IllegalStateException(
                    "Java2D resident destination surface is incompatible");
        }

        if (!image.getCapabilities().isAccelerated()) {

            image.flush();

            throw new IllegalStateException(
                    "Java2D resident destination is not accelerated");
        }

        Graphics2D graphics =
                image.createGraphics();

        try {

            PhoenixAwtOglSurfaceInspector.Result surface =
                    inspectSurface(
                            graphics);

            if (surface == null
                    || !"FBOBJECT".equals(
                            surface.surfaceTypeName())) {

                image.flush();

                throw new IllegalStateException(
                        "GPU-resident pipeline requires writable Java2D FBOBJECT; actual="
                        + (surface != null
                                ? surface.surfaceTypeName()
                                : "UNAVAILABLE"));
            }

            Object identifier =
                    surfaceInspector.surfaceIdentifier(
                            graphics);

            return new ResidentSurface(
                    image,
                    width,
                    height,
                    identifier,
                    surface);

        } finally {

            graphics.dispose();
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
                    "Java2D refused OpenGL operation destination context");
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
                    "Java2D refused OpenGL operation surface synchronization");
        }
    }


    private boolean invokeRenderImageWithOp(
            Graphics2D graphics,
            BufferedImage source,
            BufferedImageOp operation) {
        return invokeRenderImageWithOp(graphics, source, operation, 0, 0);
    }


    private boolean invokeRenderImageWithOp(
            Graphics2D graphics,
            BufferedImage source,
            BufferedImageOp operation,
            int x,
            int y) {

        try {

            Object value =
                    renderImageWithOp.invoke(
                            null,
                            graphics,
                            source,
                            operation,
                            x,
                            y);

            return Boolean.TRUE.equals(
                    value);

        } catch (IllegalAccessException ex) {

            throw new IllegalStateException(
                    "Cannot invoke Java2D OGLBufImgOps operation path",
                    ex);

        } catch (InvocationTargetException ex) {

            throw propagate(
                    "Java2D OGLBufImgOps operation path failed",
                    ex.getCause());
        }
    }


    private static RuntimeException propagate(
            String message,
            Throwable cause) {

        if (cause instanceof RuntimeException runtime) {
            return runtime;
        }

        if (cause instanceof Error error) {
            throw error;
        }

        return new IllegalStateException(
                message,
                cause);
    }


    static int maxRgbDelta(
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

        int max = 0;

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


    record StageExecution(
            String name,
            PhoenixAwtGpuOp.Type type,
            boolean acceleratedPath,
            boolean outputVerified,
            String surfaceType,
            int textureTarget,
            int maxRgbDelta,
            BufferedImage output,
            String detail) {

        boolean certified() {

            return acceleratedPath
                    && outputVerified
                    && output != null;
        }


        static StageExecution failed(
                PhoenixAwtGpuOp operation,
                String detail) {

            return new StageExecution(
                    operation.name(),
                    operation.type(),
                    false,
                    false,
                    "UNAVAILABLE",
                    0,
                    0,
                    null,
                    detail);
        }
    }


    record ResidentCopyExecution(
            boolean acceleratedPath,
            String surfaceType,
            int textureTarget,
            ResidentSurface output,
            String detail) {

        boolean certified() {

            return acceleratedPath
                    && output != null;
        }


        static ResidentCopyExecution failed(
                String detail) {

            return new ResidentCopyExecution(
                    false,
                    "UNAVAILABLE",
                    0,
                    null,
                    detail);
        }
    }


    record DirectAtlasExecution(
            boolean certified,
            BufferedImage atlas,
            int gpuStages,
            int readbacks,
            int tileWidth,
            int tileHeight,
            int columns,
            int rows,
            int sourceWarmupFlushes,
            int atlasFlushes,
            String detail) {

        int tileX(int index) {
            return (index % columns) * tileWidth;
        }

        int tileY(int index) {
            return (index / columns) * tileHeight;
        }
    }


    record ResidentStageExecution(
            String name,
            PhoenixAwtGpuOp.Type type,
            boolean acceleratedPath,
            String surfaceType,
            int textureTarget,
            ResidentSurface output,
            String detail) {

        boolean certified() {

            return acceleratedPath
                    && output != null;
        }


        static ResidentStageExecution failed(
                PhoenixAwtGpuOp operation,
                String detail) {

            return new ResidentStageExecution(
                    operation.name(),
                    operation.type(),
                    false,
                    "UNAVAILABLE",
                    0,
                    null,
                    detail);
        }
    }


    record SourceBatchWarmup(
            boolean certified,
            int warmedSources,
            int flushes,
            String detail) {}


    record PreparedResidentStageExecution(
            ResidentStageExecution stage,
            boolean fallbackUsed) {}


    record AtlasSnapshot(
            BufferedImage image,
            int tileWidth,
            int tileHeight,
            int columns,
            int rows,
            int residentCopies,
            String surfaceType,
            int textureTarget) {}


    static final class ResidentSurface
            implements AutoCloseable {

        private final VolatileImage image;
        private final int width;
        private final int height;
        private final Object surfaceIdentifier;
        private final PhoenixAwtOglSurfaceInspector.Result surface;
        private boolean closed;


        ResidentSurface(
                VolatileImage image,
                int width,
                int height,
                Object surfaceIdentifier,
                PhoenixAwtOglSurfaceInspector.Result surface) {

            this.image =
                    Objects.requireNonNull(
                            image,
                            "image");

            this.width =
                    width;

            this.height =
                    height;

            this.surfaceIdentifier =
                    Objects.requireNonNull(
                            surfaceIdentifier,
                            "surfaceIdentifier");

            this.surface =
                    Objects.requireNonNull(
                            surface,
                            "surface");
        }


        VolatileImage image() {
            return image;
        }


        int width() {
            return width;
        }


        int height() {
            return height;
        }


        Object surfaceIdentifier() {
            return surfaceIdentifier;
        }


        PhoenixAwtOglSurfaceInspector.Result surface() {
            return surface;
        }


        @Override
        public void close() {

            if (closed) {
                return;
            }

            image.flush();
            closed = true;
        }
    }
}
