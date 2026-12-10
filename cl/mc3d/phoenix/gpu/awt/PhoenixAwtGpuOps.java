package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.awt.image.ByteLookupTable;
import java.awt.image.ConvolveOp;
import java.awt.image.Kernel;
import java.awt.image.LookupOp;
import java.awt.image.RescaleOp;
import java.util.Objects;

/**
 * V6.32.0: capa de operaciones numéricas Phoenix sobre las primitivas
 * fragment-shader ya certificadas de Java2D.
 *
 * Mapeo actual:
 *
 *  affine()                    -> RescaleOp
 *  lookup()                    -> LookupOp
 *  weightedNeighborhood3x3()   -> ConvolveOp 3x3
 *  weightedNeighborhood5x5()   -> ConvolveOp 5x5
 *
 * La API es Phoenix; la ejecución GPU sigue entrando exclusivamente
 * por AWT/Java2D.
 */
public final class PhoenixAwtGpuOps {

    private final PhoenixAwtOglImageOpExecutor executor;


    PhoenixAwtGpuOps(
            PhoenixAwtOglImageOpExecutor executor) {

        this.executor =
                Objects.requireNonNull(
                        executor,
                        "executor");
    }


    public PhoenixAwtGpuOp affine(
            float[] scale,
            float[] offset) {

        float[] safeScale =
                cloneVector(
                        scale,
                        "scale");

        float[] safeOffset =
                cloneVector(
                        offset,
                        "offset");

        if (safeScale.length != safeOffset.length) {

            throw new IllegalArgumentException(
                    "scale and offset must have the same length");
        }

        if (safeScale.length != 1
                && safeScale.length != 3
                && safeScale.length != 4) {

            throw new IllegalArgumentException(
                    "affine expects 1, 3 or 4 components");
        }

        return new PhoenixAwtGpuOp(
                PhoenixAwtGpuOp.Type.AFFINE,
                "AFFINE",
                new RescaleOp(
                        safeScale,
                        safeOffset,
                        null));
    }


    public PhoenixAwtGpuOp lookup(
            byte[][] table) {

        Objects.requireNonNull(
                table,
                "table");

        if (table.length != 1
                && table.length != 3
                && table.length != 4) {

            throw new IllegalArgumentException(
                    "lookup expects 1, 3 or 4 component tables");
        }

        byte[][] copy =
                new byte[table.length][];

        for (int i = 0;
                i < table.length;
                i++) {

            if (table[i] == null
                    || table[i].length != 256) {

                throw new IllegalArgumentException(
                        "lookup table component "
                        + i
                        + " must contain 256 entries");
            }

            copy[i] =
                    table[i].clone();
        }

        return new PhoenixAwtGpuOp(
                PhoenixAwtGpuOp.Type.LOOKUP,
                "LOOKUP",
                new LookupOp(
                        new ByteLookupTable(
                                0,
                                copy),
                        null));
    }


    public PhoenixAwtGpuOp weightedNeighborhood3x3(
            float[] kernel) {

        return convolution(
                PhoenixAwtGpuOp.Type.WEIGHTED_NEIGHBORHOOD_3X3,
                "WEIGHTED_NEIGHBORHOOD_3X3",
                3,
                3,
                kernel);
    }


    public PhoenixAwtGpuOp weightedNeighborhood5x5(
            float[] kernel) {

        return convolution(
                PhoenixAwtGpuOp.Type.WEIGHTED_NEIGHBORHOOD_5X5,
                "WEIGHTED_NEIGHBORHOOD_5X5",
                5,
                5,
                kernel);
    }


    public PhoenixAwtGpuPipeline pipeline() {

        return new PhoenixAwtGpuPipeline(
                executor);
    }


    /**
     * V6.32.0: ejecuta una sola BIOP directamente por la ruta GPU, sin
     * calcular antes una referencia CPU con BufferedImageOp.filter().
     *
     * Esto es importante para microkernels tensoriales: la prueba fisica es
     * HOST managed TEXTURE -> OGLBufImgOps -> FBO. La validacion numerica del
     * tensor se hace fuera de esta capa contra el producto punto escalar, por
     * lo que no necesitamos tocar la imagen fuente con ImagingLib antes de
     * pedir que Java2D la materialice/cachee como OGLSurfaceData.TEXTURE.
     */
    GpuOnlyExecution executeSingleGpuOnly(
            BufferedImage source,
            PhoenixAwtGpuOp operation) {

        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(operation, "operation");

        PhoenixAwtOglImageOpExecutor.ResidentStageExecution resident =
                executor.executeFirstResident(source, operation);

        if (!resident.certified()) {
            return new GpuOnlyExecution(
                    false,
                    "UNAVAILABLE",
                    0,
                    null,
                    0,
                    resident.detail());
        }

        PhoenixAwtOglImageOpExecutor.ResidentSurface surface = resident.output();
        try {
            BufferedImage output = executor.snapshot(surface);
            return new GpuOnlyExecution(
                    true,
                    resident.surfaceType(),
                    resident.textureTarget(),
                    output,
                    1,
                    operation.name()
                    + " GPU-only HOST_TEXTURE->FBO certified; "
                    + "no pre-GPU BufferedImageOp.filter()");
        } finally {
            surface.close();
        }
    }


    /** V6.32.0 matrix-wide path: trackable source + compact 5x5 tile centres before readback. */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectAtlasCompactedCenters(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns,
            int centerStride) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectAtlasCompactedCenters(
                        sources, operations, atlasColumns, centerStride);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }


    /** V6.32.0 fast whole-atlas 5:1 block affine compaction; no 1x1 gather. */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectAtlasCompactedCentersPhased(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns,
            int centerStride,
            int phaseX,
            int phaseY) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectAtlasCompactedCentersPhased(
                        sources, operations, atlasColumns, centerStride, phaseX, phaseY);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }




    /**
     * V6.32.0 direct compact-raster path: OGLBufImgOps receives a 1/5
     * Graphics2D transform, so the ConvolveOp writes directly to the compact
     * FBO and no full-size result atlas/post-affine compaction is required.
     */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectCompactRasterPhased(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns,
            int centerStride,
            int phaseX,
            int phaseY) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectCompactRasterPhased(
                        sources, operations, atlasColumns, centerStride, phaseX, phaseY);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }


    /** V6.32.0 rational-device-grid affine compaction; probe-gated. */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectAtlasCompactedCentersRationalGrid(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns,
            int centerStride) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectAtlasCompactedCentersRationalGrid(
                        sources, operations, atlasColumns, centerStride);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }


    /** V6.32.0 exact separable centre gather: 1px column strips, then 1px row strips. */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectAtlasCompactedCentersExactStrips(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns,
            int centerStride) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectAtlasCompactedCentersExactStrips(
                        sources, operations, atlasColumns, centerStride);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }



    /**
     * V6.32.0: direct shared-atlas submission. Every independent stock
     * OGLBufImgOps call targets its final atlas tile directly, eliminating
     * per-stage resident FBO allocation and FBO->atlas copies.
     */
    BatchGpuOnlyExecution executeBatchGpuOnlyDirectAtlas(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns) {

        PhoenixAwtOglImageOpExecutor.DirectAtlasExecution direct =
                executor.executePreparedBatchDirectAtlas(
                        sources, operations, atlasColumns);
        return new BatchGpuOnlyExecution(
                direct.certified(), direct.atlas(), direct.gpuStages(),
                direct.readbacks(), 0,
                direct.tileWidth(), direct.tileHeight(),
                direct.columns(), direct.rows(),
                direct.sourceWarmupFlushes(), 0,
                direct.atlasFlushes(), true,
                direct.detail());
    }


    /**
     * V6.32.0: batch GPU-first con precalentamiento conjunto de fuentes.
     * Todas las BufferedImage del lote se materializan/cachean como TEXTURE
     * mediante un unico FBO+flush; despues cada OGLBufImgOps se encola sin
     * flush individual y sus FBO se compactan en un atlas con un snapshot.
     */
    BatchGpuOnlyExecution executeBatchGpuOnly(
            BufferedImage[] sources,
            PhoenixAwtGpuOp[] operations,
            int atlasColumns) {

        Objects.requireNonNull(sources, "sources");
        Objects.requireNonNull(operations, "operations");
        if (sources.length != operations.length) {
            throw new IllegalArgumentException("sources/operations length mismatch");
        }
        if (sources.length == 0) {
            return new BatchGpuOnlyExecution(
                    true, null, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, false,
                    "empty resident batch");
        }

        PhoenixAwtOglImageOpExecutor.SourceBatchWarmup warmup =
                executor.warmSourcesBatch(sources, atlasColumns);
        if (!warmup.certified()) {
            return new BatchGpuOnlyExecution(
                    false, null, 0, 0, 0, 0, 0, 0, 0,
                    warmup.flushes(), 0, 0, false,
                    "source batch warmup failed; " + warmup.detail());
        }

        PhoenixAwtOglImageOpExecutor.ResidentSurface[] resident =
                new PhoenixAwtOglImageOpExecutor.ResidentSurface[sources.length];
        int created = 0;
        int fallbacks = 0;
        try {
            for (int i = 0; i < sources.length; i++) {
                PhoenixAwtOglImageOpExecutor.PreparedResidentStageExecution prepared =
                        executor.executeFirstResidentPrepared(
                                Objects.requireNonNull(sources[i], "source[" + i + "]"),
                                Objects.requireNonNull(operations[i], "operation[" + i + "]"));
                PhoenixAwtOglImageOpExecutor.ResidentStageExecution stage = prepared.stage();
                if (prepared.fallbackUsed()) {
                    fallbacks++;
                }
                if (!stage.certified()) {
                    return new BatchGpuOnlyExecution(
                            false, null, created, 0, 0, 0, 0, 0, 0,
                            warmup.flushes(), fallbacks, 0, false,
                            "resident stage failed index=" + i + "; " + stage.detail());
                }
                resident[i] = stage.output();
                created++;
            }

            PhoenixAwtOglImageOpExecutor.AtlasSnapshot atlas =
                    executor.snapshotAtlas(resident, atlasColumns);
            return new BatchGpuOnlyExecution(
                    true, atlas.image(), created, 1, atlas.residentCopies(),
                    atlas.tileWidth(), atlas.tileHeight(), atlas.columns(), atlas.rows(),
                    warmup.flushes(), fallbacks, 1, false,
                    "prewarmed TEXTURE batch -> resident FBO stages -> atlas FBO -> single snapshot; "
                    + "warmSources=" + warmup.warmedSources()
                    + " warmFlushes=" + warmup.flushes()
                    + " preparedFallbacks=" + fallbacks
                    + " surface=" + atlas.surfaceType() + " target=0x"
                    + Integer.toHexString(atlas.textureTarget()));
        } finally {
            for (PhoenixAwtOglImageOpExecutor.ResidentSurface surface : resident) {
                if (surface != null) surface.close();
            }
        }
    }


    record BatchGpuOnlyExecution(
            boolean accelerated,
            BufferedImage atlas,
            int gpuStages,
            int readbacks,
            int residentCopies,
            int tileWidth,
            int tileHeight,
            int atlasColumns,
            int atlasRows,
            int sourceWarmupFlushes,
            int preparedFallbacks,
            int atlasFlushes,
            boolean directAtlas,
            String detail) {

        boolean certified() {
            return accelerated && (gpuStages == 0 || atlas != null);
        }

        int tileX(int index) {
            return (index % atlasColumns) * tileWidth;
        }

        int tileY(int index) {
            return (index / atlasColumns) * tileHeight;
        }
    }


    record GpuOnlyExecution(
            boolean accelerated,
            String surfaceType,
            int textureTarget,
            BufferedImage output,
            int readbacks,
            String detail) {

        boolean certified() {
            return accelerated && output != null;
        }
    }


    private PhoenixAwtGpuOp convolution(
            PhoenixAwtGpuOp.Type type,
            String name,
            int width,
            int height,
            float[] values) {

        Objects.requireNonNull(
                values,
                "kernel");

        if (values.length != width * height) {

            throw new IllegalArgumentException(
                    name
                    + " requires "
                    + (width * height)
                    + " coefficients");
        }

        return new PhoenixAwtGpuOp(
                type,
                name,
                new ConvolveOp(
                        new Kernel(
                                width,
                                height,
                                values.clone()),
                        ConvolveOp.EDGE_NO_OP,
                        null));
    }


    private static float[] cloneVector(
            float[] value,
            String name) {

        Objects.requireNonNull(
                value,
                name);

        if (value.length == 0) {

            throw new IllegalArgumentException(
                    name + " is empty");
        }

        return value.clone();
    }
}
