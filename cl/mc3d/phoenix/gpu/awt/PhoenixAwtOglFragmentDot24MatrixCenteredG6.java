package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.awt.image.Raster;
import java.awt.image.SinglePixelPackedSampleModel;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Objects;

/**
 * V6.32.0 production matrix-wide fragment MATVEC.
 *
 * Three independent output rows are carried by RGB. Each group-of-three rows
 * uses three 5x5 tiles, one tile per 8-column group. The centered-weight/DC
 * cancelled encoding remains, but the physical Java2D/OGL convolution layout
 * is now discovered on the actual runtime before the first production batch.
 *
 * The probe determines the physical 5x5 source/kernel relationship and then
 * requires the compute JVM to run with sun.java2d.uiScale=1.0 for the fast
 * path. With device coordinates fixed 1:1, the probe calibrates one global
 * 5:1 nearest-neighbour FBO->FBO affine compaction. The entire atlas is moved
 * as one block; no 1x1 strip gather is used in the production fast path.
 * If the block compaction does not certify, the full-atlas snapshot remains
 * the safety fallback.
 *
 * Production uses the measured inverse kernel map. Arithmetic remains on GPU;
 * host code only reads the final compact centre atlas or, as a safety fallback,
 * extracts centres from one full-atlas snapshot.
 * No CPU dot product becomes authoritative and no direct OpenGL binding is
 * introduced.
 */
public final class PhoenixAwtOglFragmentDot24MatrixCenteredG6 {

    public static final int ELEMENTS = 24;
    private static final int KERNEL_ELEMENTS = 25;
    private static final int GROUPS = 3;
    private static final int GROUP_SIZE = 8;
    private static final int ROWS_PER_TILE = 3;
    private static final int TILES_PER_ROW_GROUP = GROUPS;
    private static final int TILE = 5;
    private static final int CENTER = TILE / 2;
    private static final double OUTPUT_BIAS = 0.5;
    private static final double WEIGHT_ZERO = 128.0 / 255.0;
    private static final double WEIGHT_SCALE = 127.0 / 255.0;
    private static final double HEADROOM = 0.49;
    private static final double MAX_ALPHA = 8.0;
    private static final int PROBE_ATLAS_COLUMNS = 5;
    private static final int PROBE_CHANNEL_TOLERANCE = 2;
    private static final int PROBE_SIZE = 15;
    private static final int PROBE_CENTER = PROBE_SIZE / 2;
    private static final int PROBE_ORIGIN = PROBE_CENTER - CENTER;
    private static final String COMPACTION_FULL_ATLAS = "FULL_ATLAS";
    private static final String COMPACTION_GLOBAL_AFFINE = "GLOBAL_AFFINE_5X1";
    private static final String COMPACTION_DIRECT_RASTER = "DIRECT_COMPACT_RASTER_5X1";

    private final PhoenixAwtGpuOps gpuOps;
    private volatile PhysicalLayout physicalLayout;

    PhoenixAwtOglFragmentDot24MatrixCenteredG6(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized MatrixBatchResult executeBatch(
            float[][] weightsFlatBatch,
            int rows,
            float[][] vectorBatch,
            int atlasColumns) {

        Objects.requireNonNull(weightsFlatBatch, "weightsFlatBatch");
        Objects.requireNonNull(vectorBatch, "vectorBatch");
        if (rows <= 0) throw new IllegalArgumentException("rows must be > 0");
        if (weightsFlatBatch.length == 0 || weightsFlatBatch.length != vectorBatch.length) {
            throw new IllegalArgumentException(
                    "RGB3-row centered matrix batch requires equal non-empty weight/vector batches");
        }
        if (atlasColumns <= 0) throw new IllegalArgumentException("atlasColumns must be > 0");

        final PhysicalLayout layout = ensurePhysicalLayout();
        if (!layout.certified) {
            return new MatrixBatchResult(
                    false, new MatrixBatchItemResult[0], 0, 0, 0, 0,
                    0, 0, 0,
                    "V6.32.0 padded physical 5x5 layout probe failed; " + layout.detail);
        }

        final int batch = weightsFlatBatch.length;
        final int rowGroups = (rows + ROWS_PER_TILE - 1) / ROWS_PER_TILE;
        final int totalTiles = Math.multiplyExact(rowGroups, TILES_PER_ROW_GROUP);
        final int grid = (int) Math.ceil(Math.sqrt((double) totalTiles));
        final int physical = Math.multiplyExact(grid, TILE);

        IdentityHashMap<float[], PhoenixAwtTextureTensor> cache = new IdentityHashMap<>();
        PhoenixAwtTextureTensor[] prepared = new PhoenixAwtTextureTensor[batch];
        ActivationPlan[] plans = new ActivationPlan[batch];
        BufferedImage[] sourcesTmp = new BufferedImage[batch];
        PhoenixAwtGpuOp[] opsTmp = new PhoenixAwtGpuOp[batch];
        int[] spec = new int[batch];
        Arrays.fill(spec, -1);
        int specCount = 0;
        long weightImageBuildNanos = 0L;
        long activationPlanNanos = 0L;

        for (int b = 0; b < batch; b++) {
            float[] weights = Objects.requireNonNull(weightsFlatBatch[b], "weights[" + b + "]");
            float[] vector = Objects.requireNonNull(vectorBatch[b], "vector[" + b + "]");
            if (weights.length != Math.multiplyExact(rows, ELEMENTS)) {
                throw new IllegalArgumentException("weights[" + b + "] length mismatch rows=" + rows);
            }
            if (vector.length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "vector[" + b + "] must contain exactly " + ELEMENTS + " elements");
            }

            PhoenixAwtTextureTensor pw = cache.get(weights);
            if (pw == null) {
                long weightImageBuildStart = System.nanoTime();
                pw = prepareWeightTexture(weights, rows, rowGroups, grid, physical);
                weightImageBuildNanos += System.nanoTime() - weightImageBuildStart;
                cache.put(weights, pw);
            }
            prepared[b] = pw;

            long activationPlanStart = System.nanoTime();
            ActivationPlan plan = prepareActivation(vector, layout.kernelForSource);
            activationPlanNanos += System.nanoTime() - activationPlanStart;
            plans[b] = plan;
            if (plan.active) {
                spec[b] = specCount;
                sourcesTmp[specCount] = pw.sourceImage();
                opsTmp[specCount] = gpuOps.weightedNeighborhood5x5(plan.kernel);
                specCount++;
            }
        }

        BufferedImage[] activeSources = Arrays.copyOf(sourcesTmp, specCount);
        PhoenixAwtGpuOp[] activeOps = Arrays.copyOf(opsTmp, specCount);
        final boolean compactedCenters =
                !COMPACTION_FULL_ATLAS.equals(layout.compactionMode);
        PhoenixAwtGpuOps.BatchGpuOnlyExecution physicalResult;
        if (COMPACTION_DIRECT_RASTER.equals(layout.compactionMode)) {
            physicalResult = gpuOps.executeBatchGpuOnlyDirectCompactRasterPhased(
                    activeSources, activeOps, atlasColumns, TILE,
                    layout.compactionPhaseX, layout.compactionPhaseY);
        } else if (COMPACTION_GLOBAL_AFFINE.equals(layout.compactionMode)) {
            physicalResult = gpuOps.executeBatchGpuOnlyDirectAtlasCompactedCentersPhased(
                    activeSources, activeOps, atlasColumns, TILE,
                    layout.compactionPhaseX, layout.compactionPhaseY);
        } else {
            physicalResult = gpuOps.executeBatchGpuOnlyDirectAtlas(
                    activeSources, activeOps, atlasColumns);
        }

        if (!physicalResult.certified()) {
            return new MatrixBatchResult(
                    false, new MatrixBatchItemResult[0], physicalResult.gpuStages(),
                    physicalResult.readbacks(), physicalResult.sourceWarmupFlushes(),
                    physicalResult.atlasFlushes(), grid, physical, cache.size(),
                    "RGB3-row physical-layout production atlas failed; " + physicalResult.detail());
        }

        long atlasDecodeStart = System.nanoTime();
        BufferedImage atlas = physicalResult.atlas();
        IntPixels atlasPixels = atlas == null ? null : intPixels(atlas);
        int[] atlasRgb = atlasPixels == null ? null : atlasPixels.data;
        int atlasStride = atlasPixels == null ? 0 : atlasPixels.stride;
        int atlasOffset = atlasPixels == null ? 0 : atlasPixels.offset;
        boolean directAtlasPixels = atlasPixels != null && atlasPixels.direct;
        MatrixBatchItemResult[] items = new MatrixBatchItemResult[batch];

        for (int b = 0; b < batch; b++) {
            PhoenixAwtTextureTensor pw = prepared[b];
            ActivationPlan plan = plans[b];
            double[] gpu = new double[rows];

            if (spec[b] >= 0 && atlas != null) {
                int ox = physicalResult.tileX(spec[b]);
                int oy = physicalResult.tileY(spec[b]);
                double scale = plan.sumAbs / (plan.alpha * WEIGHT_SCALE);

                // V6.32.0: the compact atlas already packs three output rows
                // into R/G/B of the same tile-center pixel. Decode row-group
                // major so each compact pixel is loaded exactly once and all
                // three channels are consumed together. The previous path
                // loaded the same pixel once per row/channel (three times).
                for (int rowGroup = 0; rowGroup < rowGroups; rowGroup++) {
                    int row0 = rowGroup * ROWS_PER_TILE;
                    int row1 = row0 + 1;
                    int row2 = row0 + 2;
                    double dot0 = 0.0;
                    double dot1 = 0.0;
                    double dot2 = 0.0;

                    for (int group = 0; group < GROUPS; group++) {
                        int tileIndex = rowGroup * TILES_PER_ROW_GROUP + group;
                        int tileRgb = compactedCenters
                                ? compactTileRgbAt(
                                        atlasRgb, atlasOffset, atlasStride, ox, oy, grid, tileIndex)
                                : fullAtlasTileCenterRgbAt(
                                        atlasRgb, atlasOffset, atlasStride, ox, oy, grid, tileIndex);

                        if (row0 < rows) {
                            double maxAbsW = pw.scalesUnsafe()[row0 * GROUPS + group];
                            if (maxAbsW != 0.0) {
                                double y = ((tileRgb >>> 16) & 0xff) / 255.0;
                                dot0 += maxAbsW * scale * (y - OUTPUT_BIAS);
                            }
                        }
                        if (row1 < rows) {
                            double maxAbsW = pw.scalesUnsafe()[row1 * GROUPS + group];
                            if (maxAbsW != 0.0) {
                                double y = ((tileRgb >>> 8) & 0xff) / 255.0;
                                dot1 += maxAbsW * scale * (y - OUTPUT_BIAS);
                            }
                        }
                        if (row2 < rows) {
                            double maxAbsW = pw.scalesUnsafe()[row2 * GROUPS + group];
                            if (maxAbsW != 0.0) {
                                double y = (tileRgb & 0xff) / 255.0;
                                dot2 += maxAbsW * scale * (y - OUTPUT_BIAS);
                            }
                        }
                    }

                    if (row0 < rows) gpu[row0] = dot0;
                    if (row1 < rows) gpu[row1] = dot1;
                    if (row2 < rows) gpu[row2] = dot2;
                }
            }

            items[b] = new MatrixBatchItemResult(true, plan.alpha, new double[0], gpu);
        }
        long atlasDecodeNanos = System.nanoTime() - atlasDecodeStart;

        return new MatrixBatchResult(
                true, items, physicalResult.gpuStages(), physicalResult.readbacks(),
                physicalResult.sourceWarmupFlushes(), physicalResult.atlasFlushes(),
                grid, physical, cache.size(),
                "V6.32.0 AWT_TEXTURE_TENSOR CENTERED_RGB3ROW_G3X8_24_DIRECT_COMPACT_RASTER_OR_GLOBAL_5X1 rows=" + rows
                + " items=" + batch
                + " uniqueWeightTextures=" + cache.size()
                + " rowGroups=" + rowGroups
                + " tiles=" + totalTiles
                + " grid=" + grid + " physical=" + physical + "x" + physical
                + " centerReadback=" + (compactedCenters
                        ? "GPU_" + layout.compactionMode + "_COMPACTED_CENTER_CERTIFIED"
                        : "FULL_GPU_ATLAS_HOST_CENTER_EXTRACTION")
                + " kernelMap=" + Arrays.toString(layout.kernelForSource)
                + " compactionMode=" + layout.compactionMode
                + " compactionProbeDelta=" + layout.compactMaxDelta
                + " stages=" + physicalResult.gpuStages()
                + " readbacks=" + physicalResult.readbacks()
                + " cpuReferenceDots=0"
                + " weightRepresentation=AWT_TEXTURE_TENSOR"
                + " atlasDecode=RGB3_ROWGROUP_SINGLE_PIXEL_LOAD"
                + String.format(java.util.Locale.ROOT,
                        " weightImageBuildMs=%.3f activationPlanMs=%.3f atlasDecodeMs=%.3f directAtlasPixels=%s; ",
                        weightImageBuildNanos / 1_000_000.0,
                        activationPlanNanos / 1_000_000.0,
                        atlasDecodeNanos / 1_000_000.0,
                        Boolean.toString(directAtlasPixels))
                + physicalResult.detail());
    }

    /**
     * Discover the real OGLBufImgOps 5x5 source/kernel relationship and verify
     * that the optional 5:1 GPU compaction returns the exact full-FBO centre.
     */
    private PhysicalLayout ensurePhysicalLayout() {
        PhysicalLayout existing = physicalLayout;
        if (existing != null) return existing;

        /*
         * V6.32.0: the V6.32.0 probe used a source that was exactly 5x5.
         * With EDGE_NO_OP that put every sample on the image boundary and the
         * physical OGL path returned duplicated/clamped edge taps. Production
         * tiles are interior regions of a much larger managed texture, so the
         * probe must reproduce that geometry.
         */
        BufferedImage source = new BufferedImage(
                PROBE_SIZE, PROBE_SIZE, BufferedImage.TYPE_INT_RGB);
        int[] sourcePixels = new int[PROBE_SIZE * PROBE_SIZE];
        Arrays.fill(sourcePixels, 0x00030303);
        int[][] expectedRgb = new int[KERNEL_ELEMENTS][3];
        for (int p = 0; p < KERNEL_ELEMENTS; p++) {
            int r = 7 + p * 8;
            int g = r + 1;
            int b = r + 2;
            expectedRgb[p][0] = r;
            expectedRgb[p][1] = g;
            expectedRgb[p][2] = b;
            int x = PROBE_ORIGIN + (p % TILE);
            int y = PROBE_ORIGIN + (p / TILE);
            sourcePixels[y * PROBE_SIZE + x] = (r << 16) | (g << 8) | b;
        }
        source.setRGB(0, 0, PROBE_SIZE, PROBE_SIZE, sourcePixels, 0, PROBE_SIZE);

        BufferedImage[] sources = new BufferedImage[KERNEL_ELEMENTS];
        PhoenixAwtGpuOp[] operations = new PhoenixAwtGpuOp[KERNEL_ELEMENTS];
        Arrays.fill(sources, source);
        for (int k = 0; k < KERNEL_ELEMENTS; k++) {
            float[] kernel = new float[KERNEL_ELEMENTS];
            kernel[k] = 1.0f;
            operations[k] = gpuOps.weightedNeighborhood5x5(kernel);
        }

        PhoenixAwtGpuOps.BatchGpuOnlyExecution direct =
                gpuOps.executeBatchGpuOnlyDirectAtlas(sources, operations, PROBE_ATLAS_COLUMNS);
        if (!direct.certified() || direct.atlas() == null) {
            PhysicalLayout failed = PhysicalLayout.failed(
                    "padded direct full-atlas physical tap probe failed; " + direct.detail());
            physicalLayout = failed;
            logProbe(failed);
            return failed;
        }

        int[] sourceForKernel = new int[KERNEL_ELEMENTS];
        int[] kernelForSource = new int[KERNEL_ELEMENTS];
        Arrays.fill(sourceForKernel, -1);
        Arrays.fill(kernelForSource, -1);
        int channelMaxDelta = 0;
        boolean permutation = true;
        boolean[] seen = new boolean[KERNEL_ELEMENTS];

        BufferedImage directAtlas = direct.atlas();
        for (int k = 0; k < KERNEL_ELEMENTS; k++) {
            int rgb = directAtlas.getRGB(
                    direct.tileX(k) + PROBE_CENTER,
                    direct.tileY(k) + PROBE_CENTER);
            int r = (rgb >>> 16) & 0xff;
            int g = (rgb >>> 8) & 0xff;
            int b = rgb & 0xff;
            int sourceIndex = nearestProbeSource(r);
            sourceForKernel[k] = sourceIndex;
            if (sourceIndex < 0 || sourceIndex >= KERNEL_ELEMENTS || seen[sourceIndex]) {
                permutation = false;
                continue;
            }
            seen[sourceIndex] = true;
            kernelForSource[sourceIndex] = k;
            channelMaxDelta = Math.max(channelMaxDelta,
                    Math.abs(r - expectedRgb[sourceIndex][0]));
            channelMaxDelta = Math.max(channelMaxDelta,
                    Math.abs(g - expectedRgb[sourceIndex][1]));
            channelMaxDelta = Math.max(channelMaxDelta,
                    Math.abs(b - expectedRgb[sourceIndex][2]));
        }
        for (boolean v : seen) permutation &= v;

        /*
         * V6.32.0: direct compact-raster first, global affine fallback.
         *
         * OGLBufImgOps forwards the Graphics2D transform to OGLBlitLoops.
         * Probe whether a 1/5 transform applied while ConvolveOp is executing
         * can write the exact centre lattice directly into the compact FBO.
         * This eliminates the full-size result FBO and the post-Convolve
         * affine pass.  If the active Java2D/OpenGL stack does not reproduce
         * the exact full-atlas centres, retain the V6.32.0 global affine path.
         */
        boolean compactCertified = false;
        int compactMaxDelta = Integer.MAX_VALUE;
        String compactionMode = COMPACTION_FULL_ATLAS;
        int compactionPhaseX = 0;
        int compactionPhaseY = 0;
        int bestDirectDelta = Integer.MAX_VALUE;
        int bestAffineDelta = Integer.MAX_VALUE;
        String uiScale = System.getProperty("sun.java2d.uiScale", "<default>");
        boolean uiScaleOne = "1".equals(uiScale) || "1.0".equals(uiScale);

        if (uiScaleOne && permutation && channelMaxDelta <= PROBE_CHANNEL_TOLERANCE) {
            outerDirect:
            for (int phaseY = 0; phaseY < TILE; phaseY++) {
                for (int phaseX = 0; phaseX < TILE; phaseX++) {
                    PhoenixAwtGpuOps.BatchGpuOnlyExecution directCompact =
                            gpuOps.executeBatchGpuOnlyDirectCompactRasterPhased(
                                    sources, operations, PROBE_ATLAS_COLUMNS, TILE,
                                    phaseX, phaseY);
                    if (!directCompact.certified() || directCompact.atlas() == null) {
                        continue;
                    }
                    int delta = compareCompactedProbe(direct, directCompact);
                    bestDirectDelta = Math.min(bestDirectDelta, delta);
                    if (delta <= PROBE_CHANNEL_TOLERANCE) {
                        compactCertified = true;
                        compactMaxDelta = delta;
                        compactionMode = COMPACTION_DIRECT_RASTER;
                        compactionPhaseX = phaseX;
                        compactionPhaseY = phaseY;
                        break outerDirect;
                    }
                }
            }
        }

        // Safety fallback: the already certified full-result FBO followed by
        // one whole-atlas nearest-neighbour 5:1 affine compaction.
        if (!compactCertified
                && uiScaleOne
                && permutation
                && channelMaxDelta <= PROBE_CHANNEL_TOLERANCE) {
            outerAffine:
            for (int phaseY = 0; phaseY < TILE; phaseY++) {
                for (int phaseX = 0; phaseX < TILE; phaseX++) {
                    PhoenixAwtGpuOps.BatchGpuOnlyExecution affine =
                            gpuOps.executeBatchGpuOnlyDirectAtlasCompactedCentersPhased(
                                    sources, operations, PROBE_ATLAS_COLUMNS, TILE,
                                    phaseX, phaseY);
                    if (!affine.certified() || affine.atlas() == null) {
                        continue;
                    }
                    int delta = compareCompactedProbe(direct, affine);
                    bestAffineDelta = Math.min(bestAffineDelta, delta);
                    if (delta <= PROBE_CHANNEL_TOLERANCE) {
                        compactCertified = true;
                        compactMaxDelta = delta;
                        compactionMode = COMPACTION_GLOBAL_AFFINE;
                        compactionPhaseX = phaseX;
                        compactionPhaseY = phaseY;
                        break outerAffine;
                    }
                }
            }
        }

        boolean certified = permutation && channelMaxDelta <= PROBE_CHANNEL_TOLERANCE;
        String detail = "paddedInterior=true permutation=" + permutation
                + " channelMaxDelta=" + channelMaxDelta
                + " uiScale=" + uiScale
                + " uiScaleOne=" + uiScaleOne
                + " compactCertified=" + compactCertified
                + " compactMaxDelta=" + compactMaxDelta
                + " compactMode=" + compactionMode
                + " compactPhase=" + compactionPhaseX + "," + compactionPhaseY
                + " bestDirectDelta=" + bestDirectDelta
                + " bestAffineDelta=" + bestAffineDelta
                + " sourceForKernel=" + Arrays.toString(sourceForKernel)
                + " kernelForSource=" + Arrays.toString(kernelForSource);
        PhysicalLayout result = new PhysicalLayout(
                certified, compactCertified, sourceForKernel, kernelForSource,
                channelMaxDelta, compactMaxDelta,
                compactionPhaseX, compactionPhaseY, compactionMode, detail);
        physicalLayout = result;
        logProbe(result);
        return result;
    }

    private static void logProbe(PhysicalLayout layout) {
        System.out.println("[KAI-GPU-AWT-PHYSICAL-PROBE] certified=" + layout.certified
                + " centerCompaction=" + (layout.centerCompactionCertified
                        ? "PASS_" + layout.compactionMode
                        : "FALLBACK_FULL_ATLAS")
                + " channelMaxDelta=" + layout.channelMaxDelta
                + " compactMaxDelta=" + layout.compactMaxDelta
                + " compactionMode=" + layout.compactionMode);
        System.out.println("[KAI-GPU-AWT-PHYSICAL-PROBE] sourceForKernel="
                + Arrays.toString(layout.sourceForKernel));
        System.out.println("[KAI-GPU-AWT-PHYSICAL-PROBE] kernelForSource="
                + Arrays.toString(layout.kernelForSource));
        System.out.println("[KAI-GPU-AWT-PHYSICAL-PROBE] centerPolicy="
                + (layout.centerCompactionCertified
                        ? "GPU_" + layout.compactionMode + "_COMPACTED_CENTER"
                        : "FULL_GPU_ATLAS_HOST_CENTER_EXTRACTION"));
        System.out.println("[KAI-GPU-AWT-PHYSICAL-PROBE] detail=" + layout.detail);
    }


    private static int compareCompactedProbe(
            PhoenixAwtGpuOps.BatchGpuOnlyExecution direct,
            PhoenixAwtGpuOps.BatchGpuOnlyExecution compact) {
        BufferedImage fullAtlas = direct.atlas();
        BufferedImage compactAtlas = compact.atlas();
        int max = 0;
        for (int k = 0; k < KERNEL_ELEMENTS; k++) {
            int fullRgb = fullAtlas.getRGB(
                    direct.tileX(k) + PROBE_CENTER,
                    direct.tileY(k) + PROBE_CENTER);
            int compactRgb = compactAtlas.getRGB(
                    compact.tileX(k) + (PROBE_CENTER / TILE),
                    compact.tileY(k) + (PROBE_CENTER / TILE));
            max = Math.max(max, maxRgbDelta(fullRgb, compactRgb));
        }
        return max;
    }

    private static void logCompactionMismatch(
            PhoenixAwtGpuOps.BatchGpuOnlyExecution direct,
            PhoenixAwtGpuOps.BatchGpuOnlyExecution compact,
            int maxDelta,
            String mode) {
        BufferedImage fullAtlas = direct.atlas();
        BufferedImage compactAtlas = compact.atlas();
        for (int k = 0; k < KERNEL_ELEMENTS; k++) {
            int fullRgb = fullAtlas.getRGB(
                    direct.tileX(k) + PROBE_CENTER,
                    direct.tileY(k) + PROBE_CENTER);
            int compactRgb = compactAtlas.getRGB(
                    compact.tileX(k) + (PROBE_CENTER / TILE),
                    compact.tileY(k) + (PROBE_CENTER / TILE));
            if (maxRgbDelta(fullRgb, compactRgb) > PROBE_CHANNEL_TOLERANCE) {
                System.out.printf(
                        "[KAI-GPU-AWT-COMPACTION-DIAG] firstMismatchK=%d fullRGB=0x%06X compactRGB=0x%06X maxDelta=%d mode=%s%n",
                        k, fullRgb & 0xffffff, compactRgb & 0xffffff, maxDelta, mode);
                return;
            }
        }
    }

    private static int nearestProbeSource(int red) {
        int index = (int) Math.round((red - 7) / 8.0);
        if (index < 0 || index >= KERNEL_ELEMENTS) return -1;
        return index;
    }

    private static int maxRgbDelta(int a, int b) {
        int dr = Math.abs(((a >>> 16) & 0xff) - ((b >>> 16) & 0xff));
        int dg = Math.abs(((a >>> 8) & 0xff) - ((b >>> 8) & 0xff));
        int db = Math.abs((a & 0xff) - (b & 0xff));
        return Math.max(dr, Math.max(dg, db));
    }

    /**
     * V6.32.0 execution working-set estimate for one 24-column texture tensor.
     * Includes the dequantized float staging slab, managed RGB texture and the
     * reconstruction-scale array that coexist during a physical projection batch.
     */
    public static long estimatedTextureTensorWorkingSetBytesPerChunk(int rows) {
        if (rows <= 0) throw new IllegalArgumentException("rows must be > 0");
        int rowGroups = (rows + ROWS_PER_TILE - 1) / ROWS_PER_TILE;
        int totalTiles = Math.multiplyExact(rowGroups, TILES_PER_ROW_GROUP);
        int grid = (int) Math.ceil(Math.sqrt((double) totalTiles));
        int physical = Math.multiplyExact(grid, TILE);
        long staging = Math.multiplyExact(
                Math.multiplyExact((long) rows, ELEMENTS), Float.BYTES);
        long texture = Math.multiplyExact(
                Math.multiplyExact((long) physical, physical), Integer.BYTES);
        long scales = Math.multiplyExact(
                Math.multiplyExact((long) rows, GROUPS), Float.BYTES);
        return Math.addExact(Math.addExact(staging, texture), scales);
    }

    public static int textureTensorPhysicalSideForRows(int rows) {
        if (rows <= 0) throw new IllegalArgumentException("rows must be > 0");
        int rowGroups = (rows + ROWS_PER_TILE - 1) / ROWS_PER_TILE;
        int totalTiles = Math.multiplyExact(rowGroups, TILES_PER_ROW_GROUP);
        int grid = (int) Math.ceil(Math.sqrt((double) totalTiles));
        return Math.multiplyExact(grid, TILE);
    }

    private static PhoenixAwtTextureTensor prepareWeightTexture(
            float[] weights, int rows, int rowGroups, int grid, int physical) {
        float[] maxAbs = new float[rows * GROUPS];

        // V6.32.0: keep the Java2D source image TRACKABLE.  V6.32.0 exposed
        // the BufferedImage DataBufferInt and wrote through its backing array;
        // that makes SurfaceDataProxy mark the source UNTRACKABLE, so
        // OGLBufImgOps cannot promote it to OGLSurfaceData.TEXTURE.  This is
        // the same boundary previously documented by V6.32.0/V6.32.0.
        //
        // Pack into an independent native-format int[] and publish once with
        // WritableRaster.setDataElements().  TYPE_INT_RGB uses one packed int
        // per pixel, so this avoids BufferedImage.setRGB() color conversion
        // while still going through the raster mutation API that Java2D tracks.
        BufferedImage logical = new BufferedImage(
                physical, physical, BufferedImage.TYPE_INT_RGB);
        int[] pixels = new int[physical * physical];
        Arrays.fill(pixels, 0x00808080);

        for (int row = 0; row < rows; row++) {
            int rowBase = row * ELEMENTS;
            for (int group = 0; group < GROUPS; group++) {
                float m = 0.0f;
                int from = group * GROUP_SIZE;
                int to = Math.min(ELEMENTS, from + GROUP_SIZE);
                for (int i = from; i < to; i++) m = Math.max(m, Math.abs(weights[rowBase + i]));
                maxAbs[row * GROUPS + group] = m;
            }
        }

        for (int rowGroup = 0; rowGroup < rowGroups; rowGroup++) {
            for (int group = 0; group < GROUPS; group++) {
                int tileIndex = rowGroup * TILES_PER_ROW_GROUP + group;
                int tileX = (tileIndex % grid) * TILE;
                int tileY = (tileIndex / grid) * TILE;
                // Source position 24 is the dynamic-bias carrier in all RGB channels.
                pixels[(tileY + 4) * physical + (tileX + 4)] = 0x00ffffff;
            }
        }

        for (int row = 0; row < rows; row++) {
            int rowBase = row * ELEMENTS;
            int rowGroup = row / ROWS_PER_TILE;
            int channel = row % ROWS_PER_TILE;
            int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
            for (int group = 0; group < GROUPS; group++) {
                int tileIndex = rowGroup * TILES_PER_ROW_GROUP + group;
                int tileX = (tileIndex % grid) * TILE;
                int tileY = (tileIndex / grid) * TILE;
                float m = maxAbs[row * GROUPS + group];
                int from = group * GROUP_SIZE;
                int to = Math.min(ELEMENTS, from + GROUP_SIZE);
                for (int i = from; i < to; i++) {
                    float w = weights[rowBase + i];
                    int q = m > 0.0f ? clampByte(128 + Math.round(127.0f * (w / m))) : 128;
                    int x = tileX + (i % TILE);
                    int y = tileY + (i / TILE);
                    int index = y * physical + x;
                    int rgb = pixels[index] & 0x00ffffff;
                    int mask = 0xff << shift;
                    pixels[index] = (rgb & ~mask) | ((q & 0xff) << shift);
                }
            }
        }

        // One raw packed-int publication.  Do not expose logical.getDataBuffer().
        logical.getRaster().setDataElements(0, 0, physical, physical, pixels);

        return new PhoenixAwtTextureTensor(
                "CENTERED_RGB3ROW_G3X8_24", rows, ELEMENTS, rowGroups, grid, physical,
                logical, maxAbs);
    }

    private static ActivationPlan prepareActivation(float[] vector, int[] kernelForSource) {
        double sumAbs = 0.0;
        double[] groupAbs = new double[GROUPS];
        double totalSigned = 0.0;
        for (int i = 0; i < ELEMENTS; i++) {
            double x = vector[i];
            int g = i / GROUP_SIZE;
            sumAbs += Math.abs(x);
            groupAbs[g] += Math.abs(x);
            totalSigned += x;
        }
        if (!(sumAbs > 0.0) || !Double.isFinite(sumAbs)) {
            return new ActivationPlan(false, 1.0, 0.0, 0.0, new float[KERNEL_ELEMENTS]);
        }

        double maxFraction = 0.0;
        for (double g : groupAbs) maxFraction = Math.max(maxFraction, g / sumAbs);
        double alpha = maxFraction > 0.0
                ? Math.min(MAX_ALPHA, HEADROOM / (WEIGHT_SCALE * maxFraction))
                : 1.0;
        if (!(alpha > 0.0) || !Double.isFinite(alpha)) alpha = 1.0;

        double beta = OUTPUT_BIAS - alpha * WEIGHT_ZERO * totalSigned / sumAbs;
        if (!Double.isFinite(beta)) beta = OUTPUT_BIAS;

        float[] kernel = new float[KERNEL_ELEMENTS];
        for (int source = 0; source < ELEMENTS; source++) {
            int kernelIndex = kernelForSource[source];
            kernel[kernelIndex] = (float) (alpha * vector[source] / sumAbs);
        }
        kernel[kernelForSource[ELEMENTS]] = (float) beta;
        return new ActivationPlan(true, alpha, sumAbs, beta, kernel);
    }

    private static IntPixels intPixels(BufferedImage image) {
        Raster raster = image.getRaster();
        if (raster.getDataBuffer() instanceof DataBufferInt db
                && raster.getSampleModel() instanceof SinglePixelPackedSampleModel sm
                && db.getNumBanks() == 1
                && raster.getMinX() == 0
                && raster.getMinY() == 0
                && raster.getSampleModelTranslateX() == 0
                && raster.getSampleModelTranslateY() == 0) {
            int stride = sm.getScanlineStride();
            int offset = db.getOffset();
            int[] data = db.getData();
            long needed = (long) offset
                    + (long) Math.max(0, image.getHeight() - 1) * stride
                    + image.getWidth();
            if (stride >= image.getWidth() && needed <= data.length) {
                return new IntPixels(data, offset, stride, true);
            }
        }

        // Conservative compatibility fallback for an unusual snapshot raster.
        int[] copy = image.getRGB(
                0, 0, image.getWidth(), image.getHeight(),
                null, 0, image.getWidth());
        return new IntPixels(copy, 0, image.getWidth(), false);
    }

    private static int compactTileRgbAt(
            int[] pixels, int baseOffset, int stride,
            int offsetX, int offsetY, int grid, int tileIndex) {
        int x = offsetX + (tileIndex % grid);
        int y = offsetY + (tileIndex / grid);
        return pixels[baseOffset + y * stride + x];
    }

    private static int fullAtlasTileCenterRgbAt(
            int[] pixels, int baseOffset, int stride,
            int offsetX, int offsetY, int grid, int tileIndex) {
        int x = offsetX + (tileIndex % grid) * TILE + CENTER;
        int y = offsetY + (tileIndex / grid) * TILE + CENTER;
        return pixels[baseOffset + y * stride + x];
    }

    private record IntPixels(int[] data, int offset, int stride, boolean direct) {}

    private static int clampByte(int v) { return Math.max(0, Math.min(255, v)); }

    private record ActivationPlan(boolean active, double alpha, double sumAbs,
                                  double biasCoefficient, float[] kernel) {}

    private record PhysicalLayout(
            boolean certified,
            boolean centerCompactionCertified,
            int[] sourceForKernel,
            int[] kernelForSource,
            int channelMaxDelta,
            int compactMaxDelta,
            int compactionPhaseX,
            int compactionPhaseY,
            String compactionMode,
            String detail) {
        PhysicalLayout {
            sourceForKernel = Arrays.copyOf(sourceForKernel, sourceForKernel.length);
            kernelForSource = Arrays.copyOf(kernelForSource, kernelForSource.length);
        }
        static PhysicalLayout failed(String detail) {
            int[] sourceForKernel = new int[KERNEL_ELEMENTS];
            int[] kernelForSource = new int[KERNEL_ELEMENTS];
            Arrays.fill(sourceForKernel, -1);
            Arrays.fill(kernelForSource, -1);
            return new PhysicalLayout(false, false, sourceForKernel, kernelForSource,
                    Integer.MAX_VALUE, Integer.MAX_VALUE, 0, 0,
                    COMPACTION_FULL_ATLAS, detail);
        }
    }

    public record MatrixBatchItemResult(
            boolean certifiedPhysicalGpuPath,
            double alpha,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots) {
        public MatrixBatchItemResult {
            outputQuantizedCpuDots = Arrays.copyOf(outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
        }
    }

    public record MatrixBatchResult(
            boolean certifiedPhysicalGpuPath,
            MatrixBatchItemResult[] items,
            int gpuStages,
            int readbacks,
            int sourceWarmupFlushes,
            int atlasFlushes,
            int grid,
            int physicalSize,
            int uniqueWeightTextures,
            String detail) {
        public MatrixBatchResult { items = Arrays.copyOf(items, items.length); }
    }
}
