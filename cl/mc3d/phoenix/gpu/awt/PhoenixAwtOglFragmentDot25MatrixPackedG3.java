package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0 matrix-wide production packing for authoritative KAI MATVEC.
 *
 * Unlike the 16-row certification panel, this production-only path packs every
 * output row of one real GGUF projection into one managed Java2D texture per
 * 25-column chunk.  One OGLBufImgOps/ConvolveOp therefore evaluates the whole
 * row dimension at once.  The GPU output is then compacted GPU->GPU by a
 * nearest-neighbour 5:1 Java2D drawImage before the single host snapshot, so
 * only the tile-centre RGB values required by KAI are read back.
 *
 * Boundary remains unchanged:
 *   managed BufferedImage/TEXTURE -> Java2D OGLBufImgOps -> FBO
 *   -> Java2D FBO->FBO compacting blit -> snapshot.
 * No direct OpenGL binding, SSBO, JNI/JNA/FFM, JOGL or LWJGL is used.
 */
public final class PhoenixAwtOglFragmentDot25MatrixPackedG3 {

    public static final int ELEMENTS = 25;
    private static final int GROUPS = 3;
    private static final int TILE = 5;
    private static final int CHANNELS = 3;
    private static final int SIGNED_SLOTS_PER_LOGICAL = 4;
    private static final double HEADROOM = 0.92;
    private static final double MAX_GAIN = 32.0;

    private final PhoenixAwtGpuOps gpuOps;

    PhoenixAwtOglFragmentDot25MatrixPackedG3(PhoenixAwtGpuOps gpuOps) {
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
        if (weightsFlatBatch.length == 0
                || weightsFlatBatch.length != vectorBatch.length) {
            throw new IllegalArgumentException(
                    "matrix production batch requires equal non-empty weight/vector batches");
        }
        if (atlasColumns <= 0) {
            throw new IllegalArgumentException("atlasColumns must be > 0");
        }

        final int batch = weightsFlatBatch.length;
        final int logicalRows = Math.multiplyExact(rows, GROUPS);
        final int channelSlots = Math.multiplyExact(logicalRows, SIGNED_SLOTS_PER_LOGICAL);
        final int tiles = (channelSlots + CHANNELS - 1) / CHANNELS;
        final int grid = (int) Math.ceil(Math.sqrt((double) tiles));
        final int physical = Math.multiplyExact(grid, TILE);

        Prepared[] prepared = new Prepared[batch];
        SignedPrepared[] signed = new SignedPrepared[batch];
        BufferedImage[] sourcesTmp = new BufferedImage[batch];
        PhoenixAwtGpuOp[] opsTmp = new PhoenixAwtGpuOp[batch];
        int[] spec = new int[batch];
        Arrays.fill(spec, -1);
        int specCount = 0;

        for (int b = 0; b < batch; b++) {
            float[] weights = Objects.requireNonNull(weightsFlatBatch[b], "weights[" + b + "]");
            float[] vector = Objects.requireNonNull(vectorBatch[b], "vector[" + b + "]");
            if (weights.length != Math.multiplyExact(rows, ELEMENTS)) {
                throw new IllegalArgumentException(
                        "weights[" + b + "] length mismatch rows=" + rows);
            }
            if (vector.length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "vector[" + b + "] must contain exactly " + ELEMENTS + " elements");
            }

            Prepared p = prepare(weights, rows, vector);
            SignedPrepared sp = prepareSigned(p, weights, rows, vector, grid, physical);
            prepared[b] = p;
            signed[b] = sp;
            if (sp.active) {
                float[] kernel = baseSignNormalizedKernel(vector, sp.sumPosX, sp.sumNegX);
                for (int i = 0; i < kernel.length; i++) {
                    kernel[i] *= (float) sp.gain;
                }
                spec[b] = specCount;
                sourcesTmp[specCount] = sp.logical;
                opsTmp[specCount] = gpuOps.weightedNeighborhood5x5(kernel);
                specCount++;
            }
        }

        PhoenixAwtGpuOps.BatchGpuOnlyExecution physicalResult;
        if (specCount == 0) {
            physicalResult = gpuOps.executeBatchGpuOnlyDirectAtlasCompactedCenters(
                    new BufferedImage[0], new PhoenixAwtGpuOp[0], atlasColumns, TILE);
        } else {
            physicalResult = gpuOps.executeBatchGpuOnlyDirectAtlasCompactedCenters(
                    Arrays.copyOf(sourcesTmp, specCount),
                    Arrays.copyOf(opsTmp, specCount),
                    atlasColumns,
                    TILE);
        }

        if (!physicalResult.certified()) {
            return new MatrixBatchResult(
                    false, new MatrixBatchItemResult[0], physicalResult.gpuStages(),
                    physicalResult.readbacks(), physicalResult.sourceWarmupFlushes(),
                    physicalResult.atlasFlushes(), grid, physical,
                    "matrix-wide compact direct-atlas failed; " + physicalResult.detail());
        }

        BufferedImage atlas = physicalResult.atlas();
        int[] atlasRgb = atlas == null ? null
                : atlas.getRGB(0, 0, atlas.getWidth(), atlas.getHeight(), null, 0, atlas.getWidth());
        MatrixBatchItemResult[] items = new MatrixBatchItemResult[batch];

        for (int b = 0; b < batch; b++) {
            Prepared p = prepared[b];
            SignedPrepared sp = signed[b];
            double[] gpu = new double[rows];
            double[] model = signedOutputQuantizedCpu(p, sp, rows);

            if (spec[b] >= 0 && atlas != null) {
                int ox = physicalResult.tileX(spec[b]);
                int oy = physicalResult.tileY(spec[b]);
                double posScale = sp.sumPosX / sp.gain;
                double negScale = sp.sumNegX / sp.gain;
                for (int lr = 0; lr < logicalRows; lr++) {
                    int sourceRow = lr / GROUPS;
                    int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;
                    double pp = compactSlotChannelAt(
                            atlasRgb, atlas.getWidth(), ox, oy, grid, baseSlot)
                            / 255.0 * p.maxPosW[lr] * posScale;
                    double np = compactSlotChannelAt(
                            atlasRgb, atlas.getWidth(), ox, oy, grid, baseSlot + 1)
                            / 255.0 * p.maxNegW[lr] * posScale;
                    double pn = compactSlotChannelAt(
                            atlasRgb, atlas.getWidth(), ox, oy, grid, baseSlot + 2)
                            / 255.0 * p.maxPosW[lr] * negScale;
                    double nn = compactSlotChannelAt(
                            atlasRgb, atlas.getWidth(), ox, oy, grid, baseSlot + 3)
                            / 255.0 * p.maxNegW[lr] * negScale;
                    gpu[sourceRow] += pp + nn - pn - np;
                }
            }
            items[b] = new MatrixBatchItemResult(
                    true, p.activeGroups, sp.gain, model, gpu);
        }

        return new MatrixBatchResult(
                true, items, physicalResult.gpuStages(), physicalResult.readbacks(),
                physicalResult.sourceWarmupFlushes(), physicalResult.atlasFlushes(),
                grid, physical,
                "V6.32.0 MATRIX_WIDE_PACKED_G3 rows=" + rows
                + " chunks=" + batch
                + " grid=" + grid + " physical=" + physical + "x" + physical
                + " compactTile=" + physicalResult.tileWidth() + "x" + physicalResult.tileHeight()
                + " stages=" + physicalResult.gpuStages()
                + " readbacks=" + physicalResult.readbacks()
                + " cpuReferenceDots=0; " + physicalResult.detail());
    }

    private static Prepared prepare(float[] weights, int rows, float[] vector) {
        int logicalRows = rows * GROUPS;
        float[] maxPosW = new float[logicalRows];
        float[] maxNegW = new float[logicalRows];
        for (int row = 0; row < rows; row++) {
            int rowBase = row * ELEMENTS;
            for (int group = 0; group < GROUPS; group++) {
                int lr = row * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;
                for (int i = from; i < to; i++) {
                    float w = weights[rowBase + i];
                    if (w > 0.0f) maxPosW[lr] = Math.max(maxPosW[lr], w);
                    if (w < 0.0f) maxNegW[lr] = Math.max(maxNegW[lr], -w);
                }
            }
        }

        int activeGroups = 0;
        for (int group = 0; group < GROUPS; group++) {
            int from = (group * ELEMENTS) / GROUPS;
            int to = ((group + 1) * ELEMENTS) / GROUPS;
            boolean active = false;
            for (int i = from; i < to; i++) active |= vector[i] != 0.0f;
            if (active) activeGroups++;
        }

        float sumPosX = 0.0f;
        float sumNegX = 0.0f;
        for (float x : vector) {
            if (x > 0.0f) sumPosX += x;
            else if (x < 0.0f) sumNegX += -x;
        }
        return new Prepared(maxPosW, maxNegW, sumPosX, sumNegX, activeGroups);
    }

    private static SignedPrepared prepareSigned(
            Prepared p, float[] weights, int rows, float[] vector,
            int grid, int physical) {

        BufferedImage logical = new BufferedImage(
                physical, physical, BufferedImage.TYPE_INT_RGB);
        /*
         * V6.32.0: NEVER obtain the image DataBuffer directly here. Doing so
         * marks the BufferedImage UNTRACKABLE in Java2D SurfaceDataProxy and
         * prevents promotion to OGLSurfaceData.TEXTURE. Build in an external
         * array, then publish once through BufferedImage.setRGB(), preserving
         * managed-image tracking for OGLBufImgOps.
         */
        int[] pixels = new int[Math.multiplyExact(physical, physical)];
        int logicalRows = rows * GROUPS;
        double[] centers = new double[logicalRows * SIGNED_SLOTS_PER_LOGICAL];
        float[] kernel = baseSignNormalizedKernel(vector, p.sumPosX, p.sumNegX);
        double predictedMaxCenter = 0.0;

        for (int sourceRow = 0; sourceRow < rows; sourceRow++) {
            int rowBase = sourceRow * ELEMENTS;
            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;
                int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;
                int centerBase = lr * SIGNED_SLOTS_PER_LOGICAL;

                for (int i = from; i < to; i++) {
                    float w = weights[rowBase + i];
                    float x = vector[i];
                    int qp = p.maxPosW[lr] > 0.0f && w > 0.0f
                            ? clampByte(Math.round(255.0f * w / p.maxPosW[lr])) : 0;
                    int qn = p.maxNegW[lr] > 0.0f && w < 0.0f
                            ? clampByte(Math.round(255.0f * (-w) / p.maxNegW[lr])) : 0;
                    double k = kernel[i];
                    if (x > 0.0f) {
                        setSignedSlotChannel(pixels, physical, grid, baseSlot, i, qp);
                        setSignedSlotChannel(pixels, physical, grid, baseSlot + 1, i, qn);
                        centers[centerBase] += qp / 255.0 * k;
                        centers[centerBase + 1] += qn / 255.0 * k;
                    } else if (x < 0.0f) {
                        setSignedSlotChannel(pixels, physical, grid, baseSlot + 2, i, qp);
                        setSignedSlotChannel(pixels, physical, grid, baseSlot + 3, i, qn);
                        centers[centerBase + 2] += qp / 255.0 * k;
                        centers[centerBase + 3] += qn / 255.0 * k;
                    }
                }
                for (int c = 0; c < SIGNED_SLOTS_PER_LOGICAL; c++) {
                    predictedMaxCenter = Math.max(predictedMaxCenter, centers[centerBase + c]);
                }
            }
        }

        double gain = 1.0;
        if (predictedMaxCenter > 0.0) {
            gain = Math.min(MAX_GAIN, HEADROOM / predictedMaxCenter);
            if (gain < 1.0) gain = 1.0;
        }
        /* One tracked mutation instead of exposing the raster DataBuffer. */
        logical.setRGB(0, 0, physical, physical, pixels, 0, physical);

        boolean active = p.sumPosX > 0.0f || p.sumNegX > 0.0f;
        return new SignedPrepared(
                logical, p.sumPosX, p.sumNegX, active,
                gain, predictedMaxCenter, centers);
    }

    private static double[] signedOutputQuantizedCpu(
            Prepared p, SignedPrepared sp, int rows) {
        double[] output = new double[rows];
        if (!sp.active) return output;
        double posScale = sp.sumPosX / sp.gain;
        double negScale = sp.sumNegX / sp.gain;
        int logicalRows = rows * GROUPS;
        for (int lr = 0; lr < logicalRows; lr++) {
            int sourceRow = lr / GROUPS;
            int base = lr * SIGNED_SLOTS_PER_LOGICAL;
            double pp = emulateOutputChannel(sp.centers[base], sp.gain)
                    * p.maxPosW[lr] * posScale;
            double np = emulateOutputChannel(sp.centers[base + 1], sp.gain)
                    * p.maxNegW[lr] * posScale;
            double pn = emulateOutputChannel(sp.centers[base + 2], sp.gain)
                    * p.maxPosW[lr] * negScale;
            double nn = emulateOutputChannel(sp.centers[base + 3], sp.gain)
                    * p.maxNegW[lr] * negScale;
            output[sourceRow] += pp + nn - pn - np;
        }
        return output;
    }

    private static float[] baseSignNormalizedKernel(
            float[] vector, float sumPosX, float sumNegX) {
        float[] kernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            if (x > 0.0f && sumPosX > 0.0f) {
                kernel[i] = x / sumPosX;
            } else if (x < 0.0f && sumNegX > 0.0f) {
                kernel[i] = (-x) / sumNegX;
            }
        }
        return kernel;
    }

    private static void setSignedSlotChannel(
            int[] pixels, int width, int grid, int slot, int element, int value) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int x = (tile % grid) * TILE + (element % TILE);
        int y = (tile / grid) * TILE + (element / TILE);
        int index = y * width + x;
        int rgb = pixels[index] & 0x00ffffff;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int mask = 0xff << shift;
        pixels[index] = (rgb & ~mask) | ((value & 0xff) << shift);
    }

    private static int compactSlotChannelAt(
            int[] pixels, int atlasWidth,
            int offsetX, int offsetY, int grid, int slot) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int x = offsetX + (tile % grid);
        int y = offsetY + (tile / grid);
        int rgb = pixels[y * atlasWidth + x];
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        return (rgb >>> shift) & 0xff;
    }

    private static int clampByte(int v) {
        return Math.max(0, Math.min(255, v));
    }

    private static double emulateOutputChannel(double center, double gain) {
        int q = clampByte((int) Math.round(255.0 * center * gain));
        return q / 255.0;
    }

    private record Prepared(
            float[] maxPosW,
            float[] maxNegW,
            float sumPosX,
            float sumNegX,
            int activeGroups) {}

    private record SignedPrepared(
            BufferedImage logical,
            float sumPosX,
            float sumNegX,
            boolean active,
            double gain,
            double predictedMaxCenter,
            double[] centers) {}

    public record MatrixBatchItemResult(
            boolean certifiedPhysicalGpuPath,
            int activeGroups,
            double gain,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots) {
        public MatrixBatchItemResult {
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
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
            String detail) {
        public MatrixBatchResult {
            items = Arrays.copyOf(items, items.length);
        }
    }
}
