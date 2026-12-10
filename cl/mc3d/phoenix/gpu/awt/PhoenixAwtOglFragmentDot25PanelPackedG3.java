package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0: packed G3 execution for the physical stock-Java2D fragment path.
 *
 * The established G3 precision strategy evaluates 16 source rows in three
 * balanced contiguous groups. Historically each group was submitted as an
 * independent adaptive panel16 operation. This class packs the 16x3 = 48
 * partial rows into one 32x32 TYPE_INT_RGB surface using the same two-slot
 * positive/negative weight representation as panel54 (96 of 108 channel
 * slots). A single sign-split activation pair can therefore evaluate all
 * three groups at once; the host only sums the three partial dots per source
 * row after readback.
 *
 * The GPU boundary is unchanged and intentionally narrow:
 * managed TYPE_INT_RGB -> stock Java2D OGLBufImgOps/ConvolveOp5x5 -> FBO ->
 * readback. There is no SSBO, compute shader, JNI/JNA/FFM, JOGL/LWJGL or
 * direct OpenGL binding.
 *
 * A panel-wide adaptive output gain is retained. Weight Q8 scaling remains
 * local to each source-row/group partial, which is the key numerical benefit
 * of G3. CPU-side quantized and byte-FBO models are returned so callers can
 * compare the physical result against the established signed-residual model.
 */
public final class PhoenixAwtOglFragmentDot25PanelPackedG3 {

    public static final int SOURCE_ROWS = 16;
    public static final int GROUPS = 3;
    public static final int ELEMENTS = 25;
    public static final int LOGICAL_ROWS = SOURCE_ROWS * GROUPS; // 48

    private static final int GRID = 6;
    private static final int TILE = 5;
    private static final int CHANNELS = 3;
    private static final int PHYSICAL = 32;
    /*
     * V6.32.0: dual-normalized sign-folded layout. Four independent accumulators are needed
     * per logical row/group: PP, NP, PN and NN. 48 logical rows x 4 slots =
     * 192 RGB slots, exactly filling an 8x8 tile grid (8*8*3=192).
     */
    private static final int SIGNED_GRID = 8;
    private static final int SIGNED_SLOTS_PER_LOGICAL = 4;
    private static final int SIGNED_PHYSICAL = SIGNED_GRID * TILE; // 40
    private static final double HEADROOM = 0.92;
    private static final double MAX_GAIN = 32.0;

    private final PhoenixAwtGpuOps gpuOps;
    private final BufferedImage managedSource =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private boolean warm;
    private String warmDetail = "not warmed";

    PhoenixAwtOglFragmentDot25PanelPackedG3(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        validate(weights, vector);
        ensureWarm();
        Prepared prepared = prepare(weights, vector);

        Graphics2D g = managedSource.createGraphics();
        try {
            g.drawImage(prepared.logical, 0, 0, null);
        } finally {
            g.dispose();
        }

        PassResult pos = executeActivationPass(
                prepared.logical, vector, true, prepared.sumPosX);
        PassResult neg = executeActivationPass(
                prepared.logical, vector, false, prepared.sumNegX);

        double[] gpu = new double[SOURCE_ROWS];
        double[] outputQuantizedCpu = new double[SOURCE_ROWS];
        for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
            int sourceRow = lr / GROUPS;
            int posSlot = lr * 2;
            int negSlot = posSlot + 1;

            double pp = pos.output == null ? 0.0
                    : slotChannel(pos.output, posSlot) / 255.0
                    * prepared.maxPosW[lr] * prepared.sumPosX / pos.gain;
            double np = pos.output == null ? 0.0
                    : slotChannel(pos.output, negSlot) / 255.0
                    * prepared.maxNegW[lr] * prepared.sumPosX / pos.gain;
            double pn = neg.output == null ? 0.0
                    : slotChannel(neg.output, posSlot) / 255.0
                    * prepared.maxPosW[lr] * prepared.sumNegX / neg.gain;
            double nn = neg.output == null ? 0.0
                    : slotChannel(neg.output, negSlot) / 255.0
                    * prepared.maxNegW[lr] * prepared.sumNegX / neg.gain;
            gpu[sourceRow] += pp + nn - pn - np;

            double epp = emulateOutputChannel(pos.redCenters[lr], pos.gain)
                    * prepared.maxPosW[lr] * prepared.sumPosX / pos.gain;
            double enp = emulateOutputChannel(pos.greenCenters[lr], pos.gain)
                    * prepared.maxNegW[lr] * prepared.sumPosX / pos.gain;
            double epn = emulateOutputChannel(neg.redCenters[lr], neg.gain)
                    * prepared.maxPosW[lr] * prepared.sumNegX / neg.gain;
            double enn = emulateOutputChannel(neg.greenCenters[lr], neg.gain)
                    * prepared.maxNegW[lr] * prepared.sumNegX / neg.gain;
            outputQuantizedCpu[sourceRow] += epp + enn - epn - enp;
        }

        ErrorStats stats = errorStats(gpu, prepared.exactCpu);
        int gpuStages = pos.gpuStages + neg.gpuStages;
        int readbacks = pos.readbacks + neg.readbacks;
        boolean physical = gpuStages > 0 && pos.certified && neg.certified;

        return new Result(
                physical,
                prepared.activeGroups,
                stats.usefulRows,
                prepared.exactCpu,
                prepared.quantizedCpu,
                outputQuantizedCpu,
                gpu,
                stats.maxAbs,
                stats.maxRel,
                stats.maxScaled,
                stats.meanScaled,
                stats.worstRow,
                gpuStages,
                readbacks,
                pos.gain,
                neg.gain,
                pos.predictedMaxCenter,
                neg.predictedMaxCenter,
                "packedG3 sourceRows=16 groups=3 logicalRows=48 elements=25; "
                + "6x6 tiles x RGB slots; 2 slots/partial positive+negative; "
                + "local Q8 weight scale per row/group; panel-wide adaptive output gain; "
                + "activation sign split; persistentManagedTexture=true; warmDetail="
                + warmDetail + "; pos=" + pos.detail + "; neg=" + neg.detail);
    }

    /**
     * V6.32.0 GPU-first dual-normalized sign-folded batch.
     *
     * Previous packed-G3 execution required separate positive-activation and
     * negative-activation ConvolveOp submissions. This version routes each
     * quantized weight sample into one of four spatial accumulators according
     * to the activation sign:
     *
     *   PP = +W with +X, NP = -W with +X,
     *   PN = +W with -X, NN = -W with -X.
     *
     * A single 5x5 kernel contains sign-specific normalized magnitudes:
     * +X/sumPosX or |X|/sumNegX. It therefore evaluates all four accumulators
     * in one physical shader stage while preserving the dynamic range of the
     * former two-pass positive/negative normalization. No multiplication is moved to
     * the CPU: CPU only chooses the destination slot; |X| remains the
     * ConvolveOp coefficient executed by stock Java2D/OGLBufImgOps.
     *
     * 48 logical G3 partials x 4 accumulators = 192 RGB slots, packed exactly
     * into an 8x8 grid of 5x5 tiles (40x40 TYPE_INT_RGB).
     */
    public synchronized BatchResult executeBatch(
            float[][][] weightsBatch,
            float[][] vectorBatch,
            int atlasColumns) {

        Objects.requireNonNull(weightsBatch, "weightsBatch");
        Objects.requireNonNull(vectorBatch, "vectorBatch");
        if (weightsBatch.length == 0 || weightsBatch.length != vectorBatch.length) {
            throw new IllegalArgumentException(
                    "packed G3 batch requires equal non-empty weights/vector batches");
        }
        if (atlasColumns <= 0) {
            throw new IllegalArgumentException("atlasColumns must be > 0");
        }
        ensureWarm();

        int batch = weightsBatch.length;
        Prepared[] prepared = new Prepared[batch];
        SignedPrepared[] signed = new SignedPrepared[batch];
        int[] spec = new int[batch];
        Arrays.fill(spec, -1);

        BufferedImage[] sourcesTmp = new BufferedImage[batch];
        PhoenixAwtGpuOp[] opsTmp = new PhoenixAwtGpuOp[batch];
        int specCount = 0;

        for (int b = 0; b < batch; b++) {
            validate(weightsBatch[b], vectorBatch[b]);
            Prepared p = prepare(weightsBatch[b], vectorBatch[b]);
            prepared[b] = p;

            SignedPrepared sp = prepareSigned(p, weightsBatch[b], vectorBatch[b]);
            signed[b] = sp;
            if (sp.active) {
                float[] kernel = baseSignNormalizedKernel(
                        vectorBatch[b], sp.sumPosX, sp.sumNegX);
                for (int i = 0; i < kernel.length; i++) {
                    kernel[i] *= (float) sp.estimate.gain;
                }
                spec[b] = specCount;
                sourcesTmp[specCount] = sp.logical;
                opsTmp[specCount] = gpuOps.weightedNeighborhood5x5(kernel);
                specCount++;
            }
        }

        PhoenixAwtGpuOps.BatchGpuOnlyExecution physical;
        boolean directAtlasFallback = false;
        if (specCount == 0) {
            physical = gpuOps.executeBatchGpuOnlyDirectAtlas(
                    new BufferedImage[0], new PhoenixAwtGpuOp[0], atlasColumns);
        } else {
            BufferedImage[] sources = Arrays.copyOf(sourcesTmp, specCount);
            PhoenixAwtGpuOp[] ops = Arrays.copyOf(opsTmp, specCount);
            physical = gpuOps.executeBatchGpuOnlyDirectAtlas(
                    sources, ops, atlasColumns);
            if (!physical.certified()) {
                directAtlasFallback = true;
                physical = gpuOps.executeBatchGpuOnly(sources, ops, atlasColumns);
            }
        }

        BatchItemResult[] items = new BatchItemResult[batch];
        for (int b = 0; b < batch; b++) {
            Prepared p = prepared[b];
            SignedPrepared sp = signed[b];
            double[] gpu = new double[SOURCE_ROWS];
            double[] outputQuantizedCpu = signedOutputQuantizedCpu(p, sp);

            if (spec[b] >= 0 && physical.atlas() != null) {
                int ox = physical.tileX(spec[b]);
                int oy = physical.tileY(spec[b]);
                double posScale = sp.sumPosX / sp.estimate.gain;
                double negScale = sp.sumNegX / sp.estimate.gain;

                for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
                    int sourceRow = lr / GROUPS;
                    int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;

                    double pp = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot)
                            / 255.0 * p.maxPosW[lr] * posScale;
                    double np = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 1)
                            / 255.0 * p.maxNegW[lr] * posScale;
                    double pn = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 2)
                            / 255.0 * p.maxPosW[lr] * negScale;
                    double nn = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 3)
                            / 255.0 * p.maxNegW[lr] * negScale;

                    gpu[sourceRow] += pp + nn - pn - np;
                }
            }

            ErrorStats stats = errorStats(gpu, p.exactCpu);
            items[b] = new BatchItemResult(
                    physical.certified(), p.activeGroups, stats.usefulRows,
                    p.exactCpu, p.quantizedCpu, outputQuantizedCpu, gpu,
                    stats.maxAbs, stats.maxRel, stats.maxScaled, stats.meanScaled,
                    stats.worstRow);
        }

        return new BatchResult(
                physical.certified(), items, physical.gpuStages(), physical.readbacks(),
                physical.residentCopies(), physical.sourceWarmupFlushes(),
                physical.preparedFallbacks(), physical.atlasFlushes(),
                physical.directAtlas(), directAtlasFallback,
                physical.atlasColumns(), physical.atlasRows(),
                physical.tileWidth(), physical.tileHeight(),
                "V6.32.0 packedG3 SIGN_FOLDED_DUAL_NORMALIZED_SINGLE_PASS chunks=" + batch
                + " stages=" + specCount
                + " slots=48x4 grid=8x8 physical=40x40"
                + " atlas=" + physical.atlasColumns() + "x" + physical.atlasRows()
                + " directAtlas=" + physical.directAtlas()
                + " directFallback=" + directAtlasFallback
                + " readbacks=" + physical.readbacks()
                + "; " + physical.detail());
    }

    /**
     * V6.32.0 production batch for full AWT MATVEC.
     *
     * This is deliberately separate from executeBatch(): no exact CPU dot,
     * quantized CPU dot or numerical comparison is computed here. The host
     * only dequantizes/packs GGUF weights into managed Java2D textures and
     * derives the normalization/gain required by the stock ConvolveOp path;
     * the MATVEC contribution returned to KAI is reconstructed exclusively
     * from the physical FBO readback.
     */
    public synchronized ProductionBatchResult executeProductionBatch(
            float[][][] weightsBatch,
            float[][] vectorBatch,
            int atlasColumns) {

        Objects.requireNonNull(weightsBatch, "weightsBatch");
        Objects.requireNonNull(vectorBatch, "vectorBatch");
        if (weightsBatch.length == 0 || weightsBatch.length != vectorBatch.length) {
            throw new IllegalArgumentException(
                    "packed G3 production batch requires equal non-empty weights/vector batches");
        }
        if (atlasColumns <= 0) {
            throw new IllegalArgumentException("atlasColumns must be > 0");
        }
        ensureWarm();

        int batch = weightsBatch.length;
        Prepared[] prepared = new Prepared[batch];
        SignedPrepared[] signed = new SignedPrepared[batch];
        int[] spec = new int[batch];
        Arrays.fill(spec, -1);

        BufferedImage[] sourcesTmp = new BufferedImage[batch];
        PhoenixAwtGpuOp[] opsTmp = new PhoenixAwtGpuOp[batch];
        int specCount = 0;

        for (int b = 0; b < batch; b++) {
            validate(weightsBatch[b], vectorBatch[b]);
            Prepared p = prepareProduction(weightsBatch[b], vectorBatch[b]);
            prepared[b] = p;

            SignedPrepared sp = prepareSigned(p, weightsBatch[b], vectorBatch[b]);
            signed[b] = sp;
            if (sp.active) {
                float[] kernel = baseSignNormalizedKernel(
                        vectorBatch[b], sp.sumPosX, sp.sumNegX);
                for (int i = 0; i < kernel.length; i++) {
                    kernel[i] *= (float) sp.estimate.gain;
                }
                spec[b] = specCount;
                sourcesTmp[specCount] = sp.logical;
                opsTmp[specCount] = gpuOps.weightedNeighborhood5x5(kernel);
                specCount++;
            }
        }

        PhoenixAwtGpuOps.BatchGpuOnlyExecution physical;
        boolean directAtlasFallback = false;
        if (specCount == 0) {
            physical = gpuOps.executeBatchGpuOnlyDirectAtlas(
                    new BufferedImage[0], new PhoenixAwtGpuOp[0], atlasColumns);
        } else {
            BufferedImage[] sources = Arrays.copyOf(sourcesTmp, specCount);
            PhoenixAwtGpuOp[] ops = Arrays.copyOf(opsTmp, specCount);
            physical = gpuOps.executeBatchGpuOnlyDirectAtlas(
                    sources, ops, atlasColumns);
            if (!physical.certified()) {
                directAtlasFallback = true;
                physical = gpuOps.executeBatchGpuOnly(sources, ops, atlasColumns);
            }
        }

        ProductionBatchItemResult[] items = new ProductionBatchItemResult[batch];
        for (int b = 0; b < batch; b++) {
            Prepared p = prepared[b];
            SignedPrepared sp = signed[b];
            double[] gpu = new double[SOURCE_ROWS];

            if (spec[b] >= 0 && physical.atlas() != null) {
                int ox = physical.tileX(spec[b]);
                int oy = physical.tileY(spec[b]);
                double posScale = sp.sumPosX / sp.estimate.gain;
                double negScale = sp.sumNegX / sp.estimate.gain;

                for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
                    int sourceRow = lr / GROUPS;
                    int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;

                    double pp = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot)
                            / 255.0 * p.maxPosW[lr] * posScale;
                    double np = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 1)
                            / 255.0 * p.maxNegW[lr] * posScale;
                    double pn = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 2)
                            / 255.0 * p.maxPosW[lr] * negScale;
                    double nn = signedSlotChannelAtAtlas(
                            physical.atlas(), ox, oy, baseSlot + 3)
                            / 255.0 * p.maxNegW[lr] * negScale;

                    gpu[sourceRow] += pp + nn - pn - np;
                }
            }

            double[] outputModel = signedOutputQuantizedCpu(p, sp);
            items[b] = new ProductionBatchItemResult(
                    physical.certified(), p.activeGroups, outputModel, gpu);
        }

        return new ProductionBatchResult(
                physical.certified(), items, physical.gpuStages(), physical.readbacks(),
                physical.residentCopies(), physical.sourceWarmupFlushes(),
                physical.preparedFallbacks(), physical.atlasFlushes(),
                physical.directAtlas(), directAtlasFallback,
                physical.atlasColumns(), physical.atlasRows(),
                physical.tileWidth(), physical.tileHeight(),
                "V6.32.0 packedG3 PRODUCTION_AWT_MATVEC chunks=" + batch
                + " stages=" + specCount
                + " cpuReferenceDots=0"
                + " directAtlas=" + physical.directAtlas()
                + " directFallback=" + directAtlasFallback
                + " readbacks=" + physical.readbacks()
                + "; " + physical.detail());
    }

    /**
     * CPU-only byte/FBO model for the V6.32.0 dual-normalized sign-folded layout.
     * Used by the signed-residual selector so physical refinement and its
     * estimator use the exact same output quantization model.
     */
    public synchronized CpuEstimate estimateSignedCpuOnly(
            float[][] weights, float[] vector) {
        validate(weights, vector);
        Prepared p = prepare(weights, vector);
        SignedPrepared sp = prepareSigned(p, weights, vector);
        double[] output = signedOutputQuantizedCpu(p, sp);
        return new CpuEstimate(
                p.exactCpu, p.quantizedCpu, output,
                sp.estimate.gain, sp.estimate.gain,
                sp.estimate.predictedMaxCenter, sp.estimate.predictedMaxCenter);
    }


    /**
     * V6.32.0: CPU-only isolated-row estimator for the dual-normalized
     * sign-folded layout. Each returned row is modeled as if that source row
     * were the only active row in the 16-row packed panel. This matches the
     * physical refinement item used by the multi-row minimax selector while
     * avoiding 16 temporary BufferedImage/prepare passes per chunk.
     */
    public synchronized IsolatedRowsCpuEstimate estimateSignedIsolatedRowsCpu(
            float[][] weights, float[] vector) {
        validate(weights, vector);
        Prepared p = prepare(weights, vector);
        float[] kernel = baseSignNormalizedKernel(vector, p.sumPosX, p.sumNegX);
        double[] output = new double[SOURCE_ROWS];
        double[] gains = new double[SOURCE_ROWS];
        double[] predictedMax = new double[SOURCE_ROWS];

        for (int sourceRow = 0; sourceRow < SOURCE_ROWS; sourceRow++) {
            double[][] centers = new double[GROUPS][SIGNED_SLOTS_PER_LOGICAL];
            double maxCenter = 0.0;

            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;
                for (int i = from; i < to; i++) {
                    float w = weights[sourceRow][i];
                    float x = vector[i];
                    int qp = p.maxPosW[lr] > 0.0f && w > 0.0f
                            ? clampByte(Math.round(255.0f * w / p.maxPosW[lr])) : 0;
                    int qn = p.maxNegW[lr] > 0.0f && w < 0.0f
                            ? clampByte(Math.round(255.0f * (-w) / p.maxNegW[lr])) : 0;
                    double k = kernel[i];
                    if (x > 0.0f) {
                        centers[group][0] += qp / 255.0 * k; // PP
                        centers[group][1] += qn / 255.0 * k; // NP
                    } else if (x < 0.0f) {
                        centers[group][2] += qp / 255.0 * k; // PN
                        centers[group][3] += qn / 255.0 * k; // NN
                    }
                }
                for (int c = 0; c < SIGNED_SLOTS_PER_LOGICAL; c++) {
                    maxCenter = Math.max(maxCenter, centers[group][c]);
                }
            }

            double gain = 1.0;
            if (maxCenter > 0.0) {
                gain = Math.min(MAX_GAIN, HEADROOM / maxCenter);
                if (gain < 1.0) gain = 1.0;
            }
            gains[sourceRow] = gain;
            predictedMax[sourceRow] = maxCenter;

            double posScale = p.sumPosX / gain;
            double negScale = p.sumNegX / gain;
            double dot = 0.0;
            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                double[] c = centers[group];
                double pp = emulateOutputChannel(c[0], gain)
                        * p.maxPosW[lr] * posScale;
                double np = emulateOutputChannel(c[1], gain)
                        * p.maxNegW[lr] * posScale;
                double pn = emulateOutputChannel(c[2], gain)
                        * p.maxPosW[lr] * negScale;
                double nn = emulateOutputChannel(c[3], gain)
                        * p.maxNegW[lr] * negScale;
                dot += pp + nn - pn - np;
            }
            output[sourceRow] = dot;
        }

        return new IsolatedRowsCpuEstimate(p.quantizedCpu, output, gains, predictedMax);
    }

    /** CPU-only numerical model of the packed physical layout. */
    public synchronized CpuEstimate estimateCpuOnly(float[][] weights, float[] vector) {
        validate(weights, vector);
        Prepared prepared = prepare(weights, vector);
        CpuPassEstimate pos = estimateActivationPassCpu(
                prepared.logical, vector, true, prepared.sumPosX);
        CpuPassEstimate neg = estimateActivationPassCpu(
                prepared.logical, vector, false, prepared.sumNegX);

        double[] outputQuantizedCpu = new double[SOURCE_ROWS];
        for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
            int sourceRow = lr / GROUPS;
            double epp = emulateOutputChannel(pos.redCenters[lr], pos.gain)
                    * prepared.maxPosW[lr] * prepared.sumPosX / pos.gain;
            double enp = emulateOutputChannel(pos.greenCenters[lr], pos.gain)
                    * prepared.maxNegW[lr] * prepared.sumPosX / pos.gain;
            double epn = emulateOutputChannel(neg.redCenters[lr], neg.gain)
                    * prepared.maxPosW[lr] * prepared.sumNegX / neg.gain;
            double enn = emulateOutputChannel(neg.greenCenters[lr], neg.gain)
                    * prepared.maxNegW[lr] * prepared.sumNegX / neg.gain;
            outputQuantizedCpu[sourceRow] += epp + enn - epn - enp;
        }

        return new CpuEstimate(
                prepared.exactCpu,
                prepared.quantizedCpu,
                outputQuantizedCpu,
                pos.gain,
                neg.gain,
                pos.predictedMaxCenter,
                neg.predictedMaxCenter);
    }

    private SignedPrepared prepareSigned(
            Prepared p, float[][] weights, float[] vector) {
        BufferedImage logical = new BufferedImage(
                SIGNED_PHYSICAL, SIGNED_PHYSICAL, BufferedImage.TYPE_INT_RGB);

        for (int sourceRow = 0; sourceRow < SOURCE_ROWS; sourceRow++) {
            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;
                int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;

                for (int i = from; i < to; i++) {
                    float w = weights[sourceRow][i];
                    float x = vector[i];
                    int qp = p.maxPosW[lr] > 0.0f && w > 0.0f
                            ? clampByte(Math.round(255.0f * w / p.maxPosW[lr])) : 0;
                    int qn = p.maxNegW[lr] > 0.0f && w < 0.0f
                            ? clampByte(Math.round(255.0f * (-w) / p.maxNegW[lr])) : 0;

                    if (x > 0.0f) {
                        setSignedSlotChannel(logical, baseSlot, i, qp);       // PP
                        setSignedSlotChannel(logical, baseSlot + 1, i, qn);  // NP
                    } else if (x < 0.0f) {
                        setSignedSlotChannel(logical, baseSlot + 2, i, qp);  // PN
                        setSignedSlotChannel(logical, baseSlot + 3, i, qn);  // NN
                    }
                }
            }
        }

        boolean active = p.sumPosX > 0.0f || p.sumNegX > 0.0f;
        SignedPassEstimate estimate = estimateSignedPassCpu(
                logical, vector, p.sumPosX, p.sumNegX);
        return new SignedPrepared(logical, p.sumPosX, p.sumNegX, active, estimate);
    }

    private SignedPassEstimate estimateSignedPassCpu(
            BufferedImage logical, float[] vector, float sumPosX, float sumNegX) {
        double[][] centers = new double[LOGICAL_ROWS][SIGNED_SLOTS_PER_LOGICAL];
        if (!(sumPosX > 0.0f) && !(sumNegX > 0.0f)) {
            return new SignedPassEstimate(1.0, 0.0, centers);
        }

        float[] kernel = baseSignNormalizedKernel(vector, sumPosX, sumNegX);
        double predictedMaxCenter = 0.0;
        for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
            int baseSlot = lr * SIGNED_SLOTS_PER_LOGICAL;
            for (int c = 0; c < SIGNED_SLOTS_PER_LOGICAL; c++) {
                double center = 0.0;
                for (int i = 0; i < ELEMENTS; i++) {
                    center += signedSlotChannelAt(logical, baseSlot + c, i)
                            / 255.0 * kernel[i];
                }
                centers[lr][c] = center;
                predictedMaxCenter = Math.max(predictedMaxCenter, center);
            }
        }

        double gain = 1.0;
        if (predictedMaxCenter > 0.0) {
            gain = Math.min(MAX_GAIN, HEADROOM / predictedMaxCenter);
            if (gain < 1.0) gain = 1.0;
        }
        return new SignedPassEstimate(gain, predictedMaxCenter, centers);
    }

    private double[] signedOutputQuantizedCpu(Prepared p, SignedPrepared sp) {
        double[] output = new double[SOURCE_ROWS];
        if (!sp.active) return output;

        double posScale = sp.sumPosX / sp.estimate.gain;
        double negScale = sp.sumNegX / sp.estimate.gain;
        for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
            int sourceRow = lr / GROUPS;
            double[] c = sp.estimate.centers[lr];
            double pp = emulateOutputChannel(c[0], sp.estimate.gain)
                    * p.maxPosW[lr] * posScale;
            double np = emulateOutputChannel(c[1], sp.estimate.gain)
                    * p.maxNegW[lr] * posScale;
            double pn = emulateOutputChannel(c[2], sp.estimate.gain)
                    * p.maxPosW[lr] * negScale;
            double nn = emulateOutputChannel(c[3], sp.estimate.gain)
                    * p.maxNegW[lr] * negScale;
            output[sourceRow] += pp + nn - pn - np;
        }
        return output;
    }

    /**
     * V6.32.0: preserve the single physical shader stage while restoring the
     * dynamic range of the historical two-pass G3 path. Positive activations
     * are normalized by sumPosX and negative activations by sumNegX. The sign
     * itself is still encoded only by PP/NP/PN/NN source routing, so all slots
     * remain evaluable by one ConvolveOp.
     */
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

    /** V6.32.0 packing-only preparation: no CPU reference MATVEC. */
    private Prepared prepareProduction(float[][] weights, float[] vector) {
        float[] maxPosW = new float[LOGICAL_ROWS];
        float[] maxNegW = new float[LOGICAL_ROWS];

        for (int sourceRow = 0; sourceRow < SOURCE_ROWS; sourceRow++) {
            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;
                for (int i = from; i < to; i++) {
                    float w = weights[sourceRow][i];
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

        // logical/exactCpu/quantizedCpu are intentionally unused by the
        // production sign-folded path. Empty arrays make accidental use fail
        // conspicuously instead of silently performing a CPU MATVEC.
        return new Prepared(
                null, maxPosW, maxNegW, new double[0], new double[0],
                sumPosX, sumNegX, activeGroups);
    }

    private Prepared prepare(float[][] weights, float[] vector) {
        float[] maxPosW = new float[LOGICAL_ROWS];
        float[] maxNegW = new float[LOGICAL_ROWS];
        double[] exactCpu = new double[SOURCE_ROWS];
        double[] quantizedCpu = new double[SOURCE_ROWS];
        BufferedImage logical =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);

        for (int sourceRow = 0; sourceRow < SOURCE_ROWS; sourceRow++) {
            for (int group = 0; group < GROUPS; group++) {
                int lr = sourceRow * GROUPS + group;
                int from = (group * ELEMENTS) / GROUPS;
                int to = ((group + 1) * ELEMENTS) / GROUPS;

                for (int i = from; i < to; i++) {
                    float w = weights[sourceRow][i];
                    float x = vector[i];
                    exactCpu[sourceRow] += (double) w * x;
                    if (w > 0.0f) maxPosW[lr] = Math.max(maxPosW[lr], w);
                    if (w < 0.0f) maxNegW[lr] = Math.max(maxNegW[lr], -w);
                }

                int posSlot = lr * 2;
                int negSlot = posSlot + 1;
                for (int i = from; i < to; i++) {
                    float w = weights[sourceRow][i];
                    int qp = maxPosW[lr] > 0.0f && w > 0.0f
                            ? clampByte(Math.round(255.0f * w / maxPosW[lr])) : 0;
                    int qn = maxNegW[lr] > 0.0f && w < 0.0f
                            ? clampByte(Math.round(255.0f * (-w) / maxNegW[lr])) : 0;
                    setSlotChannel(logical, posSlot, i, qp);
                    setSlotChannel(logical, negSlot, i, qn);

                    double qw = w > 0.0f && maxPosW[lr] > 0.0f
                            ? maxPosW[lr] * qp / 255.0
                            : (w < 0.0f && maxNegW[lr] > 0.0f
                                ? -maxNegW[lr] * qn / 255.0 : 0.0);
                    quantizedCpu[sourceRow] += qw * vector[i];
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

        return new Prepared(
                logical, maxPosW, maxNegW, exactCpu, quantizedCpu,
                sumPosX, sumNegX, activeGroups);
    }

    private PassResult executeActivationPass(
            BufferedImage logical,
            float[] vector,
            boolean positive,
            float sumX) {
        if (!(sumX > 0.0f)) {
            return new PassResult(true, null, 0, 0,
                    1.0, 0.0, new double[LOGICAL_ROWS], new double[LOGICAL_ROWS],
                    "activation sign is zero");
        }

        CpuPassEstimate estimate = estimateActivationPassCpu(
                logical, vector, positive, sumX);
        float[] kernel = baseKernel(vector, positive, sumX);
        for (int i = 0; i < kernel.length; i++) {
            kernel[i] *= (float) estimate.gain;
        }

        PhoenixAwtGpuOps.GpuOnlyExecution ex =
                gpuOps.executeSingleGpuOnly(
                        managedSource, gpuOps.weightedNeighborhood5x5(kernel));
        return new PassResult(
                ex.certified(), ex.output(), ex.certified() ? 1 : 0,
                ex.readbacks(), estimate.gain, estimate.predictedMaxCenter,
                estimate.redCenters, estimate.greenCenters, ex.detail());
    }

    private CpuPassEstimate estimateActivationPassCpu(
            BufferedImage logical,
            float[] vector,
            boolean positive,
            float sumX) {
        if (!(sumX > 0.0f)) {
            return new CpuPassEstimate(
                    1.0, 0.0, new double[LOGICAL_ROWS], new double[LOGICAL_ROWS]);
        }

        float[] kernel = baseKernel(vector, positive, sumX);
        double[] redCenters = new double[LOGICAL_ROWS];
        double[] greenCenters = new double[LOGICAL_ROWS];
        double predictedMaxCenter = 0.0;
        for (int lr = 0; lr < LOGICAL_ROWS; lr++) {
            int posSlot = lr * 2;
            int negSlot = posSlot + 1;
            double red = 0.0;
            double green = 0.0;
            for (int i = 0; i < ELEMENTS; i++) {
                double k = kernel[i];
                red += slotChannelAt(logical, posSlot, i) / 255.0 * k;
                green += slotChannelAt(logical, negSlot, i) / 255.0 * k;
            }
            redCenters[lr] = red;
            greenCenters[lr] = green;
            predictedMaxCenter = Math.max(
                    predictedMaxCenter, Math.max(red, green));
        }

        double gain = 1.0;
        if (predictedMaxCenter > 0.0) {
            gain = Math.min(MAX_GAIN, HEADROOM / predictedMaxCenter);
            if (gain < 1.0) gain = 1.0;
        }
        return new CpuPassEstimate(gain, predictedMaxCenter, redCenters, greenCenters);
    }

    private static float[] baseKernel(float[] vector, boolean positive, float sumX) {
        float[] kernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            kernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }
        return kernel;
    }

    private void ensureWarm() {
        if (warm) return;
        BufferedImage seed =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL; y++) {
            for (int x = 0; x < PHYSICAL; x++) {
                int r = (x * 13 + y * 5 + 17) & 0xff;
                int g = (x * 7 + y * 11 + 31) & 0xff;
                int b = (x * 3 + y * 17 + 47) & 0xff;
                seed.setRGB(x, y, (r << 16) | (g << 8) | b);
            }
        }
        Graphics2D g = managedSource.createGraphics();
        try {
            g.drawImage(seed, 0, 0, null);
        } finally {
            g.dispose();
        }
        float[] gaussian = {
                1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6,
                4,16,24,16,4, 1,4,6,4,1
        };
        for (int i = 0; i < gaussian.length; i++) gaussian[i] /= 256.0f;
        PhoenixAwtGpuOp op = gpuOps.weightedNeighborhood5x5(gaussian);
        for (int attempt = 1; attempt <= 4; attempt++) {
            PhoenixAwtGpuOps.GpuOnlyExecution ex =
                    gpuOps.executeSingleGpuOnly(managedSource, op);
            warmDetail = "attempt=" + attempt + "; " + ex.detail();
            if (ex.certified()) {
                warm = true;
                return;
            }
        }
    }

    private static void validate(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != SOURCE_ROWS) {
            throw new IllegalArgumentException("packed G3 requires exactly 16 source rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("packed G3 requires exactly 25 activations");
        }
        for (int r = 0; r < SOURCE_ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "packed G3 source row " + r + " must contain 25 weights");
            }
        }
    }

    private static ErrorStats errorStats(double[] gpu, double[] cpu) {
        int useful = 0;
        double maxAbs = 0.0;
        double maxRel = 0.0;
        double maxScaled = 0.0;
        double sumScaled = 0.0;
        int worstRow = -1;
        for (int r = 0; r < SOURCE_ROWS; r++) {
            double abs = Math.abs(gpu[r] - cpu[r]);
            double rel = abs / Math.max(1.0e-9, Math.abs(cpu[r]));
            double scaled = abs / Math.max(1.0e-2, Math.abs(cpu[r]));
            if (Double.isFinite(scaled) && (abs <= 1.0e-3 || scaled <= 0.10)) useful++;
            maxAbs = Math.max(maxAbs, abs);
            maxRel = Math.max(maxRel, rel);
            if (scaled > maxScaled) {
                maxScaled = scaled;
                worstRow = r;
            }
            sumScaled += scaled;
        }
        return new ErrorStats(
                useful, maxAbs, maxRel, maxScaled, sumScaled / SOURCE_ROWS, worstRow);
    }

    private static void setSlotChannel(
            BufferedImage image, int slot, int element, int value) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = (tile % GRID) * TILE;
        int tileY = (tile / GRID) * TILE;
        int x = tileX + (element % TILE);
        int y = tileY + (element / TILE);
        int rgb = image.getRGB(x, y) & 0x00ffffff;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int mask = 0xff << shift;
        rgb = (rgb & ~mask) | ((value & 0xff) << shift);
        image.setRGB(x, y, rgb);
    }

    private static int slotChannel(BufferedImage image, int slot) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = (tile % GRID) * TILE;
        int tileY = (tile / GRID) * TILE;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int rgb = image.getRGB(tileX + 2, tileY + 2);
        return (rgb >>> shift) & 0xff;
    }

    private static int slotChannelAtAtlas(
            BufferedImage image, int offsetX, int offsetY, int slot) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = offsetX + (tile % GRID) * TILE;
        int tileY = offsetY + (tile / GRID) * TILE;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int rgb = image.getRGB(tileX + 2, tileY + 2);
        return (rgb >>> shift) & 0xff;
    }

    private static int slotChannelAt(BufferedImage image, int slot, int element) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = (tile % GRID) * TILE;
        int tileY = (tile / GRID) * TILE;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int rgb = image.getRGB(
                tileX + (element % TILE), tileY + (element / TILE));
        return (rgb >>> shift) & 0xff;
    }

    private static void setSignedSlotChannel(
            BufferedImage image, int slot, int element, int value) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = (tile % SIGNED_GRID) * TILE;
        int tileY = (tile / SIGNED_GRID) * TILE;
        int x = tileX + (element % TILE);
        int y = tileY + (element / TILE);
        int rgb = image.getRGB(x, y) & 0x00ffffff;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int mask = 0xff << shift;
        rgb = (rgb & ~mask) | ((value & 0xff) << shift);
        image.setRGB(x, y, rgb);
    }

    private static int signedSlotChannelAt(
            BufferedImage image, int slot, int element) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = (tile % SIGNED_GRID) * TILE;
        int tileY = (tile / SIGNED_GRID) * TILE;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int rgb = image.getRGB(
                tileX + (element % TILE), tileY + (element / TILE));
        return (rgb >>> shift) & 0xff;
    }

    private static int signedSlotChannelAtAtlas(
            BufferedImage image, int offsetX, int offsetY, int slot) {
        int tile = slot / CHANNELS;
        int channel = slot % CHANNELS;
        int tileX = offsetX + (tile % SIGNED_GRID) * TILE;
        int tileY = offsetY + (tile / SIGNED_GRID) * TILE;
        int shift = channel == 0 ? 16 : (channel == 1 ? 8 : 0);
        int rgb = image.getRGB(tileX + 2, tileY + 2);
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
            BufferedImage logical,
            float[] maxPosW,
            float[] maxNegW,
            double[] exactCpu,
            double[] quantizedCpu,
            float sumPosX,
            float sumNegX,
            int activeGroups) {}

    private record CpuPassEstimate(
            double gain,
            double predictedMaxCenter,
            double[] redCenters,
            double[] greenCenters) {}

    private record PassResult(
            boolean certified,
            BufferedImage output,
            int gpuStages,
            int readbacks,
            double gain,
            double predictedMaxCenter,
            double[] redCenters,
            double[] greenCenters,
            String detail) {}

    private record SignedPassEstimate(
            double gain,
            double predictedMaxCenter,
            double[][] centers) {}

    private record SignedPrepared(
            BufferedImage logical,
            float sumPosX,
            float sumNegX,
            boolean active,
            SignedPassEstimate estimate) {}

    private record ErrorStats(
            int usefulRows,
            double maxAbs,
            double maxRel,
            double maxScaled,
            double meanScaled,
            int worstRow) {}

    public record BatchItemResult(
            boolean certifiedPhysicalGpuPath,
            int activeGroups,
            int usefulRows,
            double[] cpuDots,
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots,
            double maxAbsError,
            double maxRelativeError,
            double maxScaledError,
            double meanScaledError,
            int worstRow) {
        public BatchItemResult {
            cpuDots = Arrays.copyOf(cpuDots, cpuDots.length);
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
        }
    }

    public record BatchResult(
            boolean certifiedPhysicalGpuPath,
            BatchItemResult[] items,
            int gpuStages,
            int readbacks,
            int residentCopies,
            int sourceWarmupFlushes,
            int preparedFallbacks,
            int atlasFlushes,
            boolean directAtlas,
            boolean directAtlasFallback,
            int atlasColumns,
            int atlasRows,
            int tileWidth,
            int tileHeight,
            String detail) {
        public BatchResult {
            items = Arrays.copyOf(items, items.length);
        }
    }

    public record ProductionBatchItemResult(
            boolean certifiedPhysicalGpuPath,
            int activeGroups,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots) {
        public ProductionBatchItemResult {
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
        }
    }

    public record ProductionBatchResult(
            boolean certifiedPhysicalGpuPath,
            ProductionBatchItemResult[] items,
            int gpuStages,
            int readbacks,
            int residentCopies,
            int sourceWarmupFlushes,
            int preparedFallbacks,
            int atlasFlushes,
            boolean directAtlas,
            boolean directAtlasFallback,
            int atlasColumns,
            int atlasRows,
            int tileWidth,
            int tileHeight,
            String detail) {
        public ProductionBatchResult {
            items = Arrays.copyOf(items, items.length);
        }
    }

    public record IsolatedRowsCpuEstimate(
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double[] gains,
            double[] predictedMaxCenters) {
        public IsolatedRowsCpuEstimate {
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            gains = Arrays.copyOf(gains, gains.length);
            predictedMaxCenters = Arrays.copyOf(
                    predictedMaxCenters, predictedMaxCenters.length);
        }
    }

    public record CpuEstimate(
            double[] cpuDots,
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double positiveGain,
            double negativeGain,
            double positivePredictedMaxCenter,
            double negativePredictedMaxCenter) {
        public CpuEstimate {
            cpuDots = Arrays.copyOf(cpuDots, cpuDots.length);
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
        }
    }

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int activeGroups,
            int usefulRows,
            double[] cpuDots,
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots,
            double maxAbsError,
            double maxRelativeError,
            double maxScaledError,
            double meanScaledError,
            int worstRow,
            int gpuStages,
            int readbacks,
            double positiveGain,
            double negativeGain,
            double positivePredictedMaxCenter,
            double negativePredictedMaxCenter,
            String detail) {
        public Result {
            cpuDots = Arrays.copyOf(cpuDots, cpuDots.length);
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
        }
    }
}
