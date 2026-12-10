package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0: panel16 de alta precisión con ganancia adaptativa de salida.
 *
 * Conserva exactamente la ruta física ya certificada:
 * TYPE_INT_RGB -> OGLBufImgOps ConvolveOp 5x5 -> FBO -> readback.
 * La diferencia es numérica: antes de cada pass de activación se estima el
 * máximo valor normalizado que producirán los centros R/G de los 16 tiles.
 * El kernel se amplifica hasta un headroom seguro y, al reconstruir el dot,
 * se divide por la misma ganancia. Así se aprovecha una fracción mucho mayor
 * del rango 0..255 del FBO y disminuye el escalón de cuantización del readback.
 *
 * No usa SSBO/compute shader ni binding OpenGL directo.
 */
public final class PhoenixAwtOglFragmentDot25PanelAdaptive {

    public static final int ROWS = 16;
    public static final int ELEMENTS = 25;
    private static final int GRID = 4;
    private static final int TILE = 5;
    private static final int PHYSICAL = 32;
    private static final double HEADROOM = 0.92;
    private static final double MAX_GAIN = 32.0;

    private final PhoenixAwtGpuOps gpuOps;
    private final BufferedImage managedSource =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private boolean warm;
    private String warmDetail = "not warmed";

    PhoenixAwtOglFragmentDot25PanelAdaptive(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("adaptive panel16 requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("adaptive panel16 requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "adaptive panel16 row " + r + " must contain 25 weights");
            }
        }

        ensureWarm();

        float[] maxPosW = new float[ROWS];
        float[] maxNegW = new float[ROWS];
        double[] cpu = new double[ROWS];
        double[] quantizedCpu = new double[ROWS];

        BufferedImage logical =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int r = 0; r < ROWS; r++) {
            int tileX = (r % GRID) * TILE;
            int tileY = (r / GRID) * TILE;
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                float x = vector[i];
                cpu[r] += (double) w * x;
                if (w > 0.0f) maxPosW[r] = Math.max(maxPosW[r], w);
                if (w < 0.0f) maxNegW[r] = Math.max(maxNegW[r], -w);
            }
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                int qr = maxPosW[r] > 0.0f && w > 0.0f
                        ? clampByte(Math.round(255.0f * w / maxPosW[r])) : 0;
                int qg = maxNegW[r] > 0.0f && w < 0.0f
                        ? clampByte(Math.round(255.0f * (-w) / maxNegW[r])) : 0;
                logical.setRGB(tileX + (i % TILE), tileY + (i / TILE),
                        (qr << 16) | (qg << 8));
                double qw = w > 0.0f && maxPosW[r] > 0.0f
                        ? maxPosW[r] * qr / 255.0
                        : (w < 0.0f && maxNegW[r] > 0.0f
                            ? -maxNegW[r] * qg / 255.0 : 0.0);
                quantizedCpu[r] += qw * vector[i];
            }
        }

        Graphics2D g = managedSource.createGraphics();
        try {
            g.drawImage(logical, 0, 0, null);
        } finally {
            g.dispose();
        }

        float sumPosX = 0.0f;
        float sumNegX = 0.0f;
        for (float x : vector) {
            if (x > 0.0f) sumPosX += x;
            else if (x < 0.0f) sumNegX += -x;
        }

        PassResult pos = executeActivationPass(logical, vector, true, sumPosX);
        PassResult neg = executeActivationPass(logical, vector, false, sumNegX);

        // V6.32.0: CPU emulation of the second quantization boundary: the
        // 8-bit FBO/readback pixel after ConvolveOp. This is intentionally
        // separate from quantizedCpu[], which models only Q8 weight input.
        double[] outputQuantizedCpu = new double[ROWS];
        double[] gpu = new double[ROWS];
        double[] abs = new double[ROWS];
        double[] rel = new double[ROWS];
        double[] scaled = new double[ROWS];
        boolean[] useful = new boolean[ROWS];
        int usefulRows = 0;
        double maxAbs = 0.0;
        double maxRel = 0.0;
        double maxScaled = 0.0;
        double sumAbs = 0.0;
        double sumRel = 0.0;
        double sumScaled = 0.0;

        for (int r = 0; r < ROWS; r++) {
            double pp = pos.output == null ? 0.0
                    : channel(pos.output, r, 16) / 255.0
                    * maxPosW[r] * sumPosX / pos.gain;
            double np = pos.output == null ? 0.0
                    : channel(pos.output, r, 8) / 255.0
                    * maxNegW[r] * sumPosX / pos.gain;
            double pn = neg.output == null ? 0.0
                    : channel(neg.output, r, 16) / 255.0
                    * maxPosW[r] * sumNegX / neg.gain;
            double nn = neg.output == null ? 0.0
                    : channel(neg.output, r, 8) / 255.0
                    * maxNegW[r] * sumNegX / neg.gain;

            gpu[r] = pp + nn - pn - np;

            double epp = emulateOutputChannel(pos.redCenters[r], pos.gain)
                    * maxPosW[r] * sumPosX / pos.gain;
            double enp = emulateOutputChannel(pos.greenCenters[r], pos.gain)
                    * maxNegW[r] * sumPosX / pos.gain;
            double epn = emulateOutputChannel(neg.redCenters[r], neg.gain)
                    * maxPosW[r] * sumNegX / neg.gain;
            double enn = emulateOutputChannel(neg.greenCenters[r], neg.gain)
                    * maxNegW[r] * sumNegX / neg.gain;
            outputQuantizedCpu[r] = epp + enn - epn - enp;

            abs[r] = Math.abs(gpu[r] - cpu[r]);
            rel[r] = abs[r] / Math.max(1.0e-9, Math.abs(cpu[r]));
            scaled[r] = abs[r] / Math.max(1.0e-2, Math.abs(cpu[r]));
            useful[r] = Double.isFinite(scaled[r])
                    && (abs[r] <= 1.0e-3 || scaled[r] <= 0.10);
            if (useful[r]) usefulRows++;
            maxAbs = Math.max(maxAbs, abs[r]);
            maxRel = Math.max(maxRel, rel[r]);
            maxScaled = Math.max(maxScaled, scaled[r]);
            sumAbs += abs[r];
            sumRel += rel[r];
            sumScaled += scaled[r];
        }

        int gpuStages = pos.gpuStages + neg.gpuStages;
        int readbacks = pos.readbacks + neg.readbacks;
        boolean physical = gpuStages > 0 && pos.certified && neg.certified;

        return new Result(
                physical, usefulRows, cpu, quantizedCpu, outputQuantizedCpu,
                gpu, abs, rel, scaled, useful,
                maxAbs, maxRel, maxScaled,
                sumAbs / ROWS, sumRel / ROWS, sumScaled / ROWS,
                gpuStages, readbacks,
                pos.gain, neg.gain,
                pos.predictedMaxCenter, neg.predictedMaxCenter,
                "adaptivePanel16 rows=16 elements=25 physical=32x32 TYPE_INT_RGB; "
                + "R=positiveWeight G=negativeWeight; activation sign split 2-pass; "
                + "headroom=" + HEADROOM + "; maxGain=" + MAX_GAIN
                + "; posGain=" + pos.gain + "; negGain=" + neg.gain
                + "; posPredictedMaxCenter=" + pos.predictedMaxCenter
                + "; negPredictedMaxCenter=" + neg.predictedMaxCenter
                + "; persistentManagedTexture=true; warmDetail=" + warmDetail
                + "; pos=" + pos.detail + "; neg=" + neg.detail);
    }


    /**
     * V6.32.0: CPU-only numerical model of the adaptive panel.
     *
     * This reproduces both quantization boundaries used by the physical path:
     * Q8 RGB weight encoding and Q8 FBO/output-byte quantization, including the
     * exact panel-wide adaptive gain decision. No GPU operation or readback is
     * issued. It is used only to select which chunks merit physical refinement.
     */
    public synchronized CpuEstimate estimateCpuOnly(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("adaptive panel16 requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("adaptive panel16 requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "adaptive panel16 row " + r + " must contain 25 weights");
            }
        }

        float[] maxPosW = new float[ROWS];
        float[] maxNegW = new float[ROWS];
        int[][] redQ = new int[ROWS][ELEMENTS];
        int[][] greenQ = new int[ROWS][ELEMENTS];
        double[] quantizedCpu = new double[ROWS];

        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                if (w > 0.0f) maxPosW[r] = Math.max(maxPosW[r], w);
                if (w < 0.0f) maxNegW[r] = Math.max(maxNegW[r], -w);
            }
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                int qr = maxPosW[r] > 0.0f && w > 0.0f
                        ? clampByte(Math.round(255.0f * w / maxPosW[r])) : 0;
                int qg = maxNegW[r] > 0.0f && w < 0.0f
                        ? clampByte(Math.round(255.0f * (-w) / maxNegW[r])) : 0;
                redQ[r][i] = qr;
                greenQ[r][i] = qg;
                double qw = w > 0.0f && maxPosW[r] > 0.0f
                        ? maxPosW[r] * qr / 255.0
                        : (w < 0.0f && maxNegW[r] > 0.0f
                            ? -maxNegW[r] * qg / 255.0 : 0.0);
                quantizedCpu[r] += qw * vector[i];
            }
        }

        float sumPosX = 0.0f;
        float sumNegX = 0.0f;
        for (float x : vector) {
            if (x > 0.0f) sumPosX += x;
            else if (x < 0.0f) sumNegX += -x;
        }

        CpuPassEstimate pos = estimateActivationPassCpu(
                redQ, greenQ, vector, true, sumPosX);
        CpuPassEstimate neg = estimateActivationPassCpu(
                redQ, greenQ, vector, false, sumNegX);

        double[] outputQuantizedCpu = new double[ROWS];
        for (int r = 0; r < ROWS; r++) {
            double epp = emulateOutputChannel(pos.redCenters[r], pos.gain)
                    * maxPosW[r] * sumPosX / pos.gain;
            double enp = emulateOutputChannel(pos.greenCenters[r], pos.gain)
                    * maxNegW[r] * sumPosX / pos.gain;
            double epn = emulateOutputChannel(neg.redCenters[r], neg.gain)
                    * maxPosW[r] * sumNegX / neg.gain;
            double enn = emulateOutputChannel(neg.greenCenters[r], neg.gain)
                    * maxNegW[r] * sumNegX / neg.gain;
            outputQuantizedCpu[r] = epp + enn - epn - enp;
        }

        return new CpuEstimate(
                quantizedCpu, outputQuantizedCpu,
                pos.gain, neg.gain,
                pos.predictedMaxCenter, neg.predictedMaxCenter);
    }

    private CpuPassEstimate estimateActivationPassCpu(
            int[][] redQ,
            int[][] greenQ,
            float[] vector,
            boolean positive,
            float sumX) {
        if (!(sumX > 0.0f)) {
            return new CpuPassEstimate(1.0, 0.0,
                    new double[ROWS], new double[ROWS]);
        }

        float[] baseKernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            baseKernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }

        double predictedMaxCenter = 0.0;
        double[] redCenters = new double[ROWS];
        double[] greenCenters = new double[ROWS];
        for (int r = 0; r < ROWS; r++) {
            double red = 0.0;
            double green = 0.0;
            for (int i = 0; i < ELEMENTS; i++) {
                double k = baseKernel[i];
                red += redQ[r][i] / 255.0 * k;
                green += greenQ[r][i] / 255.0 * k;
            }
            redCenters[r] = red;
            greenCenters[r] = green;
            predictedMaxCenter = Math.max(
                    predictedMaxCenter, Math.max(red, green));
        }

        double gain = 1.0;
        if (predictedMaxCenter > 0.0) {
            gain = Math.min(MAX_GAIN, HEADROOM / predictedMaxCenter);
            if (gain < 1.0) gain = 1.0;
        }
        return new CpuPassEstimate(
                gain, predictedMaxCenter, redCenters, greenCenters);
    }

    private PassResult executeActivationPass(
            BufferedImage logical,
            float[] vector,
            boolean positive,
            float sumX) {

        if (!(sumX > 0.0f)) {
            return new PassResult(true, null, 0, 0,
                    1.0, 0.0, new double[ROWS], new double[ROWS],
                    "activation sign is zero");
        }

        float[] baseKernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            baseKernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }

        double predictedMaxCenter = 0.0;
        double[] redCenters = new double[ROWS];
        double[] greenCenters = new double[ROWS];
        for (int r = 0; r < ROWS; r++) {
            int tileX = (r % GRID) * TILE;
            int tileY = (r / GRID) * TILE;
            double red = 0.0;
            double green = 0.0;
            for (int i = 0; i < ELEMENTS; i++) {
                int rgb = logical.getRGB(
                        tileX + (i % TILE), tileY + (i / TILE));
                double k = baseKernel[i];
                red += ((rgb >>> 16) & 0xff) / 255.0 * k;
                green += ((rgb >>> 8) & 0xff) / 255.0 * k;
            }
            redCenters[r] = red;
            greenCenters[r] = green;
            predictedMaxCenter = Math.max(predictedMaxCenter, Math.max(red, green));
        }

        double gain = 1.0;
        if (predictedMaxCenter > 0.0) {
            gain = Math.min(MAX_GAIN, HEADROOM / predictedMaxCenter);
            if (gain < 1.0) gain = 1.0;
        }

        float[] kernel = Arrays.copyOf(baseKernel, baseKernel.length);
        for (int i = 0; i < kernel.length; i++) {
            kernel[i] *= (float) gain;
        }

        PhoenixAwtGpuOps.GpuOnlyExecution ex =
                gpuOps.executeSingleGpuOnly(
                        managedSource,
                        gpuOps.weightedNeighborhood5x5(kernel));

        return new PassResult(
                ex.certified(), ex.output(), ex.certified() ? 1 : 0,
                ex.readbacks(), gain, predictedMaxCenter,
                redCenters, greenCenters, ex.detail());
    }

    private void ensureWarm() {
        if (warm) return;
        BufferedImage seed =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL; y++) {
            for (int x = 0; x < PHYSICAL; x++) {
                int r = (x * 13 + y * 5 + 17) & 0xff;
                int gg = (x * 7 + y * 11 + 31) & 0xff;
                seed.setRGB(x, y, (r << 16) | (gg << 8));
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

    private static int channel(BufferedImage image, int row, int shift) {
        int tileX = (row % GRID) * TILE;
        int tileY = (row / GRID) * TILE;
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


    private record CpuPassEstimate(
            double gain,
            double predictedMaxCenter,
            double[] redCenters,
            double[] greenCenters) {}

    public record CpuEstimate(
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double positiveGain,
            double negativeGain,
            double positivePredictedMaxCenter,
            double negativePredictedMaxCenter) {
        public CpuEstimate {
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
        }
    }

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

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int usefulRows,
            double[] cpuDots,
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots,
            double[] fragmentGpuDots,
            double[] absErrors,
            double[] relativeErrors,
            double[] scaledErrors,
            boolean[] useful,
            double maxAbsError,
            double maxRelativeError,
            double maxScaledError,
            double meanAbsError,
            double meanRelativeError,
            double meanScaledError,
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
            outputQuantizedCpuDots = Arrays.copyOf(outputQuantizedCpuDots, outputQuantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
            absErrors = Arrays.copyOf(absErrors, absErrors.length);
            relativeErrors = Arrays.copyOf(relativeErrors, relativeErrors.length);
            scaledErrors = Arrays.copyOf(scaledErrors, scaledErrors.length);
            useful = Arrays.copyOf(useful, useful.length);
        }
    }
}
