package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0: panel16 Q8 con reconstruccion HDR multi-exposure del readback.
 *
 * Mantiene la ruta fisica certificada de Phoenix:
 * TYPE_INT_RGB -> OGLBufImgOps ConvolveOp 5x5 -> FBO -> readback.
 *
 * El limite observado en V6.32.0/V6.32.0 no era principalmente la
 * cuantizacion Q8 de los pesos (CPU-Q8 ~= 2% en la fila problematica), sino
 * que una unica ganancia compartida por todo el panel dejaba filas de baja
 * energia usando pocos niveles del FBO de 8 bits. Esta clase ejecuta una
 * pequena escalera de exposiciones 1x,2x,4x,8x,16x,32x y cada fila/canal
 * reconstruye desde la exposicion mas alta que puede usar sin saturar.
 *
 * No usa SSBO/compute shader ni binding OpenGL directo.
 */
public final class PhoenixAwtOglFragmentDot25PanelHdr16 {

    public static final int ROWS = 16;
    public static final int ELEMENTS = 25;
    private static final int GRID = 4;
    private static final int TILE = 5;
    private static final int PHYSICAL = 32;
    private static final double HEADROOM = 0.90;
    private static final int SATURATION_BYTE = 250;
    private static final double[] EXPOSURES = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};

    private final PhoenixAwtGpuOps gpuOps;
    private final BufferedImage managedSource =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private boolean warm;
    private String warmDetail = "not warmed";

    PhoenixAwtOglFragmentDot25PanelHdr16(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("HDR panel16 requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("HDR panel16 requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "HDR panel16 row " + r + " must contain 25 weights");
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
                cpu[r] += (double) w * vector[i];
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

        copyToManaged(logical, managedSource);

        float sumPosX = 0.0f;
        float sumNegX = 0.0f;
        for (float x : vector) {
            if (x > 0.0f) sumPosX += x;
            else if (x < 0.0f) sumNegX += -x;
        }

        ExposureSet pos = executeExposureSet(logical, vector, true, sumPosX, "pos");
        ExposureSet neg = executeExposureSet(logical, vector, false, sumNegX, "neg");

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
            double pp = decode(pos, r, 16, maxPosW[r], sumPosX);
            double np = decode(pos, r, 8, maxNegW[r], sumPosX);
            double pn = decode(neg, r, 16, maxPosW[r], sumNegX);
            double nn = decode(neg, r, 8, maxNegW[r], sumNegX);

            gpu[r] = pp + nn - pn - np;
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

        GainStats gainStats = GainStats.of(pos, neg);

        return new Result(
                physical, usefulRows, cpu, quantizedCpu, gpu,
                abs, rel, scaled, useful,
                maxAbs, maxRel, maxScaled,
                sumAbs / ROWS, sumRel / ROWS, sumScaled / ROWS,
                gpuStages, readbacks,
                pos.exposuresExecuted, neg.exposuresExecuted,
                gainStats.min, gainStats.max, gainStats.mean,
                pos.fallbacks + neg.fallbacks,
                "hdrPanel16 rows=16 elements=25 physical=32x32 TYPE_INT_RGB; "
                + "R=positiveWeight G=negativeWeight; activation sign split; "
                + "exposures=" + Arrays.toString(EXPOSURES)
                + "; per-row/per-channel highest safe exposure; headroom=" + HEADROOM
                + "; saturationByte=" + SATURATION_BYTE
                + "; persistentManagedTexture=true; warmDetail=" + warmDetail
                + "; pos=" + pos.detail + "; neg=" + neg.detail);
    }

    private ExposureSet executeExposureSet(
            BufferedImage logical,
            float[] vector,
            boolean positive,
            float sumX,
            String label) {

        double[][] selectedGain = new double[ROWS][2]; // [row][0=R,1=G]
        if (!(sumX > 0.0f)) {
            for (int r = 0; r < ROWS; r++) {
                selectedGain[r][0] = 1.0;
                selectedGain[r][1] = 1.0;
            }
            return new ExposureSet(true, new BufferedImage[0], selectedGain,
                    0, 0, 0, 0, label + ": activation sign is zero");
        }

        float[] baseKernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            baseKernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }

        int maxExposureIndex = 0;
        for (int r = 0; r < ROWS; r++) {
            int tileX = (r % GRID) * TILE;
            int tileY = (r / GRID) * TILE;
            double red = 0.0;
            double green = 0.0;
            for (int i = 0; i < ELEMENTS; i++) {
                int rgb = logical.getRGB(tileX + (i % TILE), tileY + (i / TILE));
                double k = baseKernel[i];
                red += ((rgb >>> 16) & 0xff) / 255.0 * k;
                green += ((rgb >>> 8) & 0xff) / 255.0 * k;
            }
            int ri = exposureIndexFor(red);
            int gi = exposureIndexFor(green);
            selectedGain[r][0] = EXPOSURES[ri];
            selectedGain[r][1] = EXPOSURES[gi];
            maxExposureIndex = Math.max(maxExposureIndex, Math.max(ri, gi));
        }

        BufferedImage[] outputs = new BufferedImage[maxExposureIndex + 1];
        boolean certified = true;
        int gpuStages = 0;
        int readbacks = 0;
        StringBuilder detail = new StringBuilder(label).append(':');

        for (int ei = 0; ei <= maxExposureIndex; ei++) {
            double gain = EXPOSURES[ei];
            float[] kernel = Arrays.copyOf(baseKernel, baseKernel.length);
            for (int i = 0; i < kernel.length; i++) {
                kernel[i] *= (float) gain;
            }
            PhoenixAwtGpuOps.GpuOnlyExecution ex =
                    gpuOps.executeSingleGpuOnly(
                            managedSource,
                            gpuOps.weightedNeighborhood5x5(kernel));
            certified &= ex.certified();
            gpuStages += ex.certified() ? 1 : 0;
            readbacks += ex.readbacks();
            outputs[ei] = ex.output();
            detail.append(" exposure").append(gain).append('x')
                    .append(ex.certified() ? "=GPU" : "=FAIL");
        }

        int fallbacks = 0;
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < 2; c++) {
                int shift = c == 0 ? 16 : 8;
                int ei = indexOfExposure(selectedGain[r][c]);
                while (ei > 0 && outputs[ei] != null
                        && channel(outputs[ei], r, shift) >= SATURATION_BYTE) {
                    ei--;
                    fallbacks++;
                }
                selectedGain[r][c] = EXPOSURES[ei];
            }
        }

        return new ExposureSet(certified, outputs, selectedGain,
                gpuStages, readbacks, maxExposureIndex + 1, fallbacks,
                detail.toString());
    }

    private static double decode(
            ExposureSet set,
            int row,
            int shift,
            float maxWeight,
            float sumX) {
        if (!(maxWeight > 0.0f) || !(sumX > 0.0f) || set.outputs.length == 0) {
            return 0.0;
        }
        int channelIndex = shift == 16 ? 0 : 1;
        double gain = set.selectedGain[row][channelIndex];
        int ei = indexOfExposure(gain);
        BufferedImage output = set.outputs[ei];
        if (output == null) return 0.0;
        return channel(output, row, shift) / 255.0
                * maxWeight * sumX / gain;
    }

    private static int exposureIndexFor(double predictedCenter) {
        if (!(predictedCenter > 0.0)) return EXPOSURES.length - 1;
        double maxSafe = HEADROOM / predictedCenter;
        int best = 0;
        for (int i = 1; i < EXPOSURES.length; i++) {
            if (EXPOSURES[i] <= maxSafe) best = i;
            else break;
        }
        return best;
    }

    private static int indexOfExposure(double gain) {
        for (int i = 0; i < EXPOSURES.length; i++) {
            if (Double.compare(EXPOSURES[i], gain) == 0) return i;
        }
        return 0;
    }

    private void ensureWarm() {
        if (warm) return;
        BufferedImage seed =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL; y++) {
            for (int x = 0; x < PHYSICAL; x++) {
                int r = (x * 13 + y * 5 + 19) & 0xff;
                int g = (x * 7 + y * 11 + 37) & 0xff;
                seed.setRGB(x, y, (r << 16) | (g << 8));
            }
        }
        copyToManaged(seed, managedSource);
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

    private static void copyToManaged(BufferedImage src, BufferedImage dst) {
        Graphics2D g = dst.createGraphics();
        try {
            g.drawImage(src, 0, 0, null);
        } finally {
            g.dispose();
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

    private record ExposureSet(
            boolean certified,
            BufferedImage[] outputs,
            double[][] selectedGain,
            int gpuStages,
            int readbacks,
            int exposuresExecuted,
            int fallbacks,
            String detail) {}

    private record GainStats(double min, double max, double mean) {
        static GainStats of(ExposureSet pos, ExposureSet neg) {
            double min = Double.POSITIVE_INFINITY;
            double max = 0.0;
            double sum = 0.0;
            int count = 0;
            for (ExposureSet set : new ExposureSet[]{pos, neg}) {
                for (int r = 0; r < ROWS; r++) {
                    for (int c = 0; c < 2; c++) {
                        double g = set.selectedGain[r][c];
                        min = Math.min(min, g);
                        max = Math.max(max, g);
                        sum += g;
                        count++;
                    }
                }
            }
            if (!Double.isFinite(min)) min = 0.0;
            return new GainStats(min, max, count == 0 ? 0.0 : sum / count);
        }
    }

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int usefulRows,
            double[] cpuDots,
            double[] quantizedCpuDots,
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
            int positiveExposureCount,
            int negativeExposureCount,
            double selectedGainMin,
            double selectedGainMax,
            double selectedGainMean,
            int saturationFallbacks,
            String detail) {

        public Result {
            cpuDots = Arrays.copyOf(cpuDots, cpuDots.length);
            quantizedCpuDots = Arrays.copyOf(quantizedCpuDots, quantizedCpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
            absErrors = Arrays.copyOf(absErrors, absErrors.length);
            relativeErrors = Arrays.copyOf(relativeErrors, relativeErrors.length);
            scaledErrors = Arrays.copyOf(scaledErrors, scaledErrors.length);
            useful = Arrays.copyOf(useful, useful.length);
        }
    }
}
