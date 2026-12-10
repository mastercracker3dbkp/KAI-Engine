package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0: panel16 de precision ampliada para diagnosticar y reducir la
 * cuantizacion de pesos del transporte fragment-GPU stock Java2D.
 *
 * Cada magnitud de peso se cuantiza a 16 bits y se separa en dos texturas
 * persistentes TYPE_INT_RGB:
 *   HIGH: R=positive high byte, G=negative high byte
 *   LOW : R=positive low  byte, G=negative low  byte
 *
 * Para cada signo de activacion se ejecutan ambos planos con ganancia
 * adaptativa de salida. Son hasta cuatro fragment passes por microtile.
 * La reconstruccion suma high+low respetando exactamente q16/65535.
 *
 * La ruta fisica sigue siendo exclusivamente:
 * AWT/Java2D -> OGLBufImgOps ConvolveOp 5x5 -> FBO -> readback.
 */
public final class PhoenixAwtOglFragmentDot25PanelHiLo16 {

    public static final int ROWS = 16;
    public static final int ELEMENTS = 25;
    private static final int GRID = 4;
    private static final int TILE = 5;
    private static final int PHYSICAL = 32;
    private static final double HEADROOM = 0.92;
    private static final double MAX_GAIN = 32.0;
    private static final double U16 = 65535.0;

    private final PhoenixAwtGpuOps gpuOps;
    private final BufferedImage managedHigh =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private final BufferedImage managedLow =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private boolean highWarm;
    private boolean lowWarm;
    private String highWarmDetail = "not warmed";
    private String lowWarmDetail = "not warmed";

    PhoenixAwtOglFragmentDot25PanelHiLo16(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("hi/lo panel16 requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("hi/lo panel16 requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "hi/lo panel16 row " + r + " must contain 25 weights");
            }
        }

        ensureWarm(managedHigh, true);
        ensureWarm(managedLow, false);

        float[] maxPosW = new float[ROWS];
        float[] maxNegW = new float[ROWS];
        double[] cpu = new double[ROWS];
        double[] quantizedCpu = new double[ROWS];

        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                float x = vector[i];
                cpu[r] += (double) w * x;
                if (w > 0.0f) maxPosW[r] = Math.max(maxPosW[r], w);
                if (w < 0.0f) maxNegW[r] = Math.max(maxNegW[r], -w);
            }
        }

        BufferedImage logicalHigh =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        BufferedImage logicalLow =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);

        for (int r = 0; r < ROWS; r++) {
            int tileX = (r % GRID) * TILE;
            int tileY = (r / GRID) * TILE;
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                int qp = maxPosW[r] > 0.0f && w > 0.0f
                        ? clampU16(Math.round(65535.0f * w / maxPosW[r])) : 0;
                int qn = maxNegW[r] > 0.0f && w < 0.0f
                        ? clampU16(Math.round(65535.0f * (-w) / maxNegW[r])) : 0;

                int hiP = (qp >>> 8) & 0xff;
                int loP = qp & 0xff;
                int hiN = (qn >>> 8) & 0xff;
                int loN = qn & 0xff;

                logicalHigh.setRGB(tileX + (i % TILE), tileY + (i / TILE),
                        (hiP << 16) | (hiN << 8));
                logicalLow.setRGB(tileX + (i % TILE), tileY + (i / TILE),
                        (loP << 16) | (loN << 8));

                double qw;
                if (w > 0.0f && maxPosW[r] > 0.0f) {
                    qw = maxPosW[r] * qp / U16;
                } else if (w < 0.0f && maxNegW[r] > 0.0f) {
                    qw = -maxNegW[r] * qn / U16;
                } else {
                    qw = 0.0;
                }
                quantizedCpu[r] += qw * vector[i];
            }
        }

        copyToManaged(logicalHigh, managedHigh);
        copyToManaged(logicalLow, managedLow);

        float sumPosX = 0.0f;
        float sumNegX = 0.0f;
        for (float x : vector) {
            if (x > 0.0f) sumPosX += x;
            else if (x < 0.0f) sumNegX += -x;
        }

        PassResult posHigh = executeActivationPass(
                logicalHigh, managedHigh, vector, true, sumPosX, "posHigh");
        PassResult posLow = executeActivationPass(
                logicalLow, managedLow, vector, true, sumPosX, "posLow");
        PassResult negHigh = executeActivationPass(
                logicalHigh, managedHigh, vector, false, sumNegX, "negHigh");
        PassResult negLow = executeActivationPass(
                logicalLow, managedLow, vector, false, sumNegX, "negLow");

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
            double pp = decodePlane(posHigh, r, 16, maxPosW[r], sumPosX, 256.0)
                    + decodePlane(posLow, r, 16, maxPosW[r], sumPosX, 1.0);
            double np = decodePlane(posHigh, r, 8, maxNegW[r], sumPosX, 256.0)
                    + decodePlane(posLow, r, 8, maxNegW[r], sumPosX, 1.0);
            double pn = decodePlane(negHigh, r, 16, maxPosW[r], sumNegX, 256.0)
                    + decodePlane(negLow, r, 16, maxPosW[r], sumNegX, 1.0);
            double nn = decodePlane(negHigh, r, 8, maxNegW[r], sumNegX, 256.0)
                    + decodePlane(negLow, r, 8, maxNegW[r], sumNegX, 1.0);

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

        int gpuStages = posHigh.gpuStages + posLow.gpuStages
                + negHigh.gpuStages + negLow.gpuStages;
        int readbacks = posHigh.readbacks + posLow.readbacks
                + negHigh.readbacks + negLow.readbacks;
        boolean physical = gpuStages > 0
                && posHigh.certified && posLow.certified
                && negHigh.certified && negLow.certified;

        return new Result(
                physical, usefulRows, cpu, quantizedCpu, gpu,
                abs, rel, scaled, useful,
                maxAbs, maxRel, maxScaled,
                sumAbs / ROWS, sumRel / ROWS, sumScaled / ROWS,
                gpuStages, readbacks,
                posHigh.gain, posLow.gain, negHigh.gain, negLow.gain,
                "q16HiLoPanel16 rows=16 elements=25; two persistent TYPE_INT_RGB planes; "
                + "HIGH:R=+hi,G=-hi LOW:R=+lo,G=-lo; adaptive output gain; "
                + "posHigh=" + posHigh.detail + "; posLow=" + posLow.detail
                + "; negHigh=" + negHigh.detail + "; negLow=" + negLow.detail
                + "; highWarm=" + highWarmDetail + "; lowWarm=" + lowWarmDetail);
    }

    private static double decodePlane(
            PassResult pass,
            int row,
            int shift,
            float maxWeight,
            float sumX,
            double radixFactor) {
        if (pass.output == null || !(maxWeight > 0.0f) || !(sumX > 0.0f)) {
            return 0.0;
        }
        double outputNorm = channel(pass.output, row, shift) / 255.0;
        return outputNorm / pass.gain
                * maxWeight * sumX
                * (255.0 * radixFactor / U16);
    }

    private PassResult executeActivationPass(
            BufferedImage logical,
            BufferedImage managed,
            float[] vector,
            boolean positive,
            float sumX,
            String label) {

        if (!(sumX > 0.0f)) {
            return new PassResult(true, null, 0, 0,
                    1.0, 0.0, label + ": activation sign is zero");
        }

        float[] baseKernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            baseKernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }

        double predictedMaxCenter = 0.0;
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
                gpuOps.executeSingleGpuOnly(managed, gpuOps.weightedNeighborhood5x5(kernel));

        return new PassResult(
                ex.certified(), ex.output(), ex.certified() ? 1 : 0,
                ex.readbacks(), gain, predictedMaxCenter,
                label + ": " + ex.detail());
    }

    private void ensureWarm(BufferedImage managed, boolean high) {
        if (high ? highWarm : lowWarm) return;
        BufferedImage seed =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL; y++) {
            for (int x = 0; x < PHYSICAL; x++) {
                int r = (x * 13 + y * 5 + (high ? 17 : 47)) & 0xff;
                int gg = (x * 7 + y * 11 + (high ? 31 : 71)) & 0xff;
                seed.setRGB(x, y, (r << 16) | (gg << 8));
            }
        }
        copyToManaged(seed, managed);
        float[] gaussian = {
                1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6,
                4,16,24,16,4, 1,4,6,4,1
        };
        for (int i = 0; i < gaussian.length; i++) gaussian[i] /= 256.0f;
        PhoenixAwtGpuOp op = gpuOps.weightedNeighborhood5x5(gaussian);
        for (int attempt = 1; attempt <= 4; attempt++) {
            PhoenixAwtGpuOps.GpuOnlyExecution ex = gpuOps.executeSingleGpuOnly(managed, op);
            String detail = "attempt=" + attempt + "; " + ex.detail();
            if (high) highWarmDetail = detail; else lowWarmDetail = detail;
            if (ex.certified()) {
                if (high) highWarm = true; else lowWarm = true;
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

    private static int clampU16(int v) {
        return Math.max(0, Math.min(65535, v));
    }

    private record PassResult(
            boolean certified,
            BufferedImage output,
            int gpuStages,
            int readbacks,
            double gain,
            double predictedMaxCenter,
            String detail) {}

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
            double positiveHighGain,
            double positiveLowGain,
            double negativeHighGain,
            double negativeLowGain,
            String detail) {}
}
