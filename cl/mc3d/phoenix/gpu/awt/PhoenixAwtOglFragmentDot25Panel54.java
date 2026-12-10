package cl.mc3d.phoenix.gpu.awt;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Objects;

/**
 * V6.32.0: panel Q4_K 54x25 sobre el fragment shader stock de Java2D.
 *
 * La textura 32x32 contiene 6x6 tiles de 5x5 = 36 tiles. Cada tile aporta
 * tres canales RGB independientes, por lo que existen 108 "channel slots".
 * Se conservan DOS slots por fila (magnitud de peso positiva/negativa), la
 * misma codificacion 8-bit ya certificada por panel16:
 *
 *   108 slots / 2 = 54 filas simultaneas.
 *
 * Se requieren como maximo dos ConvolveOp 5x5, uno por signo de activacion.
 * La salida se reconstruye como:
 *   dot = PP + NN - PN - NP.
 *
 * No es general compute/SSBO: sigue siendo
 * TEXTURE -> OGLBufImgOps -> fragment shader -> FBO por la puerta AWT/Java2D.
 */
public final class PhoenixAwtOglFragmentDot25Panel54 {

    public static final int ROWS = 54;
    public static final int ELEMENTS = 25;
    private static final int GRID = 6;
    private static final int TILE = 5;
    private static final int CHANNELS = 3;
    private static final int PHYSICAL = 32;

    private final PhoenixAwtGpuOps gpuOps;
    private final BufferedImage managedSource =
            new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
    private boolean warm;
    private String warmDetail = "not warmed";

    PhoenixAwtOglFragmentDot25Panel54(PhoenixAwtGpuOps gpuOps) {
        this.gpuOps = Objects.requireNonNull(gpuOps, "gpuOps");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("panel54 requires exactly 54 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("panel54 requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException("panel54 row " + r + " must contain 25 weights");
            }
        }

        ensureWarm();

        float[] maxPosW = new float[ROWS];
        float[] maxNegW = new float[ROWS];
        double[] cpu = new double[ROWS];

        BufferedImage logical =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);

        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                float x = vector[i];
                cpu[r] += (double) w * x;
                if (w > 0.0f) maxPosW[r] = Math.max(maxPosW[r], w);
                if (w < 0.0f) maxNegW[r] = Math.max(maxNegW[r], -w);
            }

            int posSlot = r * 2;
            int negSlot = posSlot + 1;
            for (int i = 0; i < ELEMENTS; i++) {
                float w = weights[r][i];
                int qp = maxPosW[r] > 0.0f && w > 0.0f
                        ? clampByte(Math.round(255.0f * w / maxPosW[r])) : 0;
                int qn = maxNegW[r] > 0.0f && w < 0.0f
                        ? clampByte(Math.round(255.0f * (-w) / maxNegW[r])) : 0;
                setSlotChannel(logical, posSlot, i, qp);
                setSlotChannel(logical, negSlot, i, qn);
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

        PassResult pos = executeActivationPass(vector, true, sumPosX);
        PassResult neg = executeActivationPass(vector, false, sumNegX);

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
            int posSlot = r * 2;
            int negSlot = posSlot + 1;

            double pp = pos.output == null ? 0.0
                    : slotChannel(pos.output, posSlot) / 255.0 * maxPosW[r] * sumPosX;
            double np = pos.output == null ? 0.0
                    : slotChannel(pos.output, negSlot) / 255.0 * maxNegW[r] * sumPosX;
            double pn = neg.output == null ? 0.0
                    : slotChannel(neg.output, posSlot) / 255.0 * maxPosW[r] * sumNegX;
            double nn = neg.output == null ? 0.0
                    : slotChannel(neg.output, negSlot) / 255.0 * maxNegW[r] * sumNegX;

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

        return new Result(
                physical,
                usefulRows,
                cpu,
                gpu,
                abs,
                rel,
                scaled,
                useful,
                maxAbs,
                maxRel,
                maxScaled,
                sumAbs / ROWS,
                sumRel / ROWS,
                sumScaled / ROWS,
                gpuStages,
                readbacks,
                "panel54 rows=54 elements=25 physical=32x32 TYPE_INT_RGB; "
                + "6x6 tiles x RGB =108 slots; 2 slots/row positive+negative; "
                + "activation sign split 2-pass; persistentManagedTexture=true; "
                + "warmDetail=" + warmDetail
                + "; pos=" + pos.detail + "; neg=" + neg.detail);
    }

    private PassResult executeActivationPass(float[] vector, boolean positive, float sumX) {
        if (!(sumX > 0.0f)) {
            return new PassResult(true, null, 0, 0, "activation sign is zero");
        }
        float[] kernel = new float[ELEMENTS];
        for (int i = 0; i < ELEMENTS; i++) {
            float x = vector[i];
            boolean selected = positive ? x > 0.0f : x < 0.0f;
            kernel[i] = selected ? Math.abs(x) / sumX : 0.0f;
        }
        PhoenixAwtGpuOps.GpuOnlyExecution ex =
                gpuOps.executeSingleGpuOnly(
                        managedSource,
                        gpuOps.weightedNeighborhood5x5(kernel));
        return new PassResult(
                ex.certified(),
                ex.output(),
                ex.certified() ? 1 : 0,
                ex.readbacks(),
                ex.detail());
    }

    private void ensureWarm() {
        if (warm) return;
        BufferedImage seed =
                new BufferedImage(PHYSICAL, PHYSICAL, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < PHYSICAL; y++) {
            for (int x = 0; x < PHYSICAL; x++) {
                int r = (x * 13 + y * 5 + 17) & 0xff;
                int gg = (x * 7 + y * 11 + 31) & 0xff;
                int b = (x * 3 + y * 17 + 47) & 0xff;
                seed.setRGB(x, y, (r << 16) | (gg << 8) | b);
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

    private static int clampByte(int v) {
        return Math.max(0, Math.min(255, v));
    }

    private record PassResult(
            boolean certified,
            BufferedImage output,
            int gpuStages,
            int readbacks,
            String detail) {}

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int usefulRows,
            double[] cpuDots,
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
            String detail) {

        public Result {
            cpuDots = Arrays.copyOf(cpuDots, cpuDots.length);
            fragmentGpuDots = Arrays.copyOf(fragmentGpuDots, fragmentGpuDots.length);
            absErrors = Arrays.copyOf(absErrors, absErrors.length);
            relativeErrors = Arrays.copyOf(relativeErrors, relativeErrors.length);
            scaledErrors = Arrays.copyOf(scaledErrors, scaledErrors.length);
            useful = Arrays.copyOf(useful, useful.length);
        }
    }
}
