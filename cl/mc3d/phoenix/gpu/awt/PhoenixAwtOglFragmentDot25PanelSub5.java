package cl.mc3d.phoenix.gpu.awt;

import java.util.Objects;

/**
 * V6.32.0: descompone cada dot25 en cinco sub-dots de cinco taps.
 *
 * Cada sub-dot usa el panel16 adaptive Q8 ya certificado físicamente por
 * AWT/Java2D -> OGLBufImgOps -> ConvolveOp 5x5 -> FBO -> readback. Al reducir
 * el rango de cada suma parcial, cada pass puede usar una ganancia adaptativa
 * mayor y el pixel de 8 bits representa una contribución mucho más pequeña.
 * Las cinco parciales se acumulan en double en host.
 *
 * No usa binding OpenGL directo, SSBO ni compute shader.
 */
public final class PhoenixAwtOglFragmentDot25PanelSub5 {

    public static final int ROWS = PhoenixAwtOglFragmentDot25PanelAdaptive.ROWS;
    public static final int ELEMENTS = PhoenixAwtOglFragmentDot25PanelAdaptive.ELEMENTS;
    public static final int GROUPS = 5;
    private static final int TAPS_PER_GROUP = 5;

    private final PhoenixAwtOglFragmentDot25PanelAdaptive adaptive;

    PhoenixAwtOglFragmentDot25PanelSub5(
            PhoenixAwtOglFragmentDot25PanelAdaptive adaptive) {
        this.adaptive = Objects.requireNonNull(adaptive, "adaptive");
    }

    public synchronized Result execute(float[][] weights, float[] vector) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("sub5 panel requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("sub5 panel requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "sub5 panel row " + r + " must contain 25 weights");
            }
        }

        double[] exactCpu = new double[ROWS];
        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < ELEMENTS; i++) {
                exactCpu[r] += (double) weights[r][i] * vector[i];
            }
        }

        double[] q8Cpu = new double[ROWS];
        double[] gpu = new double[ROWS];
        int gpuStages = 0;
        int readbacks = 0;
        int activeGroups = 0;
        boolean physical = true;

        double posGainMin = Double.POSITIVE_INFINITY;
        double posGainMax = 0.0;
        double posGainSum = 0.0;
        double negGainMin = Double.POSITIVE_INFINITY;
        double negGainMax = 0.0;
        double negGainSum = 0.0;
        int gainSamples = 0;

        for (int group = 0; group < GROUPS; group++) {
            float[] masked = new float[ELEMENTS];
            int from = group * TAPS_PER_GROUP;
            int to = from + TAPS_PER_GROUP;
            boolean active = false;
            for (int i = from; i < to; i++) {
                masked[i] = vector[i];
                active |= vector[i] != 0.0f;
            }
            if (!active) {
                continue;
            }

            PhoenixAwtOglFragmentDot25PanelAdaptive.Result part =
                    adaptive.execute(weights, masked);
            activeGroups++;
            physical &= part.certifiedPhysicalGpuPath();
            gpuStages += part.gpuStages();
            readbacks += part.readbacks();
            posGainMin = Math.min(posGainMin, part.positiveGain());
            posGainMax = Math.max(posGainMax, part.positiveGain());
            posGainSum += part.positiveGain();
            negGainMin = Math.min(negGainMin, part.negativeGain());
            negGainMax = Math.max(negGainMax, part.negativeGain());
            negGainSum += part.negativeGain();
            gainSamples++;

            for (int r = 0; r < ROWS; r++) {
                q8Cpu[r] += part.quantizedCpuDots()[r];
                gpu[r] += part.fragmentGpuDots()[r];
            }
        }

        if (activeGroups == 0) {
            physical = true;
            posGainMin = negGainMin = 1.0;
        } else {
            if (!Double.isFinite(posGainMin)) posGainMin = 0.0;
            if (!Double.isFinite(negGainMin)) negGainMin = 0.0;
        }

        double[] abs = new double[ROWS];
        double[] rel = new double[ROWS];
        double[] scaled = new double[ROWS];
        boolean[] useful = new boolean[ROWS];
        int usefulRows = 0;
        double maxAbs = 0.0;
        double maxRel = 0.0;
        double maxScaled = 0.0;
        double sumScaled = 0.0;
        int worstRow = -1;

        for (int r = 0; r < ROWS; r++) {
            abs[r] = Math.abs(gpu[r] - exactCpu[r]);
            rel[r] = abs[r] / Math.max(1.0e-9, Math.abs(exactCpu[r]));
            scaled[r] = abs[r] / Math.max(1.0e-2, Math.abs(exactCpu[r]));
            useful[r] = Double.isFinite(scaled[r])
                    && (abs[r] <= 1.0e-3 || scaled[r] <= 0.10);
            if (useful[r]) usefulRows++;
            maxAbs = Math.max(maxAbs, abs[r]);
            maxRel = Math.max(maxRel, rel[r]);
            if (scaled[r] > maxScaled) {
                maxScaled = scaled[r];
                worstRow = r;
            }
            sumScaled += scaled[r];
        }

        double posMean = gainSamples == 0 ? 0.0 : posGainSum / gainSamples;
        double negMean = gainSamples == 0 ? 0.0 : negGainSum / gainSamples;

        return new Result(
                physical && (activeGroups == 0 || gpuStages > 0),
                activeGroups, usefulRows,
                exactCpu, q8Cpu, gpu, abs, rel, scaled, useful,
                maxAbs, maxRel, maxScaled, sumScaled / ROWS, worstRow,
                gpuStages, readbacks,
                posGainMin, posGainMax, posMean,
                negGainMin, negGainMax, negMean,
                "sub5 groups=" + activeGroups + "/5; each group=5 taps; "
                + "adaptive-Q8 per group; double host accumulation; "
                + "AWT/Java2D OGLBufImgOps ConvolveOp5x5 only");
    }

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int activeGroups,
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
            double meanScaledError,
            int worstRow,
            int gpuStages,
            int readbacks,
            double positiveGainMin,
            double positiveGainMax,
            double positiveGainMean,
            double negativeGainMin,
            double negativeGainMax,
            double negativeGainMean,
            String detail) {}
}
