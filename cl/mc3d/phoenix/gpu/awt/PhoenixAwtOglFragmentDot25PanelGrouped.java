package cl.mc3d.phoenix.gpu.awt;

import java.util.Objects;

/**
 * V6.32.0: precision/performance sweep for dot25 using balanced groups.
 *
 * A dot25 is partitioned into N contiguous balanced groups (N=2..5 in the
 * current certification sweep). Each group is evaluated by the already
 * certified adaptive Q8 panel16 through the stock AWT/Java2D path:
 * managed TYPE_INT_RGB -> OGLBufImgOps/ConvolveOp5x5 -> FBO -> readback.
 * Partial dots are accumulated in double on host.
 *
 * This class does not add any direct OpenGL/JNI/JNA/FFM/JOGL/LWJGL binding.
 */
public final class PhoenixAwtOglFragmentDot25PanelGrouped {

    public static final int ROWS = PhoenixAwtOglFragmentDot25PanelAdaptive.ROWS;
    public static final int ELEMENTS = PhoenixAwtOglFragmentDot25PanelAdaptive.ELEMENTS;

    private final PhoenixAwtOglFragmentDot25PanelAdaptive adaptive;

    PhoenixAwtOglFragmentDot25PanelGrouped(
            PhoenixAwtOglFragmentDot25PanelAdaptive adaptive) {
        this.adaptive = Objects.requireNonNull(adaptive, "adaptive");
    }

    public synchronized Result execute(float[][] weights, float[] vector, int groups) {
        return executeInternal(weights, vector, groups, false, -1);
    }

    /**
     * V6.32.0: same balanced contiguous groups, but the weights outside the
     * active group are masked too. This gives every partial dot its own local
     * positive/negative weight scale instead of letting an inactive outlier
     * weight consume Q8 resolution. GPU stages/readbacks are unchanged.
     */
    public synchronized Result executeLocalWeightScale(
            float[][] weights, float[] vector, int groups) {
        return executeInternal(weights, vector, groups, true, -1);
    }

    /**
     * V6.32.0: local weight scale with only one logical row contributing.
     * Used to determine whether the adaptive gain shared by all 16 rows is
     * the precision limiter. The physical AWT/Java2D path is unchanged.
     */
    public synchronized Result executeLocalWeightScaleIsolatedRow(
            float[][] weights, float[] vector, int groups, int isolatedRow) {
        if (isolatedRow < 0 || isolatedRow >= ROWS) {
            throw new IllegalArgumentException("isolatedRow must be in [0," + (ROWS - 1) + "]");
        }
        return executeInternal(weights, vector, groups, true, isolatedRow);
    }


    /**
     * V6.32.0: CPU-only model of local-weight grouped execution with one
     * isolated logical row. It mirrors executeLocalWeightScaleIsolatedRow()
     * but never issues a GPU operation. Used by the signed residual selector
     * to decide which chunks deserve physical refinement.
     */
    public synchronized CpuEstimate estimateLocalWeightScaleIsolatedRowCpu(
            float[][] weights, float[] vector, int groups, int isolatedRow) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (groups < 2 || groups > ELEMENTS) {
            throw new IllegalArgumentException("groups must be in [2," + ELEMENTS + "]");
        }
        if (isolatedRow < 0 || isolatedRow >= ROWS) {
            throw new IllegalArgumentException("isolatedRow must be in [0," + (ROWS - 1) + "]");
        }
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("grouped panel requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("grouped panel requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "grouped panel row " + r + " must contain 25 weights");
            }
        }

        double[] q8Cpu = new double[ROWS];
        double[] fboQ8Cpu = new double[ROWS];
        int activeGroups = 0;

        for (int group = 0; group < groups; group++) {
            int from = (group * ELEMENTS) / groups;
            int to = ((group + 1) * ELEMENTS) / groups;
            float[] masked = new float[ELEMENTS];
            boolean active = false;
            for (int i = from; i < to; i++) {
                masked[i] = vector[i];
                active |= vector[i] != 0.0f;
            }
            if (!active) continue;

            float[][] groupedWeights = new float[ROWS][ELEMENTS];
            System.arraycopy(weights[isolatedRow], from,
                    groupedWeights[isolatedRow], from, to - from);

            PhoenixAwtOglFragmentDot25PanelAdaptive.CpuEstimate part =
                    adaptive.estimateCpuOnly(groupedWeights, masked);
            activeGroups++;
            for (int r = 0; r < ROWS; r++) {
                q8Cpu[r] += part.quantizedCpuDots()[r];
                fboQ8Cpu[r] += part.outputQuantizedCpuDots()[r];
            }
        }

        return new CpuEstimate(groups, activeGroups, q8Cpu, fboQ8Cpu);
    }

    private Result executeInternal(
            float[][] weights, float[] vector, int groups,
            boolean localWeightScale, int isolatedRow) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(vector, "vector");
        if (groups < 2 || groups > ELEMENTS) {
            throw new IllegalArgumentException("groups must be in [2," + ELEMENTS + "]");
        }
        if (weights.length != ROWS) {
            throw new IllegalArgumentException("grouped panel requires exactly 16 rows");
        }
        if (vector.length != ELEMENTS) {
            throw new IllegalArgumentException("grouped panel requires exactly 25 activations");
        }
        for (int r = 0; r < ROWS; r++) {
            if (weights[r] == null || weights[r].length != ELEMENTS) {
                throw new IllegalArgumentException(
                        "grouped panel row " + r + " must contain 25 weights");
            }
        }

        double[] exactCpu = new double[ROWS];
        for (int r = 0; r < ROWS; r++) {
            if (isolatedRow >= 0 && r != isolatedRow) {
                continue;
            }
            for (int i = 0; i < ELEMENTS; i++) {
                exactCpu[r] += (double) weights[r][i] * vector[i];
            }
        }

        double[] q8Cpu = new double[ROWS];
        double[] fboQ8Cpu = new double[ROWS];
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

        for (int group = 0; group < groups; group++) {
            int from = (group * ELEMENTS) / groups;
            int to = ((group + 1) * ELEMENTS) / groups;
            float[] masked = new float[ELEMENTS];
            boolean active = false;
            for (int i = from; i < to; i++) {
                masked[i] = vector[i];
                active |= vector[i] != 0.0f;
            }
            if (!active) {
                continue;
            }

            float[][] groupedWeights = weights;
            if (localWeightScale) {
                groupedWeights = new float[ROWS][ELEMENTS];
                for (int r = 0; r < ROWS; r++) {
                    if (isolatedRow < 0 || r == isolatedRow) {
                        System.arraycopy(weights[r], from, groupedWeights[r], from, to - from);
                    }
                }
            }

            PhoenixAwtOglFragmentDot25PanelAdaptive.Result part =
                    adaptive.execute(groupedWeights, masked);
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
                fboQ8Cpu[r] += part.outputQuantizedCpuDots()[r];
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
                groups, activeGroups, usefulRows,
                exactCpu, q8Cpu, fboQ8Cpu, gpu,
                maxAbs, maxRel, maxScaled, sumScaled / ROWS, worstRow,
                gpuStages, readbacks,
                posGainMin, posGainMax, posMean,
                negGainMin, negGainMax, negMean,
                "balanced groups=" + groups + "; active=" + activeGroups
                + "; localWeightScale=" + localWeightScale
                + "; isolatedRow=" + isolatedRow
                + "; adaptive-Q8 per group; double host accumulation; "
                + "AWT/Java2D OGLBufImgOps ConvolveOp5x5 only");
    }


    public record CpuEstimate(
            int groups,
            int activeGroups,
            double[] quantizedCpuDots,
            double[] outputQuantizedCpuDots) {
        public CpuEstimate {
            quantizedCpuDots = java.util.Arrays.copyOf(
                    quantizedCpuDots, quantizedCpuDots.length);
            outputQuantizedCpuDots = java.util.Arrays.copyOf(
                    outputQuantizedCpuDots, outputQuantizedCpuDots.length);
        }
    }

    public record Result(
            boolean certifiedPhysicalGpuPath,
            int groups,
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
            double positiveGainMin,
            double positiveGainMax,
            double positiveGainMean,
            double negativeGainMin,
            double negativeGainMax,
            double negativeGainMean,
            String detail) {}
}
