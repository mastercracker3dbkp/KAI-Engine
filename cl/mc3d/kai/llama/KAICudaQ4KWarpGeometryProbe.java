package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * V6.32.0 real-model Q4_K serial-vs-warp selector.
 *
 * Production decisions are keyed by exact matrix geometry. The already-certified
 * serial CUDA result is the numerical control. Warp is selected only when the
 * full real tensor remains within tolerance and beats serial by the configured
 * minimum margin.
 */
public final class KAICudaQ4KWarpGeometryProbe {
    private KAICudaQ4KWarpGeometryProbe() { }

    public static boolean run(KAILlamaModel model) {
        if (model == null
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.warp.certified")) {
            System.setProperty("kai.cuda.q4k.warp.geometry.count", "0");
            System.setProperty("kai.cuda.q4k.warp.geometry.selected", "0");
            System.out.println("[KAI-CUDA-Q4K-GEOMETRY] RESULT=SKIP reason=q4-serial-or-warp-not-certified");
            return false;
        }

        int iterations = Math.max(2,
                Integer.getInteger("kai.cuda.q4k.geometryProbe.iterations", 4));
        double minImprovementPct = Math.max(0.0,
                Double.parseDouble(System.getProperty(
                        "kai.cuda.q4k.geometryProbe.minImprovementPct", "3.0")));
        double requiredRatio = 1.0 - minImprovementPct / 100.0;

        try {
            Map<String, KAILlamaWeightMatrix> byGeometry = collectRepresentativeGeometries(model);
            if (byGeometry.isEmpty()) {
                System.setProperty("kai.cuda.q4k.warp.geometry.count", "0");
                System.setProperty("kai.cuda.q4k.warp.geometry.selected", "0");
                System.out.println("[KAI-CUDA-Q4K-GEOMETRY] RESULT=SKIP reason=no-q4-projection-geometry");
                return false;
            }

            int selected = 0;
            boolean allNumerical = true;
            try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open()) {
                int ordinal = 0;
                for (Map.Entry<String, KAILlamaWeightMatrix> entry : byGeometry.entrySet()) {
                    KAILlamaWeightMatrix matrix = entry.getValue();
                    String geometry = entry.getKey();
                    float[] vector = randomVector(matrix.cols(), 0x622540L + ordinal++);
                    float[] zero = new float[matrix.rows()];
                    try (PhoenixCudaBuffer weights = cuda.upload(matrix.packedSegmentForCuda());
                         PhoenixCudaBuffer input = cuda.upload(vector);
                         PhoenixCudaBuffer output = cuda.upload(zero)) {

                        cuda.matvecQ4K(weights, matrix.rows(), matrix.cols(), input, output);
                        float[] serial = cuda.download(output, matrix.rows());
                        cuda.matvecQ4KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                        float[] warp = cuda.download(output, matrix.rows());

                        double maxAbs = 0.0;
                        double maxRel = 0.0;
                        for (int row = 0; row < matrix.rows(); row++) {
                            double abs = Math.abs(warp[row] - serial[row]);
                            maxAbs = Math.max(maxAbs, abs);
                            maxRel = Math.max(maxRel,
                                    abs / Math.max(1.0e-6, Math.abs(serial[row])));
                        }
                        boolean numerical = maxAbs <= 1.0e-2 || maxRel <= 3.0e-3;
                        allNumerical &= numerical;

                        // One warm launch of each variant before paired timing.
                        cuda.matvecQ4K(weights, matrix.rows(), matrix.cols(), input, output);
                        cuda.matvecQ4KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                        long serialNanos = 0L;
                        long warpNanos = 0L;
                        for (int i = 0; i < iterations; i++) {
                            if ((i & 1) == 0) {
                                long t = System.nanoTime();
                                cuda.matvecQ4K(weights, matrix.rows(), matrix.cols(), input, output);
                                serialNanos += System.nanoTime() - t;
                                t = System.nanoTime();
                                cuda.matvecQ4KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                                warpNanos += System.nanoTime() - t;
                            } else {
                                long t = System.nanoTime();
                                cuda.matvecQ4KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                                warpNanos += System.nanoTime() - t;
                                t = System.nanoTime();
                                cuda.matvecQ4K(weights, matrix.rows(), matrix.cols(), input, output);
                                serialNanos += System.nanoTime() - t;
                            }
                        }
                        double serialMs = serialNanos / 1_000_000.0 / iterations;
                        double warpMs = warpNanos / 1_000_000.0 / iterations;
                        boolean faster = warpMs < serialMs * requiredRatio;
                        boolean chooseWarp = numerical && faster;
                        if (chooseWarp) selected++;
                        System.setProperty(geometryProperty(matrix.rows(), matrix.cols()),
                                Boolean.toString(chooseWarp));
                        System.out.printf(Locale.ROOT,
                                "[KAI-CUDA-Q4K-GEOMETRY] tensor=%s geometry=%s rows=%d cols=%d "
                                + "serialHotMs=%.6f warpHotMs=%.6f speedup=%.3fx "
                                + "maxAbs=%.9g maxRel=%.9g numerical=%s minGainPct=%.2f selected=%s%n",
                                matrix.name(), geometry, matrix.rows(), matrix.cols(), serialMs, warpMs,
                                warpMs > 0.0 ? serialMs / warpMs : 0.0,
                                maxAbs, maxRel, numerical, minImprovementPct,
                                chooseWarp ? "WARP" : "SERIAL");
                    }
                }
            }
            System.setProperty("kai.cuda.q4k.warp.geometry.count",
                    Integer.toString(byGeometry.size()));
            System.setProperty("kai.cuda.q4k.warp.geometry.selected", Integer.toString(selected));
            System.setProperty("kai.cuda.q4k.warp.realGeometry.certified",
                    Boolean.toString(allNumerical));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-Q4K-GEOMETRY] RESULT=READY geometries=%d selectedWarp=%d selectedSerial=%d allNumerical=%s%n",
                    byGeometry.size(), selected, byGeometry.size() - selected, allNumerical);
            return allNumerical;
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.q4k.warp.realGeometry.certified", "false");
            System.out.println("[KAI-CUDA-Q4K-GEOMETRY] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }
    }

    static String geometryProperty(int rows, int cols) {
        return "kai.cuda.q4k.warp.geometry." + rows + "x" + cols;
    }

    private static Map<String, KAILlamaWeightMatrix> collectRepresentativeGeometries(KAILlamaModel model) {
        List<String> names = new ArrayList<>(model.tensorStore().names());
        names.sort(Comparator.naturalOrder());
        LinkedHashMap<String, KAILlamaWeightMatrix> result = new LinkedHashMap<>();
        for (String name : names) {
            if (!isProjection(name)) continue;
            KAILlamaWeightMatrix matrix;
            try {
                matrix = KAILlamaWeightMatrix.fromModel(model, name);
            } catch (RuntimeException ignored) {
                continue;
            }
            if (matrix.type() != KAITensorType.Q4_K || (matrix.cols() & 255) != 0) continue;
            String key = matrix.rows() + "x" + matrix.cols();
            result.putIfAbsent(key, matrix);
        }
        return result;
    }

    private static boolean isProjection(String name) {
        if (name == null) return false;
        return name.equals("output.weight")
                || name.endsWith(".attn_q.weight")
                || name.endsWith(".attn_k.weight")
                || name.endsWith(".attn_v.weight")
                || name.endsWith(".attn_output.weight")
                || name.endsWith(".ffn_gate.weight")
                || name.endsWith(".ffn_up.weight")
                || name.endsWith(".ffn_down.weight");
    }

    private static float[] randomVector(int cols, long seed) {
        float[] vector = new float[cols];
        Random random = new Random(seed ^ cols);
        for (int i = 0; i < cols; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;
        return vector;
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
