package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 real output.weight Q6_K serial-vs-warp production selector. */
public final class KAICudaQ6KOutputWarpProbe {
    private KAICudaQ6KOutputWarpProbe() { }

    public static boolean run(KAILlamaModel model) {
        System.setProperty("kai.cuda.q6k.outputWarp.selected", "false");
        if (model == null
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified")) {
            System.out.println("[KAI-CUDA-Q6K-OUTPUT] RESULT=SKIP reason=q6-serial-or-warp-not-certified");
            return false;
        }
        if (!model.tensorStore().contains("output.weight")) {
            System.out.println("[KAI-CUDA-Q6K-OUTPUT] RESULT=SKIP reason=output-weight-absent");
            return false;
        }

        try {
            KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.fromModel(model, "output.weight");
            if (matrix.type() != KAITensorType.Q6_K || (matrix.cols() & 255) != 0) {
                System.out.printf("[KAI-CUDA-Q6K-OUTPUT] RESULT=SKIP type=%s rows=%d cols=%d%n",
                        matrix.type(), matrix.rows(), matrix.cols());
                return false;
            }
            int iterations = Math.max(2,
                    Integer.getInteger("kai.cuda.q6k.outputProbe.iterations", 4));
            double minImprovementPct = Math.max(0.0,
                    Double.parseDouble(System.getProperty(
                            "kai.cuda.q6k.outputProbe.minImprovementPct", "3.0")));
            double requiredRatio = 1.0 - minImprovementPct / 100.0;
            float[] vector = new float[matrix.cols()];
            Random random = new Random(0x6A2254L);
            for (int i = 0; i < vector.length; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;

            try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
                 PhoenixCudaBuffer weights = cuda.upload(matrix.packedSegmentForCuda());
                 PhoenixCudaBuffer input = cuda.upload(vector);
                 PhoenixCudaBuffer output = cuda.upload(new float[matrix.rows()])) {
                cuda.matvecQ6K(weights, matrix.rows(), matrix.cols(), input, output);
                float[] serial = cuda.download(output, matrix.rows());
                cuda.matvecQ6KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                float[] warp = cuda.download(output, matrix.rows());
                double maxAbs = 0.0;
                double maxRel = 0.0;
                for (int row = 0; row < matrix.rows(); row++) {
                    double abs = Math.abs(warp[row] - serial[row]);
                    maxAbs = Math.max(maxAbs, abs);
                    maxRel = Math.max(maxRel, abs / Math.max(1.0e-6, Math.abs(serial[row])));
                }
                boolean numerical = maxAbs <= 1.0e-2 || maxRel <= 3.0e-3;

                cuda.matvecQ6K(weights, matrix.rows(), matrix.cols(), input, output);
                cuda.matvecQ6KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                long serialNanos = 0L;
                long warpNanos = 0L;
                for (int i = 0; i < iterations; i++) {
                    if ((i & 1) == 0) {
                        long t = System.nanoTime();
                        cuda.matvecQ6K(weights, matrix.rows(), matrix.cols(), input, output);
                        serialNanos += System.nanoTime() - t;
                        t = System.nanoTime();
                        cuda.matvecQ6KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                        warpNanos += System.nanoTime() - t;
                    } else {
                        long t = System.nanoTime();
                        cuda.matvecQ6KWarp(weights, matrix.rows(), matrix.cols(), input, output);
                        warpNanos += System.nanoTime() - t;
                        t = System.nanoTime();
                        cuda.matvecQ6K(weights, matrix.rows(), matrix.cols(), input, output);
                        serialNanos += System.nanoTime() - t;
                    }
                }
                double serialMs = serialNanos / 1_000_000.0 / iterations;
                double warpMs = warpNanos / 1_000_000.0 / iterations;
                boolean faster = warpMs < serialMs * requiredRatio;
                boolean selected = numerical && faster;
                System.setProperty("kai.cuda.q6k.outputWarp.selected", Boolean.toString(selected));
                System.setProperty("kai.cuda.q6k.outputWarp.numerical", Boolean.toString(numerical));
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-Q6K-OUTPUT] tensor=%s rows=%d cols=%d serialHotMs=%.6f "
                        + "warpHotMs=%.6f speedup=%.3fx maxAbs=%.9g maxRel=%.9g "
                        + "numerical=%s minGainPct=%.2f selected=%s RESULT=READY%n",
                        matrix.name(), matrix.rows(), matrix.cols(), serialMs, warpMs,
                        warpMs > 0.0 ? serialMs / warpMs : 0.0,
                        maxAbs, maxRel, numerical, minImprovementPct,
                        selected ? "WARP" : "SERIAL");
                return selected;
            }
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.q6k.outputWarp.selected", "false");
            System.out.println("[KAI-CUDA-Q6K-OUTPUT] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
