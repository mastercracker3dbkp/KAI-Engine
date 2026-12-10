package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import java.util.Locale;

/**
 * V6.32.0 real-shape certification for resident output logits + GPU greedy
 * argmax. Q6 output numerical authority remains the independent output.weight
 * serial-vs-warp probe; this probe certifies stream ordering, resident output
 * consumption and exact token selection at the model vocabulary size.
 */
public final class KAICudaLogitsGreedyProbe {
    private KAICudaLogitsGreedyProbe() { }

    public static boolean run(KAILlamaModel model) {
        System.setProperty("kai.cuda.logits.greedy.certified", "false");
        System.setProperty("kai.cuda.logits.greedy.vocab", "0");
        System.setProperty("kai.cuda.logits.greedy.argmaxMs", "0");
        if (model == null || !model.tensorStore().contains("output.weight")
                || !Boolean.getBoolean("kai.cuda.q6k.outputWarp.selected")
                || !Boolean.getBoolean("kai.cuda.primitive.argmax.certified")) {
            System.out.println("[KAI-CUDA-LOGITS-PROBE] RESULT=SKIP reason=prerequisite");
            return false;
        }
        try {
            KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.fromModel(model, "output.weight");
            if (matrix.type() != KAITensorType.Q6_K) {
                System.out.println("[KAI-CUDA-LOGITS-PROBE] RESULT=SKIP reason=output-not-q6k");
                return false;
            }
            float[] vector = new float[matrix.cols()];
            for (int i = 0; i < vector.length; i++) {
                vector[i] = (float) (Math.sin(i * 0.017) * 0.35 + Math.cos(i * 0.0031) * 0.12);
            }
            try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
                 PhoenixCudaBuffer weights = cuda.upload(matrix.packedSegmentForCuda());
                 PhoenixCudaBuffer input = cuda.upload(vector);
                 PhoenixCudaBuffer output = cuda.allocateFloats(matrix.rows());
                 PhoenixCudaBuffer index = cuda.allocateFloats(1);
                 Arena host = Arena.ofConfined()) {
                // warm
                cuda.matvecQ6KWarpArgmax(weights, matrix.rows(), matrix.cols(), input, output, index);
                long started = System.nanoTime();
                cuda.matvecQ6KWarpArgmax(weights, matrix.rows(), matrix.cols(), input, output, index);
                double ms = (System.nanoTime() - started) / 1_000_000.0;
                int gpuToken = cuda.downloadInt(index, host.allocate(ValueLayout.JAVA_INT));
                float[] logits = cuda.download(output, matrix.rows());
                int expected = argmax(logits);
                boolean pass = gpuToken == expected;
                System.setProperty("kai.cuda.logits.greedy.certified", Boolean.toString(pass));
                System.setProperty("kai.cuda.logits.greedy.vocab", Integer.toString(matrix.rows()));
                System.setProperty("kai.cuda.logits.greedy.argmaxMs", String.format(Locale.ROOT, "%.9g", ms));
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-LOGITS-PROBE] tensor=%s vocab=%d cols=%d expected=%d gpu=%d pipelineMs=%.6f fullLogitsBytes=%d tokenBytes=4 RESULT=%s authority=PRODUCTION_GATE%n",
                        matrix.name(), matrix.rows(), matrix.cols(), expected, gpuToken, ms,
                        (long) matrix.rows() * Float.BYTES, pass ? "PASS" : "REJECT");
                return pass;
            }
        } catch (Throwable failure) {
            System.out.println("[KAI-CUDA-LOGITS-PROBE] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
        return best;
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
