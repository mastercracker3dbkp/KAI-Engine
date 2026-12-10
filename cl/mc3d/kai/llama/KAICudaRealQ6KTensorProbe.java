package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ6KMatVecProbe;
import java.lang.foreign.MemorySegment;
import java.util.Random;

/** V6.32.0 real GGUF Q6_K warp-per-row gate on FFN-down geometry. */
public final class KAICudaRealQ6KTensorProbe {
    private KAICudaRealQ6KTensorProbe() { }

    public static boolean run(KAILlamaModel model) {
        if ((!Boolean.getBoolean("kai.cuda.matvec.q6k.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified"))
                && !PhoenixCudaQ6KMatVecProbe.run()) {
            System.out.println("[KAI-CUDA-Q6K-REAL] RESULT=SKIP reason=synthetic-q6k-not-certified");
            return false;
        }
        try {
            KAILlamaWeightMatrix matrix = selectMatrix(model);
            int requestedRows = Integer.getInteger("kai.cuda.q6k.realProbe.rows", matrix.rows());
            int rows = Math.min(matrix.rows(), Math.max(1, requestedRows));
            int cols = matrix.cols();
            int iterations = Math.max(1, Integer.getInteger("kai.cuda.q6k.realProbe.iterations", 5));
            float[] vector = new float[cols];
            Random random = new Random(0x622530L);
            for (int i = 0; i < cols; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;

            long cpuStarted = System.nanoTime();
            float[] reference = matrix.q6KCpuReferenceForCudaProbe(vector, rows);
            double cpuMs = (System.nanoTime() - cpuStarted) / 1_000_000.0;
            long rowBytes = Math.multiplyExact((long) cols / 256L, 210L);
            MemorySegment packedRows = matrix.packedSegmentForCuda()
                    .asSlice(0L, Math.multiplyExact((long) rows, rowBytes));

            try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open()) {
                long uploadStarted = System.nanoTime();
                try (PhoenixCudaBuffer weights = cuda.upload(packedRows);
                     PhoenixCudaBuffer input = cuda.upload(vector);
                     PhoenixCudaBuffer output = cuda.upload(new float[rows])) {
                    double uploadMs = (System.nanoTime() - uploadStarted) / 1_000_000.0;
                    cuda.matvecQ6KWarp(weights, rows, cols, input, output);
                    float[] actual = cuda.download(output, rows);
                    double maxAbs = 0.0;
                    double maxRel = 0.0;
                    for (int row = 0; row < rows; row++) {
                        double abs = Math.abs(actual[row] - reference[row]);
                        maxAbs = Math.max(maxAbs, abs);
                        maxRel = Math.max(maxRel, abs / Math.max(1.0e-6, Math.abs(reference[row])));
                    }
                    boolean pass = maxAbs <= 1.0e-2 || maxRel <= 3.0e-3;
                    long hotStarted = System.nanoTime();
                    for (int i = 0; i < iterations; i++) {
                        cuda.matvecQ6KWarp(weights, rows, cols, input, output);
                    }
                    double hotMs = (System.nanoTime() - hotStarted) / 1_000_000.0 / iterations;
                    double referenceRatio = hotMs > 0.0 ? cpuMs / hotMs : 0.0;
                    System.setProperty("kai.cuda.matvec.q6k.realTensor.certified", Boolean.toString(pass));
                    System.setProperty("kai.cuda.matvec.q6k.fullTensor.certified",
                            Boolean.toString(pass && rows == matrix.rows()));
                    System.out.printf("[KAI-CUDA-Q6K-REAL] tensor=%s rows=%d/%d cols=%d packedBytes=%d "
                                    + "weightsResident=%s uploadMs=%.3f cpuReferenceMs=%.3f "
                                    + "gpuWarpHotMs=%.6f iterations=%d cpuReferenceRatio=%.3fx "
                                    + "maxAbs=%.9g maxRel=%.9g RESULT=%s production=false%n",
                            matrix.name(), rows, matrix.rows(), cols, packedRows.byteSize(),
                            weights.resident(), uploadMs, cpuMs, hotMs, iterations, referenceRatio,
                            maxAbs, maxRel, pass ? "PASS" : "FAIL");
                    return pass;
                }
            }
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.matvec.q6k.realTensor.certified", "false");
            System.setProperty("kai.cuda.matvec.q6k.fullTensor.certified", "false");
            System.out.println("[KAI-CUDA-Q6K-REAL] RESULT=UNAVAILABLE production=false reason="
                    + rootMessage(failure));
            return false;
        }
    }

    private static KAILlamaWeightMatrix selectMatrix(KAILlamaModel model) {
        String[] names = { "blk.0.ffn_down.weight", "output.weight",
                "blk.0.attn_output.weight", "blk.0.attn_q.weight" };
        for (String name : names) {
            if (model.tensorStore().contains(name)) {
                KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.fromModel(model, name);
                if (matrix.type() == KAITensorType.Q6_K && (matrix.cols() & 255) == 0) return matrix;
            }
        }
        throw new IllegalStateException("No aligned Q6_K projection found in layer 0/output");
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
