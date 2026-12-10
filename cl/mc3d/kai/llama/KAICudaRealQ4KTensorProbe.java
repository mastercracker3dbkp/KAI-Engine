package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ4KMatVecProbe;
import java.lang.foreign.MemorySegment;
import java.util.Random;

/** Bounded correctness gate against the first real GGUF Q4_K projection. */
public final class KAICudaRealQ4KTensorProbe {
    private KAICudaRealQ4KTensorProbe() { }

    public static boolean run(KAILlamaModel model) {
        if ((!Boolean.getBoolean("kai.cuda.matvec.q4k.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.warp.certified"))
                && !PhoenixCudaQ4KMatVecProbe.run()) {
            System.out.println("[KAI-CUDA-Q4K-REAL] RESULT=SKIP reason=synthetic-q4k-not-certified");
            return false;
        }
        try {
            KAILlamaWeightMatrix matrix = selectMatrix(model);
            int requestedRows = Integer.getInteger(
                    "kai.cuda.q4k.realProbe.rows", matrix.rows());
            int rows = Math.min(matrix.rows(), Math.max(1, requestedRows));
            int cols = matrix.cols();
            int iterations = Math.max(1,
                    Integer.getInteger("kai.cuda.q4k.realProbe.iterations", 10));
            float[] vector = new float[cols];
            Random random = new Random(0x622480L);
            for (int i = 0; i < cols; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;
            long cpuStarted = System.nanoTime();
            float[] reference = matrix.q4KCpuReferenceForCudaProbe(vector, rows);
            double cpuMs = (System.nanoTime() - cpuStarted) / 1_000_000.0;
            long rowBytes = Math.multiplyExact((long) cols / 256L, 144L);
            MemorySegment packedRows = matrix.packedSegmentForCudaProbe()
                    .asSlice(0L, Math.multiplyExact((long) rows, rowBytes));

            try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open()) {
                long uploadStarted = System.nanoTime();
                try (PhoenixCudaBuffer weights = cuda.upload(packedRows);
                 PhoenixCudaBuffer input = cuda.upload(vector);
                 PhoenixCudaBuffer output = cuda.upload(new float[rows])) {
                double uploadMs = (System.nanoTime() - uploadStarted) / 1_000_000.0;
                cuda.matvecQ4K(weights, rows, cols, input, output);
                float[] actual = cuda.download(output, rows);
                double maxAbs = 0.0;
                double maxRel = 0.0;
                for (int row = 0; row < rows; row++) {
                    double abs = Math.abs(actual[row] - reference[row]);
                    maxAbs = Math.max(maxAbs, abs);
                    maxRel = Math.max(maxRel,
                            abs / Math.max(1.0e-6, Math.abs(reference[row])));
                }
                boolean pass = maxAbs <= 5.0e-3 || maxRel <= 2.0e-3;
                long hotStarted = System.nanoTime();
                for (int i = 0; i < iterations; i++) {
                    cuda.matvecQ4K(weights, rows, cols, input, output);
                }
                double hotMs = (System.nanoTime() - hotStarted) / 1_000_000.0 / iterations;
                double referenceRatio = hotMs > 0.0 ? cpuMs / hotMs : 0.0;
                System.setProperty("kai.cuda.matvec.q4k.realTensor.certified", Boolean.toString(pass));
                System.setProperty("kai.cuda.matvec.q4k.fullTensor.certified",
                        Boolean.toString(pass && rows == matrix.rows()));
                System.out.printf("[KAI-CUDA-Q4K-REAL] tensor=%s rows=%d/%d cols=%d packedBytes=%d "
                                + "weightsResident=%s uploadMs=%.3f cpuReferenceMs=%.3f "
                                + "gpuHotMs=%.6f iterations=%d cpuReferenceRatio=%.3fx "
                                + "maxAbs=%.9g maxRel=%.9g RESULT=%s production=false%n",
                        matrix.name(), rows, matrix.rows(), cols, packedRows.byteSize(),
                        weights.resident(), uploadMs, cpuMs, hotMs, iterations, referenceRatio,
                        maxAbs, maxRel, pass ? "PASS" : "FAIL");
                return pass;
                }
            }
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.matvec.q4k.realTensor.certified", "false");
            System.setProperty("kai.cuda.matvec.q4k.fullTensor.certified", "false");
            System.out.println("[KAI-CUDA-Q4K-REAL] RESULT=UNAVAILABLE production=false reason="
                    + rootMessage(failure));
            return false;
        }
    }

    private static KAILlamaWeightMatrix selectMatrix(KAILlamaModel model) {
        String[] names = { "blk.0.attn_q.weight", "blk.0.ffn_gate.weight",
                "blk.0.attn_output.weight", "blk.0.ffn_down.weight" };
        for (String name : names) {
            if (model.tensorStore().contains(name)) {
                KAILlamaWeightMatrix matrix = KAILlamaWeightMatrix.fromModel(model, name);
                if (matrix.type() == KAITensorType.Q4_K && (matrix.cols() & 255) == 0) return matrix;
            }
        }
        throw new IllegalStateException("No aligned Q4_K projection found in layer 0");
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
