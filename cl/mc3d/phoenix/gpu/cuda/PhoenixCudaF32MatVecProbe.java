package cl.mc3d.phoenix.gpu.cuda;

import java.util.Random;

/** Executable V6.32.0 correctness and hot-resident timing gate. */
public final class PhoenixCudaF32MatVecProbe {
    private PhoenixCudaF32MatVecProbe() { }

    public static boolean run() {
        final int rows = Integer.getInteger("kai.cuda.probe.rows", 256);
        final int cols = Integer.getInteger("kai.cuda.probe.cols", 1024);
        final int iterations = Integer.getInteger("kai.cuda.probe.iterations", 20);
        float[] matrix = new float[rows * cols];
        float[] vector = new float[cols];
        Random random = new Random(0x62240L);
        for (int i = 0; i < matrix.length; i++) matrix[i] = (random.nextFloat() - 0.5f) * 0.125f;
        for (int i = 0; i < vector.length; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;

        float[] reference = cpu(matrix, vector, rows, cols);
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer weights = cuda.upload(matrix);
             PhoenixCudaBuffer input = cuda.upload(vector);
             PhoenixCudaBuffer output = cuda.upload(new float[rows])) {
            cuda.matvec(weights, rows, cols, input, output);
            float[] actual = cuda.download(output, rows);
            double maxAbs = 0.0;
            double maxRel = 0.0;
            for (int i = 0; i < rows; i++) {
                double abs = Math.abs(actual[i] - reference[i]);
                maxAbs = Math.max(maxAbs, abs);
                maxRel = Math.max(maxRel, abs / Math.max(1.0e-6, Math.abs(reference[i])));
            }
            long started = System.nanoTime();
            for (int i = 0; i < iterations; i++) cuda.matvec(weights, rows, cols, input, output);
            long elapsed = System.nanoTime() - started;
            double hotMs = elapsed / 1_000_000.0 / iterations;
            boolean pass = maxAbs <= 2.0e-4 || maxRel <= 2.0e-4;
            if (pass) {
                /*
                 * V6.32.0 authority hand-off.  A physically certified CUDA
                 * driver makes the legacy AWT texture MATVEC ineligible for
                 * routers created after this gate. Unsupported quant types
                 * remain behind their independent numerical gates; they must
                 * never be interpreted as F32 merely because CUDA exists.
                 */
                System.setProperty("kai.cuda.driver.certified", "true");
                System.setProperty("kai.cuda.matvec.f32.certified", "true");
                System.setProperty("kai.gpu.awt.matvec.enabled", "false");
                System.setProperty("kai.gpu.awt.matvec.q4k", "false");
                System.setProperty("kai.gpu.awt.matvec.q6k", "false");
                System.setProperty("kai.gpu.fragment.runtime.enabled", "false");
                System.setProperty("kai.gpu.fragment.shadow.maxOps", "0");
                System.setProperty("kai.gpu.fragment.attn0.qkvo", "false");
                System.setProperty("kai.gpu.fragment.ffn0.gud", "false");
                System.setProperty("kai.gpu.fragment.multilayer8.enabled", "false");
                System.setProperty("kai.gpu.fragment.candidate.enabled", "false");
            }
            System.out.printf("[PHOENIX-CUDA-FFM] device=%s driver=%d rows=%d cols=%d "
                            + "weightsResident=%s hotMs=%.6f maxAbs=%.9g maxRel=%.9g RESULT=%s%n",
                    cuda.deviceName(), cuda.driverVersion(), rows, cols,
                    weights.resident(), hotMs, maxAbs, maxRel, pass ? "PASS" : "FAIL");
            if (pass) {
                System.out.println("[PHOENIX-CUDA-FFM] authority=CUDA_DRIVER "
                        + "awtMatVec=DISABLED cpuPolicy=UNSUPPORTED_OR_FAILURE_ONLY "
                        + "f32=CERTIFIED q4k=PENDING q6k=PENDING");
            }
            return pass;
        } catch (Throwable unavailable) {
            System.out.println("[PHOENIX-CUDA-FFM] RESULT=UNAVAILABLE fallback=CPU reason="
                    + rootMessage(unavailable));
            return false;
        }
    }

    public static void main(String[] args) {
        if (!run()) System.exit(2);
    }

    private static float[] cpu(float[] matrix, float[] vector, int rows, int cols) {
        float[] result = new float[rows];
        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            int base = row * cols;
            for (int col = 0; col < cols; col++) sum = Math.fma(matrix[base + col], vector[col], sum);
            result[row] = sum;
        }
        return result;
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        String message = root.getMessage();
        return root.getClass().getSimpleName() + (message == null ? "" : ": " + message);
    }
}
