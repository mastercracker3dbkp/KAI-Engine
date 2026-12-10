package cl.mc3d.phoenix.gpu.cuda;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

/** V6.32.0 packed block_q6_K serial + warp-per-row correctness/timing gate. */
public final class PhoenixCudaQ6KMatVecProbe {
    private static final int QK_K = 256;
    private static final int BLOCK_BYTES = 210;

    private PhoenixCudaQ6KMatVecProbe() { }

    public static synchronized boolean run() {
        if (Boolean.getBoolean("kai.cuda.matvec.q6k.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q6k.warp.certified")) return true;
        int rows = Integer.getInteger("kai.cuda.q6k.probe.rows", 256);
        int cols = Integer.getInteger("kai.cuda.q6k.probe.cols", 1024);
        int iterations = Integer.getInteger("kai.cuda.q6k.probe.iterations", 20);
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0) {
            System.out.println("[PHOENIX-CUDA-Q6K] RESULT=FAIL reason=invalid-shape");
            return false;
        }

        byte[] packed = packedMatrix(rows, cols);
        float[] vector = vector(cols);
        float[] reference = cpu(packed, vector, rows, cols);
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer weights = cuda.upload(packed);
             PhoenixCudaBuffer input = cuda.upload(vector);
             PhoenixCudaBuffer output = cuda.upload(new float[rows])) {
            cuda.matvecQ6K(weights, rows, cols, input, output);
            float[] serial = cuda.download(output, rows);
            double serialMaxAbs = 0.0;
            double serialMaxRel = 0.0;
            for (int row = 0; row < rows; row++) {
                double abs = Math.abs(serial[row] - reference[row]);
                serialMaxAbs = Math.max(serialMaxAbs, abs);
                serialMaxRel = Math.max(serialMaxRel, abs / Math.max(1.0e-6, Math.abs(reference[row])));
            }
            long serialStarted = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                cuda.matvecQ6K(weights, rows, cols, input, output);
            }
            double serialHotMs = (System.nanoTime() - serialStarted) / 1_000_000.0 / iterations;

            cuda.matvecQ6KWarp(weights, rows, cols, input, output);
            float[] warp = cuda.download(output, rows);
            double warpMaxAbs = 0.0;
            double warpMaxRel = 0.0;
            double serialWarpMaxAbs = 0.0;
            for (int row = 0; row < rows; row++) {
                double abs = Math.abs(warp[row] - reference[row]);
                warpMaxAbs = Math.max(warpMaxAbs, abs);
                warpMaxRel = Math.max(warpMaxRel, abs / Math.max(1.0e-6, Math.abs(reference[row])));
                serialWarpMaxAbs = Math.max(serialWarpMaxAbs, Math.abs(warp[row] - serial[row]));
            }
            long warpStarted = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                cuda.matvecQ6KWarp(weights, rows, cols, input, output);
            }
            double warpHotMs = (System.nanoTime() - warpStarted) / 1_000_000.0 / iterations;
            boolean serialPass = serialMaxAbs <= 5.0e-3 || serialMaxRel <= 2.0e-3;
            boolean warpPass = warpMaxAbs <= 5.0e-3 || warpMaxRel <= 2.0e-3;
            boolean pass = serialPass && warpPass;
            System.setProperty("kai.cuda.matvec.q6k.certified", Boolean.toString(pass));
            System.setProperty("kai.cuda.matvec.q6k.warp.certified", Boolean.toString(warpPass));
            System.out.printf("[PHOENIX-CUDA-Q6K] rows=%d cols=%d packedBytes=%d weightsResident=%s "
                            + "serialHotMs=%.6f warpHotMs=%.6f speedup=%.3fx "
                            + "serialMaxAbs=%.9g serialMaxRel=%.9g warpMaxAbs=%.9g warpMaxRel=%.9g "
                            + "serialWarpMaxAbs=%.9g RESULT=%s%n",
                    rows, cols, packed.length, weights.resident(), serialHotMs, warpHotMs,
                    warpHotMs > 0.0 ? serialHotMs / warpHotMs : 0.0,
                    serialMaxAbs, serialMaxRel, warpMaxAbs, warpMaxRel, serialWarpMaxAbs,
                    pass ? "PASS" : "FAIL");
            return pass;
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.matvec.q6k.certified", "false");
            System.setProperty("kai.cuda.matvec.q6k.warp.certified", "false");
            System.out.println("[PHOENIX-CUDA-Q6K] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }
    }

    public static void main(String[] args) {
        if (!run()) System.exit(2);
    }

    private static byte[] packedMatrix(int rows, int cols) {
        int blocks = Math.multiplyExact(rows, cols / QK_K);
        byte[] data = new byte[Math.multiplyExact(blocks, BLOCK_BYTES)];
        ByteBuffer b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        Random random = new Random(0x62253L);
        for (int block = 0; block < blocks; block++) {
            int off = block * BLOCK_BYTES;
            for (int i = 0; i < 128; i++) b.put(off + i, (byte) random.nextInt(256));
            for (int i = 0; i < 64; i++) b.put(off + 128 + i, (byte) random.nextInt(256));
            for (int i = 0; i < 16; i++) b.put(off + 192 + i, (byte) (random.nextInt(17) - 8));
            b.putShort(off + 208, Float.floatToFloat16(0.03125f));
        }
        return data;
    }

    private static float[] vector(int cols) {
        float[] vector = new float[cols];
        Random random = new Random(0x652253L);
        for (int i = 0; i < cols; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;
        return vector;
    }

    /** Scalar reference in exact logical element order used by the PTX kernel. */
    private static float[] cpu(byte[] packed, float[] vector, int rows, int cols) {
        ByteBuffer b = ByteBuffer.wrap(packed).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[rows];
        int blocksPerRow = cols / QK_K;
        int rowBytes = blocksPerRow * BLOCK_BYTES;
        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            int rowBase = row * rowBytes;
            for (int block = 0; block < blocksPerRow; block++) {
                int off = rowBase + block * BLOCK_BYTES;
                float d = Float.float16ToFloat(b.getShort(off + 208));
                for (int idx = 0; idx < QK_K; idx++) {
                    int g = idx >>> 5;
                    int i = idx & 31;
                    int qlSrc = off + (g >>> 2) * 64 + (g & 1) * 32 + i;
                    int low = ((b.get(qlSrc) & 0xff) >>> (((g >>> 1) & 1) * 4)) & 15;
                    int qhSrc = off + 128 + (g >>> 2) * 32 + i;
                    int high = ((b.get(qhSrc) & 0xff) >>> ((g & 3) * 2)) & 3;
                    int q6 = (low | (high << 4)) - 32;
                    int scale = b.get(off + 192 + (idx >>> 4));
                    float weight = d * scale * q6;
                    sum = Math.fma(weight, vector[block * QK_K + idx], sum);
                }
            }
            out[row] = sum;
        }
        return out;
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
