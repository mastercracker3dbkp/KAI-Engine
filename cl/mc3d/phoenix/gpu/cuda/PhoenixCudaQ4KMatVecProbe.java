package cl.mc3d.phoenix.gpu.cuda;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

/** V6.32.0 packed block_q4_K serial + warp-per-row correctness/timing gate. */
public final class PhoenixCudaQ4KMatVecProbe {
    private static final int QK_K = 256;
    private static final int BLOCK_BYTES = 144;

    private PhoenixCudaQ4KMatVecProbe() { }

    public static synchronized boolean run() {
        if (Boolean.getBoolean("kai.cuda.matvec.q4k.certified")
                && Boolean.getBoolean("kai.cuda.matvec.q4k.warp.certified")) return true;
        int rows = Integer.getInteger("kai.cuda.q4k.probe.rows", 256);
        int cols = Integer.getInteger("kai.cuda.q4k.probe.cols", 1024);
        int iterations = Integer.getInteger("kai.cuda.q4k.probe.iterations", 20);
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0) {
            System.out.println("[PHOENIX-CUDA-Q4K] RESULT=FAIL reason=invalid-shape");
            return false;
        }

        byte[] packed = packedMatrix(rows, cols);
        float[] vector = vector(cols);
        float[] reference = cpu(packed, vector, rows, cols);
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer weights = cuda.upload(packed);
             PhoenixCudaBuffer input = cuda.upload(vector);
             PhoenixCudaBuffer output = cuda.upload(new float[rows])) {
            cuda.matvecQ4K(weights, rows, cols, input, output);
            float[] serial = cuda.download(output, rows);
            cuda.matvecQ4KWarp(weights, rows, cols, input, output);
            float[] warp = cuda.download(output, rows);

            double serialMaxAbs = 0.0;
            double serialMaxRel = 0.0;
            double warpMaxAbs = 0.0;
            double warpMaxRel = 0.0;
            double serialWarpMaxAbs = 0.0;
            for (int row = 0; row < rows; row++) {
                double serialAbs = Math.abs(serial[row] - reference[row]);
                serialMaxAbs = Math.max(serialMaxAbs, serialAbs);
                serialMaxRel = Math.max(serialMaxRel,
                        serialAbs / Math.max(1.0e-6, Math.abs(reference[row])));
                double warpAbs = Math.abs(warp[row] - reference[row]);
                warpMaxAbs = Math.max(warpMaxAbs, warpAbs);
                warpMaxRel = Math.max(warpMaxRel,
                        warpAbs / Math.max(1.0e-6, Math.abs(reference[row])));
                serialWarpMaxAbs = Math.max(serialWarpMaxAbs, Math.abs(serial[row] - warp[row]));
            }

            long serialStarted = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                cuda.matvecQ4K(weights, rows, cols, input, output);
            }
            double serialHotMs = (System.nanoTime() - serialStarted) / 1_000_000.0 / iterations;
            long warpStarted = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                cuda.matvecQ4KWarp(weights, rows, cols, input, output);
            }
            double warpHotMs = (System.nanoTime() - warpStarted) / 1_000_000.0 / iterations;

            boolean serialPass = serialMaxAbs <= 2.0e-3 || serialMaxRel <= 2.0e-3;
            // Warp reduction changes F32 accumulation order, so use the same real-tensor
            // tolerance family later used by the per-geometry production selector.
            boolean warpPass = warpMaxAbs <= 1.0e-2 || warpMaxRel <= 3.0e-3;
            boolean pass = serialPass;
            System.setProperty("kai.cuda.matvec.q4k.certified", Boolean.toString(serialPass));
            System.setProperty("kai.cuda.matvec.q4k.warp.certified", Boolean.toString(warpPass));
            System.out.printf("[PHOENIX-CUDA-Q4K] rows=%d cols=%d packedBytes=%d weightsResident=%s "
                            + "serialHotMs=%.6f warpHotMs=%.6f speedup=%.3fx "
                            + "serialMaxAbs=%.9g serialMaxRel=%.9g warpMaxAbs=%.9g warpMaxRel=%.9g "
                            + "serialWarpMaxAbs=%.9g RESULT=%s%n",
                    rows, cols, packed.length, weights.resident(), serialHotMs, warpHotMs,
                    warpHotMs > 0.0 ? serialHotMs / warpHotMs : 0.0,
                    serialMaxAbs, serialMaxRel, warpMaxAbs, warpMaxRel, serialWarpMaxAbs,
                    pass ? (warpPass ? "PASS" : "PASS_SERIAL_WARP_REJECTED") : "FAIL");
            return pass;
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.matvec.q4k.certified", "false");
            System.setProperty("kai.cuda.matvec.q4k.warp.certified", "false");
            System.out.println("[PHOENIX-CUDA-Q4K] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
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
        Random random = new Random(0x62254L);
        for (int block = 0; block < blocks; block++) {
            int off = block * BLOCK_BYTES;
            b.putShort(off, Float.floatToFloat16(0.03125f));
            b.putShort(off + 2, Float.floatToFloat16(0.015625f));
            for (int sub = 0; sub < 4; sub++) {
                b.put(off + 4 + sub, (byte) (2 + sub));
                b.put(off + 8 + sub, (byte) (1 + sub));
                b.put(off + 12 + sub, (byte) (((1 + sub) << 4) | (2 + sub)));
            }
            for (int i = 0; i < 128; i++) b.put(off + 16 + i, (byte) random.nextInt(256));
        }
        return data;
    }

    private static float[] vector(int cols) {
        float[] vector = new float[cols];
        Random random = new Random(0x514b54L);
        for (int i = 0; i < cols; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;
        return vector;
    }

    private static float[] cpu(byte[] packed, float[] vector, int rows, int cols) {
        ByteBuffer b = ByteBuffer.wrap(packed).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[rows];
        int blocksPerRow = cols / QK_K;
        for (int row = 0; row < rows; row++) {
            float sum = 0.0f;
            for (int block = 0; block < blocksPerRow; block++) {
                int off = (row * blocksPerRow + block) * BLOCK_BYTES;
                float d = Float.float16ToFloat(b.getShort(off));
                float dmin = Float.float16ToFloat(b.getShort(off + 2));
                for (int sub = 0; sub < 8; sub++) {
                    int scale = scale(b, off + 4, sub);
                    int min = min(b, off + 4, sub);
                    int qbase = off + 16 + (sub >>> 1) * 32;
                    int xbase = block * QK_K + sub * 32;
                    int shift = (sub & 1) * 4;
                    for (int i = 0; i < 32; i++) {
                        int q = ((b.get(qbase + i) & 0xff) >>> shift) & 15;
                        sum = Math.fma(d * scale * q - dmin * min, vector[xbase + i], sum);
                    }
                }
            }
            out[row] = sum;
        }
        return out;
    }

    private static int scale(ByteBuffer b, int s, int sub) {
        if (sub < 4) return (b.get(s + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = b.get(s + 8 + j) & 0xff;
        return (md & 15) | (((b.get(s + j) & 0xff) >>> 2) & 48);
    }

    private static int min(ByteBuffer b, int s, int sub) {
        if (sub < 4) return (b.get(s + 4 + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = b.get(s + 8 + j) & 0xff;
        return ((md >>> 4) & 15) | (((b.get(s + 4 + j) & 0xff) >>> 2) & 48);
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
