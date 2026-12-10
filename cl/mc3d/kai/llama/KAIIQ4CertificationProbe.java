package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaAllQ;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;

/**
 * IQ4 numerical certification against the production CPU codec and the actual
 * CUDA PTX kernels. CUDA is opt-in. A synthetic fixture is NOT a real GGUF
 * inference certificate. Optionally pass --nl=<binary> and --xs=<binary> to
 * test actual raw GGUF tensor payloads (row-major, no GGUF metadata).
 */
public final class KAIIQ4CertificationProbe {
    private KAIIQ4CertificationProbe() {}
    private static final int ROWS = 9;
    private static final float ABS_TOL = 0.002f;
    private static final float REL_TOL = 0.003f;
    private static int passes;

    private static void require(boolean ok, String msg) {
        if (!ok) throw new AssertionError(msg);
        passes++;
    }

    private static byte[] fixture(KAITensorType type, int rows, int cols, long seed) {
        int block = type.blockSize(), bytes = type.blockBytes();
        byte[] out = new byte[Math.multiplyExact(rows, Math.toIntExact(type.byteSize(cols)))];
        Random rnd = new Random(seed);
        rnd.nextBytes(out);
        ByteBuffer view = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
        for (int off = 0; off < out.length; off += bytes) {
            // Positive, negative, zero, small and large scales exercise FP16.
            float d = switch ((off / bytes) % 6) {
                case 0 -> 0f; case 1 -> 0.001f; case 2 -> -0.125f;
                case 3 -> 0.25f; case 4 -> 1f; default -> -2f;
            };
            view.putShort(off, Float.floatToFloat16(d));
        }
        return out;
    }

    private static void runOne(KAITensorType type, byte[] packed, int rows, int cols, boolean gpu) {
        int colsBlock = type.blockSize();
        require(cols > 0 && cols % colsBlock == 0, type + " columns alignment");
        require(packed.length == (long)rows * type.byteSize(cols), type + " packed byte count");
        MemorySegment src = MemorySegment.ofArray(packed);
        for (int repeat = 0; repeat < 4; repeat++) {
            float[] input = new float[cols], reference = new float[rows], cpu = new float[rows];
            for (int c = 0; c < cols; c++) input[c] = (float)(0.4 * Math.sin(c * 0.013 + repeat) - 0.15 * Math.cos(c * 0.027 - repeat));
            for (int r = 0; r < rows; r++) {
                float[] decompressed = new float[cols];
                KAIAllQCodec.dequantizeRow(type, src, r, cols, decompressed, 0);
                float sum = 0;
                for (int c = 0; c < cols; c++) sum += decompressed[c] * input[c];
                reference[r] = sum;
            }
            KAIAllQCodec.dotRows(type, src, 0, rows, cols, input, cpu);
            compare(type, "CPU", cpu, reference);
            if (gpu) {
                float[] fromGpu = new float[rows];
                String key = type == KAITensorType.IQ4_NL ? "iq4_nl" : "iq4_xs";
                try (PhoenixCudaAllQ cuda = PhoenixCudaAllQ.open(); Arena arena = Arena.ofConfined()) {
                    require(cuda.supports(key), "Missing kernel " + key);
                    long w = 0, x = 0, y = 0;
                    try {
                        w = cuda.upload(src);
                        x = cuda.allocFloats(cols);
                        y = cuda.allocFloats(rows);
                        MemorySegment hostX = arena.allocate((long)cols*4L, 4);
                        MemorySegment hostY = arena.allocate((long)rows*4L, 4);
                        cuda.copyFrom(input, x, hostX);
                        cuda.matvec(key, w, rows, cols, x, y);
                        cuda.copyTo(y, fromGpu, hostY);
                    } finally {
                        if (y != 0) cuda.free(y);
                        if (x != 0) cuda.free(x);
                        if (w != 0) cuda.free(w);
                    }
                }
                compare(type, "CUDA", fromGpu, reference);
            }
        }
        System.out.printf(Locale.ROOT, "[KAI-IQ4-CERT] type=%s geometry=%dx%d cuda=%s RESULT=PASS%n", type, rows, cols, gpu);
    }

    private static void compare(KAITensorType type, String backend, float[] got, float[] expected) {
        require(got.length == expected.length, "matrix rows");
        float maxAbs = 0f, maxRel = 0f;
        for (int i = 0; i < got.length; i++) {
            require(Float.isFinite(got[i]) && Float.isFinite(expected[i]), backend + " nonfinite row " + i);
            float a = Math.abs(got[i] - expected[i]);
            float rel = a / Math.max(1e-5f, Math.abs(expected[i]));
            maxAbs = Math.max(maxAbs, a); maxRel = Math.max(maxRel, rel);
            require(a <= ABS_TOL || rel <= REL_TOL,
                type + " " + backend + " mismatch row " + i + " got=" + got[i] + " expected=" + expected[i]);
        }
        System.out.printf(Locale.ROOT,"[KAI-IQ4-CERT] type=%s backend=%s maxAbs=%.9g maxRel=%.9g%n",type,backend,maxAbs,maxRel);
    }

    public static void main(String[] args) throws Exception {
        boolean cuda = false;
        Path nl = null, xs = null;
        for (String arg : args) {
            if ("--cuda".equals(arg)) cuda=true;
            else if (arg.startsWith("--nl=")) nl=Path.of(arg.substring(5));
            else if (arg.startsWith("--xs=")) xs=Path.of(arg.substring(5));
            else throw new IllegalArgumentException("Unsupported argument " + arg);
        }
        KAIIQ4SelfTest.main(new String[0]);
        for (KAITensorType t : new KAITensorType[]{KAITensorType.IQ4_NL, KAITensorType.IQ4_XS}) {
            for (int cols : new int[]{t.blockSize(), 2*t.blockSize(), 8*t.blockSize()})
                runOne(t, fixture(t, ROWS, cols, 15046 + cols), ROWS, cols, cuda);
        }
        if (nl != null) runRaw(KAITensorType.IQ4_NL, nl, cuda);
        if (xs != null) runRaw(KAITensorType.IQ4_XS, xs, cuda);
        System.out.println("[KAI-IQ4-CERT] tests=" + passes + " cuda=" + cuda +
            " realWeights=" + (nl != null || xs != null) + " RESULT=PASS");
    }

    private static void runRaw(KAITensorType type, Path path, boolean cuda) throws Exception {
        byte[] bytes = Files.readAllBytes(path);
        // This is a raw one-row tensor payload, or multiple packed rows with
        // -- choose a single row by default to avoid guessing tensor metadata.
        int blockBytes = type.blockBytes();
        require(bytes.length >= blockBytes && bytes.length % blockBytes == 0, "raw block alignment");
        int cols = Math.multiplyExact(bytes.length / blockBytes, type.blockSize());
        runOne(type, bytes, 1, cols, cuda);
    }
}
