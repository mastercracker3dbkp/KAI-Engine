package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * KAI tensor execution router.
 *
 * <p>Inference authority is now explicit:</p>
 * <ul>
 *   <li>CUDA is executed by the dedicated KAICuda* runtimes before this router.</li>
 *   <li>This router is the deterministic CPU fallback for operations that did
 *       not execute through a certified CUDA path.</li>
 * </ul>
 *
 * <p>No AWT, Java2D, OpenGL, fragment-shader or Phoenix graphics-compute path
 * is reachable from this class.</p>
 */
public final class KAITensorExecutionRouter {

    private static final int Q8_0_BLOCK_ELEMENTS = 32;
    private static final int Q8_0_BLOCK_BYTES = 34;

    /**
     * Kept only for source compatibility with existing probes whose constructor
     * already receives PhoenixGpuCompute. The object is never used for
     * inference in this router.
     */
    public KAITensorExecutionRouter(PhoenixGpuCompute ignoredCompute) {
        Objects.requireNonNull(ignoredCompute, "compute");
    }

    private static Decision cpu(String detail) {
        return new Decision(KAITensorExecutionMode.CPU_FALLBACK, false, true, detail);
    }

    public Decision decideF32VectorAdd(int elements) {
        if (elements <= 0) throw new IllegalArgumentException("elements must be > 0");
        return cpu("KAI CPU fallback; CUDA primitives are selected before the tensor router");
    }

    public ExecutionResult executeF32VectorAdd(float[] a, float[] b) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        if (a.length == 0) throw new IllegalArgumentException("input tensors must not be empty");
        if (a.length != b.length) throw new IllegalArgumentException("input tensor lengths differ");
        Decision d = decideF32VectorAdd(a.length);
        long start = System.nanoTime();
        float[] out = new float[a.length];
        for (int i = 0; i < a.length; i++) out[i] = a[i] + b[i];
        return new ExecutionResult(d, KAITensorType.F32, a.length,
                Math.multiplyExact((long) a.length, Float.BYTES), out,
                System.nanoTime() - start);
    }

    public Decision decideF32MatVec(int rows, int cols) {
        if (rows <= 0 || cols <= 0) throw new IllegalArgumentException("rows and cols must be > 0");
        return cpu("KAI CPU F32 MATVEC fallback; certified CUDA paths execute before the router");
    }

    public MatVecExecutionResult executeF32MatVec(float[] matrix, int rows, int cols, float[] vector) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(vector, "vector");
        if (rows <= 0 || cols <= 0) throw new IllegalArgumentException("rows and cols must be > 0");
        int expected = Math.multiplyExact(rows, cols);
        if (matrix.length != expected) throw new IllegalArgumentException("matrix length does not match rows*cols");
        if (vector.length != cols) throw new IllegalArgumentException("vector length does not match cols");
        Decision d = decideF32MatVec(rows, cols);
        long start = System.nanoTime();
        float[] out = new float[rows];
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int r = from; r < to; r++) {
                int base = r * cols;
                float sum = 0f;
                for (int c = 0; c < cols; c++) sum += matrix[base + c] * vector[c];
                out[r] = sum;
            }
        });
        return new MatVecExecutionResult(d, KAITensorType.F32, rows, cols,
                Math.multiplyExact((long) matrix.length, Float.BYTES),
                Math.multiplyExact((long) vector.length, Float.BYTES),
                Math.multiplyExact((long) out.length, Float.BYTES), out,
                System.nanoTime() - start);
    }

    public Decision decideQ4_0MatVec(int rows, int cols) {
        if (rows <= 0 || cols <= 0 || cols % KAIQ4_0Codec.BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q4_0 MATVEC requires rows>0 and cols aligned to 32");
        return cpu("KAI CPU Q4_0 fallback");
    }

    public QuantizedMatVecExecutionResult executeQ4_0MatVec(byte[] matrixQ4_0, int rows, int cols, float[] vector) {
        Objects.requireNonNull(matrixQ4_0, "matrixQ4_0");
        Objects.requireNonNull(vector, "vector");
        long expected = KAIQ4_0Codec.matrixBytes(rows, cols);
        if (matrixQ4_0.length != expected) throw new IllegalArgumentException("Q4_0 matrix bytes do not match shape");
        if (vector.length != cols) throw new IllegalArgumentException("vector length does not match cols");
        Decision d = decideQ4_0MatVec(rows, cols);
        long start = System.nanoTime();
        float[] out = executeCpuQ4_0MatVec(matrixQ4_0, rows, cols, vector);
        return quantResult(d, KAITensorType.Q4_0, rows, cols, matrixQ4_0.length, vector.length, out, start);
    }

    private static float[] executeCpuQ4_0MatVec(byte[] matrix, int rows, int cols, float[] vector) {
        int blocks = cols / KAIQ4_0Codec.BLOCK_ELEMENTS;
        int rowBytes = Math.toIntExact(KAIQ4_0Codec.rowBytes(cols));
        float[] out = new float[rows];
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int row = from; row < to; row++) {
                int rowOffset = row * rowBytes;
                float sum = 0f;
                for (int block = 0; block < blocks; block++) {
                    sum += KAIQ4_0Codec.dotBlock(matrix,
                            rowOffset + block * KAIQ4_0Codec.BLOCK_BYTES,
                            vector, block * KAIQ4_0Codec.BLOCK_ELEMENTS);
                }
                out[row] = sum;
            }
        });
        return out;
    }

    public Decision decideQ4KMatVec(int rows, int cols) {
        return decideQ4KMatVec(rows, cols, null);
    }

    public Decision decideQ4KMatVec(int rows, int cols, String tensorName) {
        if (rows <= 0 || cols <= 0 || cols % KAIQ4_KCodec.BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q4_K MATVEC shape is not block aligned");
        return cpu("KAI CPU Q4_K fallback; certified KAICudaQ4KRuntime executes before router");
    }

    public Decision decideQ6KMatVec(int rows, int cols) {
        return decideQ6KMatVec(rows, cols, null);
    }

    public Decision decideQ6KMatVec(int rows, int cols, String tensorName) {
        if (rows <= 0 || cols <= 0 || cols % KAIQ6_KCodec.BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q6_K MATVEC shape is not block aligned");
        return cpu("KAI CPU Q6_K fallback; certified KAICudaQ4KRuntime executes before router");
    }

    public QuantizedMatVecExecutionResult executeQ4KMatVec(ByteBuffer packed, int rows, int cols, float[] vector) {
        return executeQ4KMatVec("kai.q4k.cpu", packed, rows, cols, vector);
    }

    public QuantizedMatVecExecutionResult executeQ4KMatVec(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector) {
        Objects.requireNonNull(packed, "packed");
        Objects.requireNonNull(vector, "vector");
        long expected = Math.multiplyExact((long) rows, KAIQ4_KCodec.rowBytes(cols));
        if (packed.remaining() != expected || vector.length != cols)
            throw new IllegalArgumentException("Q4_K MATVEC storage/shape mismatch");
        Decision d = decideQ4KMatVec(rows, cols, tensorName);
        long start = System.nanoTime();
        float[] out = executeCpuQ4KMatVec(packed, rows, cols, vector);
        return quantResult(d, KAITensorType.Q4_K, rows, cols, expected, vector.length, out, start);
    }

    public QuantizedMatVecExecutionResult executeQ6KMatVec(ByteBuffer packed, int rows, int cols, float[] vector) {
        return executeQ6KMatVec("kai.q6k.cpu", packed, rows, cols, vector);
    }

    public QuantizedMatVecExecutionResult executeQ6KMatVec(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector) {
        Objects.requireNonNull(packed, "packed");
        Objects.requireNonNull(vector, "vector");
        long expected = Math.multiplyExact((long) rows, KAIQ6_KCodec.rowBytes(cols));
        if (packed.remaining() != expected || vector.length != cols)
            throw new IllegalArgumentException("Q6_K MATVEC storage/shape mismatch");
        Decision d = decideQ6KMatVec(rows, cols, tensorName);
        long start = System.nanoTime();
        float[] out = executeCpuQ6KMatVec(packed, rows, cols, vector);
        return quantResult(d, KAITensorType.Q6_K, rows, cols, expected, vector.length, out, start);
    }

    private static QuantizedMatVecExecutionResult quantResult(Decision d, KAITensorType type,
            int rows, int cols, long matrixBytes, int vectorElements, float[] out, long start) {
        return new QuantizedMatVecExecutionResult(d, type, rows, cols, matrixBytes,
                Math.multiplyExact((long) vectorElements, Float.BYTES),
                Math.multiplyExact((long) out.length, Float.BYTES), true, out,
                System.nanoTime() - start);
    }

    private static float[] executeCpuQ4KMatVec(ByteBuffer packed, int rows, int cols, float[] vector) {
        float[] out = new float[rows];
        ByteBuffer view = packed.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int r = from; r < to; r++) out[r] = KAIQ4_KCodec.dotRow(view, r, cols, vector);
        });
        return out;
    }

    private static float[] executeCpuQ6KMatVec(ByteBuffer packed, int rows, int cols, float[] vector) {
        float[] out = new float[rows];
        ByteBuffer view = packed.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int r = from; r < to; r++) out[r] = KAIQ6_KCodec.dotRow(view, r, cols, vector);
        });
        return out;
    }

    /** AWT batching was removed. CUDA Batch-N is handled by KAICuda* before this fallback. */
    public boolean executeQ4KMatVecBatchInto(String tensorName, ByteBuffer packed, int rows, int cols,
            float[][] vectors, float[][] outputs) { return false; }

    /** AWT batching was removed. CUDA Batch-N is handled by KAICuda* before this fallback. */
    public boolean executeQ6KMatVecBatchInto(String tensorName, ByteBuffer packed, int rows, int cols,
            float[][] vectors, float[][] outputs) { return false; }

    /** Legacy fragment-shadow hook retained as a zero-cost source-compatible no-op. */
    void maybeExecuteQ4KFragmentShadow(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector) { }
    void maybeExecuteQ4KFragmentShadow(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector, float[] cpuOutput) { }
    void maybeExecuteQ6KFragmentShadow(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector) { }
    void maybeExecuteQ6KFragmentShadow(String tensorName, ByteBuffer packed, int rows, int cols, float[] vector, float[] cpuOutput) { }

    public Decision decideQ8_0MatVec(int rows, int cols) {
        if (rows <= 0 || cols <= 0 || cols % Q8_0_BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q8_0 MATVEC requires rows>0 and cols aligned to 32");
        return cpu("KAI CPU Q8_0 fallback");
    }

    public QuantizedMatVecExecutionResult executeQ8_0MatVec(byte[] matrixQ8_0, int rows, int cols, float[] vector) {
        Objects.requireNonNull(matrixQ8_0, "matrixQ8_0");
        Objects.requireNonNull(vector, "vector");
        long expected = q8_0MatrixBytes(rows, cols);
        if (matrixQ8_0.length != expected) throw new IllegalArgumentException("Q8_0 matrix bytes do not match shape");
        if (vector.length != cols) throw new IllegalArgumentException("vector length does not match cols");
        Decision d = decideQ8_0MatVec(rows, cols);
        long start = System.nanoTime();
        float[] out = executeCpuQ8_0MatVec(matrixQ8_0, rows, cols, vector);
        return quantResult(d, KAITensorType.Q8_0, rows, cols, matrixQ8_0.length, vector.length, out, start);
    }

    private static float[] executeCpuQ8_0MatVec(byte[] matrix, int rows, int cols, float[] vector) {
        int blocks = cols / Q8_0_BLOCK_ELEMENTS;
        int rowBytes = Math.toIntExact(q8_0RowBytes(cols));
        float[] out = new float[rows];
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int row = from; row < to; row++) {
                int rowOffset = row * rowBytes;
                float sum = 0f;
                for (int block = 0; block < blocks; block++)
                    sum += q8_0DotBlock(matrix, rowOffset + block * Q8_0_BLOCK_BYTES,
                            vector, block * Q8_0_BLOCK_ELEMENTS);
                out[row] = sum;
            }
        });
        return out;
    }

    public Decision decideQ4_0Q8_0MatVec(int rows, int cols) {
        if (rows <= 0 || cols <= 0 || cols % KAIQ4_0Codec.BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q4_0 x Q8_0 MATVEC requires rows>0 and cols aligned to 32");
        return cpu("KAI CPU Q4_0 x Q8_0 fallback");
    }

    public MixedQuantizedMatVecExecutionResult executeQ4_0Q8_0MatVec(byte[] matrixQ4_0, int rows, int cols, float[] vectorF32) {
        Objects.requireNonNull(matrixQ4_0, "matrixQ4_0");
        Objects.requireNonNull(vectorF32, "vectorF32");
        long expected = KAIQ4_0Codec.matrixBytes(rows, cols);
        if (matrixQ4_0.length != expected) throw new IllegalArgumentException("Q4_0 matrix bytes do not match shape");
        if (vectorF32.length != cols) throw new IllegalArgumentException("vector length does not match cols");
        Decision d = decideQ4_0Q8_0MatVec(rows, cols);
        long start = System.nanoTime();
        byte[] q8 = quantizeF32ToQ8_0(vectorF32);
        float[] out = executeCpuQ4_0Q8_0MatVec(matrixQ4_0, rows, cols, q8);
        return new MixedQuantizedMatVecExecutionResult(d, KAITensorType.Q4_0, KAITensorType.Q8_0,
                rows, cols, matrixQ4_0.length,
                Math.multiplyExact((long) vectorF32.length, Float.BYTES), q8.length,
                Math.multiplyExact((long) out.length, Float.BYTES), true, true, out,
                System.nanoTime() - start);
    }

    private static byte[] quantizeF32ToQ8_0(float[] values) {
        if (values.length == 0 || values.length % Q8_0_BLOCK_ELEMENTS != 0)
            throw new IllegalArgumentException("Q8_0 activation length must be >0 and aligned to 32");
        int blocks = values.length / Q8_0_BLOCK_ELEMENTS;
        byte[] out = new byte[Math.multiplyExact(blocks, Q8_0_BLOCK_BYTES)];
        for (int b = 0; b < blocks; b++) {
            int vo = b * Q8_0_BLOCK_ELEMENTS, bo = b * Q8_0_BLOCK_BYTES;
            float amax = 0f;
            for (int i = 0; i < Q8_0_BLOCK_ELEMENTS; i++) amax = Math.max(amax, Math.abs(values[vo + i]));
            float d = amax == 0f ? 0f : amax / 127f;
            short h = Float.floatToFloat16(d);
            out[bo] = (byte) (h & 0xff); out[bo + 1] = (byte) ((h >>> 8) & 0xff);
            float stored = Float.float16ToFloat(h);
            float inv = stored == 0f ? 0f : 1f / stored;
            for (int i = 0; i < Q8_0_BLOCK_ELEMENTS; i++) {
                int q = stored == 0f ? 0 : Math.max(-127, Math.min(127, Math.round(values[vo + i] * inv)));
                out[bo + 2 + i] = (byte) q;
            }
        }
        return out;
    }

    private static float[] executeCpuQ4_0Q8_0MatVec(byte[] matrix, int rows, int cols, byte[] vectorQ8) {
        int blocks = cols / KAIQ4_0Codec.BLOCK_ELEMENTS;
        int rowBytes = Math.toIntExact(KAIQ4_0Codec.rowBytes(cols));
        if (vectorQ8.length != q8_0RowBytes(cols)) throw new IllegalArgumentException("Q8_0 activation bytes do not match cols");
        float[] out = new float[rows];
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            for (int row = from; row < to; row++) {
                int ro = row * rowBytes; float sum = 0f;
                for (int b = 0; b < blocks; b++)
                    sum += q4_0Q8_0DotBlock(matrix, ro + b * KAIQ4_0Codec.BLOCK_BYTES, vectorQ8, b * Q8_0_BLOCK_BYTES);
                out[row] = sum;
            }
        });
        return out;
    }

    private static float q4_0Q8_0DotBlock(byte[] q4, int q4Offset, byte[] q8, int q8Offset) {
        int q4lo = q4[q4Offset] & 0xff, q4hi = q4[q4Offset + 1] & 0xff;
        float d4 = Float.float16ToFloat((short) (q4lo | (q4hi << 8)));
        int q8lo = q8[q8Offset] & 0xff, q8hi = q8[q8Offset + 1] & 0xff;
        float d8 = Float.float16ToFloat((short) (q8lo | (q8hi << 8)));
        int dot = 0;
        for (int i = 0; i < 16; i++) {
            int packed = q4[q4Offset + 2 + i] & 0xff;
            dot += ((packed & 0x0f) - 8) * q8[q8Offset + 2 + i];
            dot += (((packed >>> 4) & 0x0f) - 8) * q8[q8Offset + 18 + i];
        }
        return (d4 * d8) * dot;
    }

    public Decision decideF32RmsNorm(int elements) {
        if (elements <= 0) throw new IllegalArgumentException("elements must be > 0");
        return cpu("KAI CPU RMS_NORM fallback; CUDA fused paths execute before router");
    }

    public RmsNormExecutionResult executeF32RmsNorm(float[] input, float epsilon) {
        Objects.requireNonNull(input, "input");
        if (input.length == 0) throw new IllegalArgumentException("input must not be empty");
        if (!(epsilon > 0f) || !Float.isFinite(epsilon)) throw new IllegalArgumentException("epsilon must be finite and >0");
        Decision d = decideF32RmsNorm(input.length);
        long start = System.nanoTime();
        double ss = 0d; for (float v : input) ss += (double) v * v;
        double ms = ss / input.length, inv = 1d / Math.sqrt(ms + epsilon);
        float[] out = new float[input.length]; double oss = 0d;
        for (int i = 0; i < input.length; i++) { out[i] = (float) (input[i] * inv); oss += (double) out[i] * out[i]; }
        return new RmsNormExecutionResult(d, KAITensorType.F32, input.length, epsilon,
                Math.multiplyExact((long) input.length, Float.BYTES),
                Math.multiplyExact((long) out.length, Float.BYTES), ms, inv, oss / out.length,
                out, System.nanoTime() - start);
    }

    public Decision decideF32SiluMul(int elements) {
        if (elements <= 0) throw new IllegalArgumentException("elements must be > 0");
        return cpu("KAI CPU SILU_MUL fallback; CUDA fused paths execute before router");
    }

    public SiluMulExecutionResult executeF32SiluMul(float[] gate, float[] up) {
        Objects.requireNonNull(gate, "gate"); Objects.requireNonNull(up, "up");
        if (gate.length == 0 || gate.length != up.length) throw new IllegalArgumentException("invalid gate/up tensors");
        Decision d = decideF32SiluMul(gate.length); long start = System.nanoTime();
        float[] out = new float[gate.length];
        for (int i = 0; i < out.length; i++) out[i] = (float) (gate[i] / (1.0 + Math.exp(-gate[i]))) * up[i];
        long bytes = Math.multiplyExact((long) out.length, Float.BYTES);
        return new SiluMulExecutionResult(d, KAITensorType.F32, out.length, bytes, bytes, bytes, out, System.nanoTime() - start);
    }

    public Decision decideF32RopeNormal(int elements, int nDims, int position, float freqBase) {
        validateRope(elements, nDims, position, freqBase);
        return cpu("KAI CPU ROPE_NORMAL fallback");
    }

    public RopeNormalExecutionResult executeF32RopeNormal(float[] input, int nDims, int position, float freqBase) {
        Objects.requireNonNull(input, "input"); validateRope(input.length, nDims, position, freqBase);
        Decision d = decideF32RopeNormal(input.length, nDims, position, freqBase); long start = System.nanoTime();
        float[] out = input.clone(); double thetaScale = Math.pow((double) freqBase, -2.0d / nDims);
        for (int i0 = 0; i0 < nDims; i0 += 2) {
            int pair = i0 / 2; double theta = position * Math.pow(thetaScale, pair), c = Math.cos(theta), s = Math.sin(theta);
            float x0 = input[i0], x1 = input[i0 + 1];
            out[i0] = (float) (x0 * c - x1 * s); out[i0 + 1] = (float) (x0 * s + x1 * c);
        }
        long bytes = Math.multiplyExact((long) input.length, Float.BYTES);
        return new RopeNormalExecutionResult(d, KAITensorType.F32, input.length, nDims, position, freqBase,
                1f, false, false, bytes, bytes, out, System.nanoTime() - start);
    }

    public Decision decideF32RopeNeox(int elements, int nDims, int position, float freqBase) {
        validateRope(elements, nDims, position, freqBase);
        return cpu("KAI CPU NeoX RoPE fallback");
    }

    public RopeNeoxExecutionResult executeF32RopeNeox(float[] input, int nDims, int position, float freqBase) {
        Objects.requireNonNull(input, "input"); validateRope(input.length, nDims, position, freqBase);
        Decision d = decideF32RopeNeox(input.length, nDims, position, freqBase); long start = System.nanoTime();
        float[] out = input.clone(); int half = nDims / 2;
        for (int i = 0; i < half; i++) {
            double theta = position * Math.pow((double) freqBase, -2.0d * i / nDims), c = Math.cos(theta), s = Math.sin(theta);
            float x0 = input[i], x1 = input[i + half];
            out[i] = (float) (x0 * c - x1 * s); out[i + half] = (float) (x0 * s + x1 * c);
        }
        long bytes = Math.multiplyExact((long) input.length, Float.BYTES);
        return new RopeNeoxExecutionResult(d, KAITensorType.F32, input.length, nDims, position, freqBase,
                bytes, bytes, out, System.nanoTime() - start);
    }

    private static void validateRope(int elements, int nDims, int position, float freqBase) {
        if (elements <= 0 || nDims <= 0 || nDims > elements || (nDims & 1) != 0 || position < 0 || !(freqBase > 0f) || !Float.isFinite(freqBase))
            throw new IllegalArgumentException("invalid RoPE parameters");
    }

    public Decision decideF32Softmax(int elements) {
        if (elements <= 0) throw new IllegalArgumentException("elements must be > 0");
        return cpu("KAI CPU SOFTMAX fallback");
    }

    public SoftmaxExecutionResult executeF32Softmax(float[] input) {
        Objects.requireNonNull(input, "input"); if (input.length == 0) throw new IllegalArgumentException("SOFTMAX input must not be empty");
        Decision d = decideF32Softmax(input.length); long start = System.nanoTime();
        float max = Float.NEGATIVE_INFINITY;
        for (float v : input) { if (!Float.isFinite(v)) throw new IllegalArgumentException("SOFTMAX values must be finite"); if (v > max) max = v; }
        double sum = 0d; double[] exp = new double[input.length];
        for (int i = 0; i < input.length; i++) { exp[i] = Math.exp((double) input[i] - max); sum += exp[i]; }
        if (!(sum > 0d) || !Double.isFinite(sum)) throw new IllegalStateException("SOFTMAX exponential sum is invalid");
        float[] out = new float[input.length]; double os = 0d;
        for (int i = 0; i < out.length; i++) { out[i] = (float) (exp[i] / sum); os += out[i]; }
        long bytes = Math.multiplyExact((long) out.length, Float.BYTES);
        return new SoftmaxExecutionResult(d, KAITensorType.F32, out.length, bytes, bytes, max, sum, os, out, System.nanoTime() - start);
    }

    private static long q8_0RowBytes(int cols) {
        if (cols <= 0 || cols % Q8_0_BLOCK_ELEMENTS != 0) throw new IllegalArgumentException("Q8_0 cols must align to 32");
        return Math.multiplyExact((long) cols / Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES);
    }
    private static long q8_0MatrixBytes(int rows, int cols) {
        if (rows <= 0) throw new IllegalArgumentException("rows must be >0");
        return Math.multiplyExact((long) rows, q8_0RowBytes(cols));
    }
    private static float q8_0DotBlock(byte[] data, int blockOffset, float[] vector, int vectorOffset) {
        int lo = data[blockOffset] & 0xff, hi = data[blockOffset + 1] & 0xff;
        float d = Float.float16ToFloat((short) (lo | (hi << 8))); float sum = 0f;
        for (int i = 0; i < Q8_0_BLOCK_ELEMENTS; i++) sum += (d * data[blockOffset + 2 + i]) * vector[vectorOffset + i];
        return sum;
    }

    // ---------------------------------------------------------------------
    // Compatibility-only telemetry for the V6.32.0 console. These
    // methods intentionally report disabled/zero. They do not execute any
    // graphics or inference path and can be removed with the console cleanup.
    // ---------------------------------------------------------------------
    public static void beginGpuAwtMatVecBenchmark(int projections, int maxSeconds) { }
    public static boolean gpuAwtMatVecEnabled(){return false;} public static boolean gpuAwtMatVecQ4KEnabled(){return false;}
    public static boolean gpuAwtMatVecQ6KEnabled(){return false;} public static boolean gpuAwtMatVecCpuFailoverEnabled(){return false;}
    public static int gpuAwtMatVecAtlasColumns(){return 0;} public static int gpuAwtMatVecBatchChunks(){return 0;}
    public static boolean gpuAwtMatVecTextureTensorBatchingEnabled(){return false;} public static int gpuAwtMatVecTextureTensorMaxMiB(){return 0;}
    public static int gpuAwtMatVecTextureTensorMaxChunks(){return 0;} public static int gpuAwtMatVecPrefillChunkBatch(){return 0;}
    public static int gpuAwtMatVecPrefillTokenBatch(){return 0;} public static int gpuAwtMatVecRefinePairs(){return 0;}
    public static boolean gpuAwtMatVecLogEach(){return false;} public static boolean gpuAwtMatVecProgressEnabled(){return false;}
    public static boolean gpuAwtMatVecTransientEnabled(){return false;} public static long gpuAwtMatVecExecutions(){return 0;}
    public static long gpuAwtMatVecQ4KExecutions(){return 0;} public static long gpuAwtMatVecQ6KExecutions(){return 0;}
    public static long gpuAwtMatVecRows(){return 0;} public static long gpuAwtMatVecRowBlocks(){return 0;}
    public static long gpuAwtMatVecChunks(){return 0;} public static long gpuAwtMatVecStages(){return 0;}
    public static long gpuAwtMatVecReadbacks(){return 0;} public static long gpuAwtMatVecRefinedPairs(){return 0;}
    public static long gpuAwtMatVecCpuFailovers(){return 0;} public static double gpuAwtMatVecWallMillis(){return 0;}
    public static long gpuAwtMatVecBatchProjections(){return 0;} public static long gpuAwtMatVecBatchVectors(){return 0;}
    public static long gpuAwtMatVecBatchPhysicalCalls(){return 0;} public static long gpuAwtMatVecBatchWeightDecodes(){return 0;}
    public static boolean gpuAwtMatVecBenchmarkOnly(){return false;} public static int gpuAwtMatVecBenchmarkProjections(){return 0;}
    public static int gpuAwtMatVecBenchmarkMaxSeconds(){return 0;} public static boolean gpuAwtMatVecActualTokenBenchmarkEnabled(){return false;}
    public static int gpuAwtMatVecActualTokenBenchmarkTokens(){return 0;} public static boolean gpuAwtMatVecActualTokenCpuPrefillEnabled(){return false;}
    public static int gpuAwtMatVecSampleValidationRows(){return 0;} public static double gpuAwtMatVecSampleValidationMaxScaledPct(){return 0;}
    public static GpuAwtMatVecBenchmarkSnapshot gpuAwtMatVecBenchmarkSnapshot(){return disabledSnapshot();}
    public static GpuAwtMatVecBenchmarkSnapshot gpuAwtMatVecFrozenBenchmarkSnapshot(){return disabledSnapshot();}
    public static String gpuAwtMatVecFrozenBenchmarkReason(){return "REMOVED_V6.32.0";}

    private static GpuAwtMatVecBenchmarkSnapshot disabledSnapshot(){
        return new GpuAwtMatVecBenchmarkSnapshot(0L,0L,0L,0.0,0.0,0L,0.0,0.0);
    }
    public record GpuAwtMatVecBenchmarkSnapshot(
            long projections,
            long vectors,
            long workUnits,
            double measuredMillis,
            double nsPerWorkUnit,
            long decoderWorkUnitsPerToken,
            double estimatedDecoderMillisPerToken,
            double estimatedDecoderTokensPerSecond) { }
    public static final class GpuAwtMatVecBenchmarkCompleteException extends RuntimeException {
        private final String reason; private final GpuAwtMatVecBenchmarkSnapshot snapshot;
        public GpuAwtMatVecBenchmarkCompleteException(String reason,GpuAwtMatVecBenchmarkSnapshot snapshot){super(reason);this.reason=reason;this.snapshot=snapshot;}
        public String reason(){return reason;} public GpuAwtMatVecBenchmarkSnapshot snapshot(){return snapshot;}
    }

    public static long fragmentShadowQ4KOffloads(){return 0;} public static double fragmentShadowLastAbsError(){return 0;}
    public static double fragmentShadowLastRelativeError(){return 0;} public static long fragmentPanelQ4KExecutions(){return 0;}
    public static long fragmentPanelQ4KRows(){return 0;} public static double fragmentPanelLastMaxAbsError(){return 0;}
    public static double fragmentPanelLastMaxRelativeError(){return 0;} public static double fragmentPanelLastMeanRelativeError(){return 0;}
    public static double fragmentPanelLastMaxScaledError(){return 0;} public static double fragmentPanelLastMeanScaledError(){return 0;}
    public static long fragmentBlock256Executions(){return 0;} public static long fragmentBlock256Rows(){return 0;}
    public static long fragmentBlock256Chunks(){return 0;} public static double fragmentBlock256LastMaxAbsError(){return 0;}
    public static double fragmentBlock256LastMaxRelativeError(){return 0;} public static double fragmentBlock256LastMaxScaledError(){return 0;}
    public static double fragmentBlock256LastMeanScaledError(){return 0;} public static double fragmentBlock256LastWallMs(){return 0;}
    public static long fragmentPanel36Executions(){return 0;} public static long fragmentPanel36Rows(){return 0;}
    public static long fragmentFullRow36Executions(){return 0;} public static long fragmentFullRow36Rows(){return 0;}
    public static long fragmentFullRow36Chunks(){return 0;} public static int fragmentFullRow36LastCols(){return 0;}
    public static double fragmentFullRow36LastMaxAbsError(){return 0;} public static double fragmentFullRow36LastMaxRelativeError(){return 0;}
    public static double fragmentFullRow36LastMaxScaledError(){return 0;} public static double fragmentFullRow36LastMeanScaledError(){return 0;}
    public static double fragmentFullRow36LastWallMs(){return 0;} public static int fragmentFullRow36LastWorstRow(){return -1;}
    public static double fragmentFullRow36LastWorstCpu(){return 0;} public static double fragmentFullRow36LastWorstGpu(){return 0;}
    public static long fragmentPanel54Executions(){return 0;} public static long fragmentPanel54Rows(){return 0;}
    public static long fragmentFullRow54Executions(){return 0;} public static long fragmentFullRow54Rows(){return 0;}
    public static long fragmentFullRow54Chunks(){return 0;} public static int fragmentFullRow54LastCols(){return 0;}
    public static double fragmentFullRow54LastMaxAbsError(){return 0;} public static double fragmentFullRow54LastMaxRelativeError(){return 0;}
    public static double fragmentFullRow54LastMaxScaledError(){return 0;} public static double fragmentFullRow54LastMeanScaledError(){return 0;}
    public static double fragmentFullRow54LastWallMs(){return 0;}
    public static int fragmentAttention0QkvoCompleted(){return 0;} public static long fragmentAttention0QkvoTotalStages(){return 0;}
    public static long fragmentAttention0QkvoTotalReadbacks(){return 0;} public static double fragmentAttention0QkvoTotalWallMs(){return 0;}
    public static double fragmentAttention0QkvoWorstScaledError(){return 0;} public static String fragmentAttention0QkvoCoverage(){return "REMOVED";}
    public static double fragmentAttention0ProjectionMaxScaledError(int role){return 0;} public static double fragmentAttention0ProjectionWallMs(int role){return 0;}
    public static int fragmentFfn0GudCompleted(){return 0;} public static long fragmentFfn0GudTotalStages(){return 0;}
    public static long fragmentFfn0GudTotalReadbacks(){return 0;} public static double fragmentFfn0GudTotalWallMs(){return 0;}
    public static double fragmentFfn0GudWorstScaledError(){return 0;} public static String fragmentFfn0GudCoverage(){return "REMOVED";}
    public static double fragmentFfn0ProjectionMaxScaledError(int role){return 0;} public static double fragmentFfn0ProjectionWallMs(int role){return 0;}
    public static boolean fragmentMultiLayer8Enabled(){return false;} public static int fragmentMultiLayer8CompletedProjections(){return 0;}
    public static int fragmentMultiLayer8CompletedLayers(){return 0;} public static long fragmentMultiLayer8TotalStages(){return 0;}
    public static long fragmentMultiLayer8TotalReadbacks(){return 0;} public static double fragmentMultiLayer8TotalWallMs(){return 0;}
    public static double fragmentMultiLayer8WorstScaledError(){return 0;} public static String fragmentMultiLayer8Layers(){return "REMOVED";}
    public static String fragmentMultiLayer8Coverage(){return "REMOVED";} public static String fragmentMultiLayer8LayerSummary(){return "REMOVED";}
    public static int fragmentCandidateValidationPasses(){return 0;} public static int fragmentCandidateValidationCompletedSlots(){return 0;}
    public static int fragmentCandidateValidationTotalRuns(){return 0;} public static boolean fragmentCandidateEnabled(){return false;}
    public static boolean fragmentCandidateApplyEnabled(){return false;} public static double fragmentCandidateMaxScaledPct(){return 0;}
    public static int fragmentCandidateRequiredUsefulRows(){return 0;} public static int fragmentCandidateEvaluated(){return 0;}
    public static int fragmentCandidateEligible(){return 0;} public static int fragmentCandidateRejected(){return 0;}
    public static int fragmentCandidateApplied(){return 0;} public static long fragmentCandidateRowsProduced(){return 0;}
    public static long fragmentCandidateRowsApplied(){return 0;} public static long fragmentCandidateRowsEligible(){return 0;}
    public static long fragmentCandidateRowsRejected(){return 0;} public static int fragmentCandidateFullyEligibleProjections(){return 0;}
    public static int fragmentCandidatePartialProjections(){return 0;} public static int fragmentCandidateZeroEligibleProjections(){return 0;}
    public static double fragmentCandidateWorstAppliedRowScaledPct(){return 0;} public static double fragmentCandidateBestRejectedRowScaledPct(){return 0;}
    public static double fragmentCandidateWorstEligibleScaledPct(){return 0;} public static double fragmentCandidateBestRejectedScaledPct(){return 0;}
    public static long fragmentFullRowExecutions(){return 0;} public static long fragmentFullRowRows(){return 0;}
    public static long fragmentFullRowChunks(){return 0;} public static int fragmentFullRowLastCols(){return 0;}
    public static double fragmentFullRowLastMaxAbsError(){return 0;} public static double fragmentFullRowLastMaxRelativeError(){return 0;}
    public static double fragmentFullRowLastMaxScaledError(){return 0;} public static double fragmentFullRowLastMeanScaledError(){return 0;}
    public static double fragmentFullRowLastWallMs(){return 0;}

    public record Decision(KAITensorExecutionMode mode, boolean gpuGeneralEligible, boolean cpuFallbackRequired, String detail) {
        public Decision { Objects.requireNonNull(mode,"mode"); Objects.requireNonNull(detail,"detail"); if (gpuGeneralEligible == cpuFallbackRequired) throw new IllegalArgumentException("exactly one execution path must be selected"); }
    }
    public record ExecutionResult(Decision decision, KAITensorType tensorType, int elements, long bytesPerTensor, float[] output, long elapsedNanos) {
        public ExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(tensorType); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record MatVecExecutionResult(Decision decision, KAITensorType tensorType, int rows, int cols, long matrixBytes, long vectorBytes, long outputBytes, float[] output, long elapsedNanos) {
        public MatVecExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(tensorType); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record MixedQuantizedMatVecExecutionResult(Decision decision, KAITensorType matrixType, KAITensorType activationType, int rows, int cols, long matrixBytes, long vectorF32Bytes, long vectorQuantizedBytes, long outputBytes, boolean activationQuantizedOnce, boolean packedDotProduct, float[] output, long elapsedNanos) {
        public MixedQuantizedMatVecExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record RmsNormExecutionResult(Decision decision, KAITensorType tensorType, int elements, float epsilon, long inputBytes, long outputBytes, double meanSquareInput, double inverseRms, double meanSquareOutput, float[] output, long elapsedNanos) {
        public RmsNormExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record SiluMulExecutionResult(Decision decision, KAITensorType tensorType, int elements, long gateBytes, long upBytes, long outputBytes, float[] output, long elapsedNanos) {
        public SiluMulExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record RopeNormalExecutionResult(Decision decision, KAITensorType tensorType, int elements, int nDims, int position, float freqBase, float freqScale, boolean yarnEnabled, boolean freqFactorsEnabled, long inputBytes, long outputBytes, float[] output, long elapsedNanos) {
        public RopeNormalExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record SoftmaxExecutionResult(Decision decision, KAITensorType tensorType, int elements, long inputBytes, long outputBytes, float maxInput, double exponentialSum, double outputSum, float[] output, long elapsedNanos) {
        public SoftmaxExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record RopeNeoxExecutionResult(Decision decision, KAITensorType type, int elements, int nDims, int position, float freqBase, long inputBytes, long outputBytes, float[] output, long elapsedNanos) {
        public RopeNeoxExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
    public record QuantizedMatVecExecutionResult(Decision decision, KAITensorType matrixType, int rows, int cols, long matrixBytes, long vectorBytes, long outputBytes, boolean dequantizeOnTheFly, float[] output, long elapsedNanos) {
        public QuantizedMatVecExecutionResult { Objects.requireNonNull(decision); Objects.requireNonNull(output); output=output.clone(); }
        @Override public float[] output(){return output.clone();}
    }
}
