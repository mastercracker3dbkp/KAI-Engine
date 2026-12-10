package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Matriz de pesos usada por el port Llama de KAI.
 *
 * V6.32.0 mantiene el tipo físico GGUF y delega el MATVEC al
 * KAITensorExecutionRouter. No conoce AWT ni OpenGL.
 *
 * Layout lógico de una matriz GGUF/ggml 2D:
 *   shape[0] = columnas de entrada (ne0)
 *   shape[1] = filas de salida  (ne1)
 */
public final class KAILlamaWeightMatrix {

    private static final AtomicLong BATCH_PROJECTION_INVOCATIONS = new AtomicLong();
    private static final AtomicLong BATCH_VECTORS = new AtomicLong();
    private static final AtomicLong PACKED_BATCH_PROJECTIONS = new AtomicLong();

    // V6.32.0: Q6_K grouped Q8_K ownership/sharing diagnostics. Updated only
    // at projection/group boundaries, never in the SIMD inner loop.
    private static final AtomicLong Q6_Q8_OWNED_QUANTIZATIONS = new AtomicLong();
    private static final AtomicLong Q6_Q8_SHARED_GROUPS = new AtomicLong();
    private static final AtomicLong Q6_Q8_CROSS_TYPE_SHARED_GROUPS = new AtomicLong();
    private static final AtomicLong Q6_Q8_SHARED_USES = new AtomicLong();
    private static final AtomicLong Q6_Q8_AVOIDED_QUANTIZATIONS = new AtomicLong();

    private final String name;
    private final KAITensorType type;
    private final int rows;
    private final int cols;
    private final float[] f32;
    private final byte[] packed;
    private final ByteBuffer packedView;
    private final MemorySegment packedSegment;
    private volatile KAIQ4K8x8RepackedMatrix q4Repacked;
    private volatile boolean q4RepackAttempted;
    // V6.32.0 llama.cpp-style 8-output Q4_Kx8 execution layout.
    private volatile KAIQ4KLlamaX8RepackedMatrix q4LlamaX8Repacked;
    private volatile boolean q4LlamaX8Attempted;

    private KAILlamaWeightMatrix(
            String name,
            KAITensorType type,
            int rows,
            int cols,
            float[] f32,
            byte[] packed) {
        this(name, type, rows, cols, f32, packed, (ByteBuffer) null, null);
    }

    private KAILlamaWeightMatrix(
            String name,
            KAITensorType type,
            int rows,
            int cols,
            float[] f32,
            byte[] packed,
            ByteBuffer packedView) {
        this(name, type, rows, cols, f32, packed, packedView, null);
    }

    private KAILlamaWeightMatrix(
            String name,
            KAITensorType type,
            int rows,
            int cols,
            float[] f32,
            byte[] packed,
            ByteBuffer packedView,
            KAIQ4K8x8RepackedMatrix q4Repacked) {
        this(name, type, rows, cols, f32, packed,
                packedView != null ? MemorySegment.ofBuffer(
                        packedView.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN)).asReadOnly() : null,
                packedView, q4Repacked);
    }

    private KAILlamaWeightMatrix(
            String name,
            KAITensorType type,
            int rows,
            int cols,
            float[] f32,
            byte[] packed,
            MemorySegment packedSegment,
            KAIQ4K8x8RepackedMatrix q4Repacked) {
        this(name, type, rows, cols, f32, packed, packedSegment, null, q4Repacked);
    }

    private KAILlamaWeightMatrix(
            String name,
            KAITensorType type,
            int rows,
            int cols,
            float[] f32,
            byte[] packed,
            MemorySegment packedSegment,
            ByteBuffer legacyPackedView,
            KAIQ4K8x8RepackedMatrix q4Repacked) {

        this.name = Objects.requireNonNull(name, "name");
        this.type = Objects.requireNonNull(type, "type");
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException("rows and cols must be > 0");
        }
        this.rows = rows;
        this.cols = cols;
        this.f32 = f32 != null ? f32.clone() : null;
        this.packed = packed != null ? packed.clone() : null;
        this.packedSegment = packedSegment != null ? packedSegment.asReadOnly() : null;

        // Historical ByteBuffer kernels remain as controls in AUTO, but the
        // Java-25 production path owns the MemorySegment directly from GGUF.
        if (legacyPackedView != null) {
            this.packedView = legacyPackedView.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
            this.packedView.position(0);
        } else if (this.packedSegment != null && this.packedSegment.byteSize() <= Integer.MAX_VALUE) {
            this.packedView = this.packedSegment.asByteBuffer()
                    .asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
            this.packedView.position(0);
        } else {
            this.packedView = null;
        }
        this.q4Repacked = q4Repacked;
    }

    public static KAILlamaWeightMatrix f32(
            String name,
            int rows,
            int cols,
            float[] values) {

        Objects.requireNonNull(values, "values");
        if (values.length != Math.multiplyExact(rows, cols)) {
            throw new IllegalArgumentException("F32 matrix length does not match rows*cols");
        }
        return new KAILlamaWeightMatrix(
                name, KAITensorType.F32, rows, cols, values, null);
    }

    /**
     * Construye una matriz directamente desde un tensor GGUF retenido por el
     * KAILlamaModel. En V6.32.0 se soportan los formatos ya ejecutables por
     * el router: F32, F16, BF16, Q4_0 y Q8_0.
     */
    public static KAILlamaWeightMatrix fromModel(
            KAILlamaModel model,
            String tensorName) {

        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(tensorName, "tensorName");

        KAITensor tensor = model.tensorStore().tensor(tensorName);
        if (tensor.dimensions() != 2) {
            throw new IllegalArgumentException(
                    "Expected 2D weight tensor: " + tensorName);
        }

        int cols = Math.toIntExact(tensor.dimension(0));
        int rows = Math.toIntExact(tensor.dimension(1));
        MemorySegment data = model.tensorSegment(tensor).asReadOnly();

        return switch (tensor.type()) {
            case F32 -> f32(tensorName, rows, cols,
                    readF32(data, Math.multiplyExact(rows, cols)));
            case F16 -> f32(tensorName, rows, cols,
                    readF16(data, Math.multiplyExact(rows, cols)));
            case BF16 -> f32(tensorName, rows, cols,
                    readBF16(data, Math.multiplyExact(rows, cols)));
            case Q4_0, Q8_0 -> new KAILlamaWeightMatrix(
                    tensorName, tensor.type(), rows, cols, null, readBytes(data));
            case Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS ->
                    new KAILlamaWeightMatrix(
                            tensorName, tensor.type(), rows, cols, null, null,
                            data, null);
            default -> throw new UnsupportedOperationException(
                    "V6.32.0 Qwen2 forward does not yet execute matrix type "
                    + tensor.type() + " for " + tensorName);
        };
    }

    /** V6.54.12: a single expert matrix from a GGUF 3D weight plane.
     * K-quantized expert data stays zero-copy in the model-owned MemorySegment.
     * The caller must retain the model for the lifetime of this matrix.
     */
    static KAILlamaWeightMatrix fromExpertView(KAIExpertTensorView view, int expert) {
        Objects.requireNonNull(view, "view");
        MemorySegment plane = view.expertSegment(expert);
        String id = view.name() + "#expert=" + expert;
        int rows = view.rows(), cols = view.columns();
        return switch (view.type()) {
            case F32 -> f32(id, rows, cols, readF32(plane, Math.multiplyExact(rows, cols)));
            case F16 -> f32(id, rows, cols, readF16(plane, Math.multiplyExact(rows, cols)));
            case BF16 -> f32(id, rows, cols, readBF16(plane, Math.multiplyExact(rows, cols)));
            case Q4_0, Q8_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS ->
                    new KAILlamaWeightMatrix(id, view.type(), rows, cols, null, null, plane, null);
            default -> throw new UnsupportedOperationException("MoE expert tensor type " + view.type());
        };
    }

    /** V6.54.12 safe MoE projection, strict CPU path unless separately enabled.
     * Does not reuse or mutate any global CUDA certification flag of dense FFNs.
     */
    void moeMatVecInto(KAITensorExecutionRouter router, float[] input, float[] output) {
        if (input == null || input.length != cols || output == null || output.length != rows)
            throw new IllegalArgumentException("MoE expert projection shape mismatch: " + name);
        if ((type == KAITensorType.Q4_K || type == KAITensorType.Q6_K)
                && name.contains("#expert=")
                && KAICudaQ4KRuntime.executeMoeExpert(this, input, output)) {
            return;
        }
        // CUDA admission rejection or missing device always leaves the CPU
        // GGUF-backed expert untouched and executes the same projection here.
        if (type == KAITensorType.F32 || type == KAITensorType.F16 || type == KAITensorType.BF16) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                for (int row = from; row < to; row++) {
                    float sum = 0.0f;
                    int base = row * cols;
                    for (int col = 0; col < cols; col++) sum += f32[base + col] * input[col];
                    output[row] = sum;
                }
            });
        } else if (type == KAITensorType.Q4_K) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KMemorySegmentF32RowKernel.dotRows(packedSegment, from, to, cols, input, output));
        } else if (type == KAITensorType.Q6_K) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ6KMemorySegmentF32RowKernel.dotRows(packedSegment, from, to, cols, input, output));
        } else {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIAllQCodec.dotRows(type, packedSegmentForCuda(), from, to, cols, input, output));
        }
    }

    /** Package-private V6.32.0 certification factory; never used by runtime loading. */
    static KAILlamaWeightMatrix packedForProbe(
            String name, KAITensorType type, int rows, int cols, ByteBuffer data) {
        if (type != KAITensorType.Q4_K && type != KAITensorType.Q5_K && type != KAITensorType.Q6_K) {
            throw new IllegalArgumentException("packedForProbe supports Q4_K/Q5_K/Q6_K only");
        }
        return new KAILlamaWeightMatrix(
                name, type, rows, cols, null, null,
                data.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN));
    }

    public String name() {
        return name;
    }

    public KAITensorType type() {
        return type;
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    /** Read-only packed GGUF view for CUDA K-quant probes/production upload. */
    MemorySegment packedSegmentForCuda() {
        if (!KAIAllQCodec.supports(type)) {
            throw new IllegalStateException("CUDA Q* path requires a supported pure quantized matrix: " + name + " type=" + type);
        }
        if (packedSegment != null) return packedSegment;
        if (packed != null) return MemorySegment.ofArray(packed).asReadOnly();
        throw new IllegalStateException("CUDA Q* path has no packed storage: " + name + " type=" + type);
    }

    /** Backward-compatible Q4 probe alias retained for V6.32.0/51 code. */
    MemorySegment packedSegmentForCudaProbe() {
        if (type != KAITensorType.Q4_K) {
            throw new IllegalStateException("CUDA Q4_K probe requires Q4_K matrix: " + name);
        }
        return packedSegmentForCuda();
    }

    /** Independent dequantized reference for a bounded prefix of real rows. */
    float[] q4KCpuReferenceForCudaProbe(float[] vector, int rowsToRun) {
        if (type != KAITensorType.Q4_K || vector == null || vector.length != cols
                || rowsToRun <= 0 || rowsToRun > rows) {
            throw new IllegalArgumentException("Invalid real Q4_K CUDA probe request: " + name);
        }
        float[] result = new float[rowsToRun];
        float[] decoded = new float[cols];
        for (int row = 0; row < rowsToRun; row++) {
            KAIQ4_KCodec.dequantizeRow(packedSegment, row, cols, decoded, 0);
            float sum = 0.0f;
            for (int col = 0; col < cols; col++) {
                sum = Math.fma(decoded[col], vector[col], sum);
            }
            result[row] = sum;
        }
        return result;
    }

    /** Independent scalar/FMA reference for a bounded prefix of real Q6_K rows. */
    float[] q6KCpuReferenceForCudaProbe(float[] vector, int rowsToRun) {
        if (type != KAITensorType.Q6_K || vector == null || vector.length != cols
                || rowsToRun <= 0 || rowsToRun > rows || packedView == null) {
            throw new IllegalArgumentException("Invalid real Q6_K CUDA probe request: " + name);
        }
        float[] result = new float[rowsToRun];
        for (int row = 0; row < rowsToRun; row++) {
            result[row] = KAIQ6_KCodec.dotRowDecodeFma4(packedView, row, cols, vector);
        }
        return result;
    }

    /**
     * V6.32.0 diagnostic-only Q6 A/B dispatch. Both paths use the same
     * persistent row executor and the same GGUF MemorySegment. They bypass the
     * production codec selector so the experiment cannot change AUTO state.
     */
    void q6IsolationCurrentV62119Into(float[] vector, float[] output) {
        q6IsolationValidateV62119(vector, output);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                KAIQ6KMemorySegmentF32RowKernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    void q6IsolationB2FScalarV62119Into(float[] vector, float[] output) {
        q6IsolationValidateV62119(vector, output);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                KAIQ6KMemorySegmentF32RowB2FV62119Kernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    private void q6IsolationValidateV62119(float[] vector, float[] output) {
        if (type != KAITensorType.Q6_K || packedSegment == null) {
            throw new IllegalStateException("V6.32.0 Q6 isolation requires a direct Q6_K MemorySegment matrix");
        }
        if (vector == null || vector.length != cols || output == null || output.length != rows) {
            throw new IllegalArgumentException("V6.32.0 Q6 isolation shape mismatch for " + name);
        }
    }

    /**
     * V6.32.0 short C2-readiness warmup paths.  These deliberately bypass
     * AUTO selection and execute only a bounded prefix of one real GGUF
     * matrix.  They do not change the production decode mode; their sole job
     * is to make HotSpot compile the exact Q4 V4 / Q6 F32-row bodies and let
     * the caller verify allocation elimination before a full model preload.
     */
    void q4C2WarmupV62120Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q4_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    void q6C2WarmupRegularV62120Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q6_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ6KMemorySegmentF32RowKernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    void q6C2WarmupRecoveryV62120Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q6_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ6KMemorySegmentF32RowV6213Kernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    /** V6.32.0 explicit Q4 llama3 V3 castShape/broadcast failover warmup. */
    void q4WarmupV3V62167Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q4_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ4KMemorySegmentF32Llama3V3Kernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    /** V6.32.0 isolated-class Q4 llama3 V3 recovery warmup. */
    void q4WarmupV3RecoveryV62169Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q4_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ4KMemorySegmentF32Llama3V3RecoveryKernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    /** V6.32.0 explicit Q4 llama3 V2 failover warmup. */
    void q4WarmupV2V62165Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q4_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    /**
     * V6.32.0 explicit Q4 FMA2 failover warmup. This bypasses AUTO selection
     * while measuring the fallback candidate on the same real GGUF matrix,
     * without changing production mode by itself.
     */
    void q4WarmupFma2V62164Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q4_K, vector, output, rowsToRun);
        ByteBuffer view = packedView;
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) -> {
            for (int row = from; row < to; row++) {
                output[row] = KAIQ4_KCodec.dotRowDecodeFma2(view, row, cols, vector);
            }
        });
    }

    /**
     * V6.32.0 explicit Q6 FMA4 failover warmup. This bypasses AUTO selection
     * while measuring the fallback candidate, but does not change the active
     * production mode by itself. The Q4+Q6 warmup button decides whether to
     * promote this mode for the warmup-only session.
     */
    void q6WarmupFma4V62162Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q6_K, vector, output, rowsToRun);
        ByteBuffer view = packedView;
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) -> {
            for (int row = from; row < to; row++) {
                output[row] = KAIQ6_KCodec.dotRowDecodeFma4(view, row, cols, vector);
            }
        });
    }

    /**
     * V6.32.0 diagnostic-only A/B path.  Production decode selection and the
     * production Q6 kernel remain untouched; this invokes the isolated
     * reconstruction variant on the same direct GGUF MemorySegment.
     */
    void q6NoByteShiftSubV62136Into(float[] vector, float[] output, int rowsToRun) {
        c2WarmupValidateV62120(KAITensorType.Q6_K, vector, output, rowsToRun);
        KAICpuParallelExecutor.forRows(rowsToRun, cols, (from, to) ->
                KAIQ6KMemorySegmentF32RowNoByteShiftSubV62136Kernel.dotRows(
                        packedSegment, from, to, cols, vector, output));
    }

    private void c2WarmupValidateV62120(
            KAITensorType expectedType, float[] vector, float[] output, int rowsToRun) {
        if (type != expectedType || packedSegment == null) {
            throw new IllegalStateException(
                    "V6.32.0 C2 warmup requires direct " + expectedType + " MemorySegment matrix: " + name);
        }
        if (rowsToRun <= 0 || rowsToRun > rows
                || vector == null || vector.length != cols
                || output == null || output.length < rowsToRun) {
            throw new IllegalArgumentException("V6.32.0 C2 warmup shape/range mismatch for " + name);
        }
    }

    /** V6.32.0: true when this Q4_K blk.* matrix owns a 2x8-fusable tile-stripe CPU repack. */
    public boolean q4KRepack8x8Available() { return q4Repacked != null; }

    public long q4KRepack8x8Bytes() {
        KAIQ4K8x8RepackedMatrix repacked = q4Repacked;
        return repacked != null ? repacked.byteSize() : 0L;
    }

    /** Build once on first REPACK8 use; ordinary V6.32.0 paths pay no memory cost. */
    KAIQ4K8x8RepackedMatrix ensureQ4KRepack8x8() {
        if (type != KAITensorType.Q4_K || !name.startsWith("blk.")) return null;
        KAIQ4K8x8RepackedMatrix current = q4Repacked;
        if (current != null || q4RepackAttempted) return current;
        synchronized (this) {
            current = q4Repacked;
            if (current == null && !q4RepackAttempted) {
                q4RepackAttempted = true;
                current = KAIQ4K8x8RepackedMatrix.maybeCreate(name, packedView, rows, cols);
                q4Repacked = current;
            }
            return current;
        }
    }

    void discardQ4KRepack8x8() {
        q4Repacked = null;
        q4RepackAttempted = false;
    }

    /** V6.32.0: build-once llama.cpp-style 8-output Q4_Kx8 execution layout. */
    KAIQ4KLlamaX8RepackedMatrix ensureQ4KLlamaX8Repack() {
        if (type != KAITensorType.Q4_K) return null;
        KAIQ4KLlamaX8RepackedMatrix current = q4LlamaX8Repacked;
        if (current != null || q4LlamaX8Attempted) return current;
        synchronized (this) {
            current = q4LlamaX8Repacked;
            if (current == null && !q4LlamaX8Attempted) {
                q4LlamaX8Attempted = true;
                current = KAIQ4KLlamaX8RepackedMatrix.maybeCreate(name, packedView, rows, cols);
                q4LlamaX8Repacked = current;
            }
            return current;
        }
    }

    void discardQ4KLlamaX8Repack() {
        q4LlamaX8Repacked = null;
        q4LlamaX8Attempted = false;
    }

    public boolean q4KLlamaX8Available() { return q4LlamaX8Repacked != null; }
    public long q4KLlamaX8Bytes() {
        KAIQ4KLlamaX8RepackedMatrix current = q4LlamaX8Repacked;
        return current != null ? current.executionByteSize() : 0L;
    }

    /**
     * Obtiene una fila lógica de la matriz, usada por token_embd.weight.
     * Mantiene soporte para los formatos packed ya certificados por KAI.
     */
    public float[] row(int row) {
        float[] out = new float[cols];
        rowInto(row, out);
        return out;
    }

    /** V6.32.0 allocation-free row extraction for the reusable decode workspace. */
    public void rowInto(int row, float[] out) {
        if (row < 0 || row >= rows) {
            throw new IndexOutOfBoundsException("row=" + row);
        }
        Objects.requireNonNull(out, "out");
        if (out.length != cols) {
            throw new IllegalArgumentException("row output length " + out.length + " != " + cols);
        }
        switch (type) {
            case F32, F16, BF16 ->
                    System.arraycopy(f32, row * cols, out, 0, cols);
            case Q4_0 -> {
                int rowBytes = Math.toIntExact(KAIQ4_0Codec.rowBytes(cols));
                KAIQ4_0Codec.dequantizeRow(packed, row * rowBytes, cols, out, 0);
            }
            case Q8_0 -> dequantizeQ8_0Row(row, out);
            case Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, IQ4_NL, IQ4_XS ->
                    KAIAllQCodec.dequantizeRow(type, packedSegmentForCuda(), row, cols, out, 0);
            case Q4_K -> KAIQ4_KCodec.dequantizeRow(packedSegment, row, cols, out, 0);
            case Q5_K -> KAIQ5_KCodec.dequantizeRow(packedSegment, row, cols, out, 0);
            case Q6_K -> KAIQ6_KCodec.dequantizeRow(packedSegment, row, cols, out, 0);
            default -> throw new UnsupportedOperationException(
                    "Unsupported KAI matrix row type: " + type);
        }
    }

    private void dequantizeQ8_0Row(int row, float[] out) {
        if (cols % 32 != 0) {
            throw new IllegalStateException("Q8_0 cols must be aligned to 32");
        }
        int blocks = cols / 32;
        int rowBytes = blocks * 34;
        int base = row * rowBytes;
        for (int block = 0; block < blocks; block++) {
            int off = base + block * 34;
            int lo = packed[off] & 0xff;
            int hi = packed[off + 1] & 0xff;
            float d = Float.float16ToFloat((short) (lo | (hi << 8)));
            int dst = block * 32;
            for (int i = 0; i < 32; i++) {
                out[dst + i] = d * packed[off + 2 + i];
            }
        }
    }

    /**
     * y = W*x conservando el formato físico cuando existe una ruta packed.
     */
    public float[] matVec(
            KAITensorExecutionRouter router,
            float[] vector) {

        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(vector, "vector");
        if (vector.length != cols) {
            throw new IllegalArgumentException(
                    name + " input length " + vector.length + " != " + cols);
        }

        return switch (type) {
            case F32, F16, BF16 -> router.executeF32MatVec(
                    f32, rows, cols, vector).output();
            case Q4_0 -> {
                float[] out = new float[rows];
                matVecInto(router, vector, out, null);
                yield out;
            }
            case Q8_0 -> {
                float[] out = new float[rows];
                matVecInto(router, vector, out, null);
                yield out;
            }
            case Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, IQ4_NL, IQ4_XS -> {
                // Qwen3.5 v6.54.72: IQ4 was previously loadable and supported by
                // matVecInto(), but the public matVec() dispatch rejected it.
                // Route through the established per-type certified CUDA/CPU
                // selection; do not force GPU or bypass numerical admission.
                float[] out = new float[rows];
                matVecInto(router, vector, out, null);
                yield out;
            }
            case Q4_K -> {
                if (router.decideQ4KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK) {
                    float[] out = new float[rows];
                    matVecInto(router, vector, out, null);
                    yield out;
                }
                yield router.executeQ4KMatVec(
                        name, packedView.asReadOnlyBuffer(), rows, cols, vector).output();
            }
            case Q5_K -> {
                float[] out = new float[rows];
                matVecInto(router, vector, out, null);
                yield out;
            }
            case Q6_K -> {
                if (router.decideQ6KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK) {
                    float[] out = new float[rows];
                    matVecInto(router, vector, out, null);
                    yield out;
                }
                yield router.executeQ6KMatVec(
                        name, packedView.asReadOnlyBuffer(), rows, cols, vector).output();
            }
            default -> throw new UnsupportedOperationException(
                    "Unsupported KAI matrix type: " + type);
        };
    }

    /**
     * V6.32.0 allocation-free CPU MATVEC used by interactive decode.
     *
     * Q4_K/Q6_K and F32 write directly into caller-owned storage. If a future
     * Phoenix GPU route becomes eligible, this method deliberately falls back
     * to the existing routed API and copies the result, preserving the rule
     * that GPU access remains behind KAITensorExecutionRouter/Phoenix.
     */
    public void matVecInto(
            KAITensorExecutionRouter router,
            float[] vector,
            float[] output,
            KAICpuKernelProfile profile) {

        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(vector, "vector");
        Objects.requireNonNull(output, "output");
        if (vector.length != cols) {
            throw new IllegalArgumentException(name + " input length " + vector.length + " != " + cols);
        }
        if (output.length != rows) {
            throw new IllegalArgumentException(name + " output length " + output.length + " != " + rows);
        }

        // V6.32.0: allocation measurement is deliberately outside every
        // Q4/Q6 kernel. Snapshot the inference thread + persistent workers
        // while the worker team is quiescent; the hot dotRows methods remain
        // byte-for-byte identical to V6.32.0.
        long allocationBoundaryMark = (type == KAITensorType.Q4_K || type == KAITensorType.Q6_K)
                ? KAICpuAllocationDiagnostics.markTrackedThreads() : -1L;
        long start = System.nanoTime();
        final boolean forceCpuRecovery = KAICudaAttentionGqaRuntime.recoveryTokenActive();
        boolean directCpu = false;
        switch (type) {
            case F32, F16, BF16 -> {
                if (forceCpuRecovery || router.decideF32MatVec(rows, cols).mode() == KAITensorExecutionMode.CPU_FALLBACK) {
                    directCpu = true;
                    KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                        for (int row = from; row < to; row++) {
                            int base = row * cols;
                            float sum = 0.0f;
                            for (int col = 0; col < cols; col++) {
                                sum += f32[base + col] * vector[col];
                            }
                            output[row] = sum;
                        }
                    });
                }
            }
            case Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q8_K, IQ4_NL, IQ4_XS -> {
                // V6.32.0: once a mixed plan is production-certified, prefer
                // the exact shared production context even for a host-visible
                // compatibility call. The isolated All-Q runtime is fallback.
                if (KAICudaQ4KRuntime.execute(this, vector, output)
                        || KAICudaAllQRuntime.execute(this, vector, output)) {
                    directCpu = true;
                } else {
                    directCpu = true;
                    MemorySegment src = packedSegmentForCuda();
                    KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                            KAIAllQCodec.dotRows(type, src, from, to, cols, vector, output));
                }
            }
            case Q4_K -> {
                if (!forceCpuRecovery && KAICudaQ4KRuntime.execute(this, vector, output)) {
                    directCpu = true;
                } else if (forceCpuRecovery || router.decideQ4KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK) {
                    directCpu = true;
                    ByteBuffer view = packedView; // absolute reads only
                    if (KAIQ4_KCodec.memorySegmentF32Llama3V4WideByteDecodeEnabled()) {
                        // V6.32.0: one ByteVector256 load replaces each pair of
                        // ByteVector128 packed-Q4 loads in the V2 hot row.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ4_KCodec.memorySegmentF32Llama3V3DecodeEnabled()) {
                        // V6.32.0 llama3.java-faithful Q4_K/F32 castShape+broadcast challenger.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KMemorySegmentF32Llama3V3Kernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ4_KCodec.memorySegmentF32Llama3V2DecodeEnabled()) {
                        // V6.32.0 flat llama3.java-style Q4_K/F32 B2F challenger.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ4_KCodec.memorySegmentF32RowDecodeEnabled()) {
                        // V6.32.0 Java-friendly challenger: direct GGUF MemorySegment
                        // bytes -> FloatVector weights -> FMA with original F32 activation.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KMemorySegmentF32RowKernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ4_KCodec.q8DecodeEnabled()) {
                        // V6.32.0 scalar packed Q4_K x Q8_K candidate.
                        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                            for (int row = from; row < to; row++) {
                                output[row] = KAIQ4_KCodec.dotRowQ8(view, row, cols, q8);
                            }
                        });
                    } else if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                        // V6.32.0 Java-25 MemorySegment packed-native integer-dot.
                        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KMemorySegmentQ8OneReduceKernel.dotRows(
                                        packedSegment, from, to, cols, q8, output));
                    } else if (KAIQ4_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                        // V6.32.0 Haswell/AVX2 packed-native integer-dot: one
                        // horizontal reduction per Q4_K block, no repack.
                        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KVectorQ8OneReduceKernel.dotRows(
                                        view, from, to, cols, q8, output));
                    } else if (KAIQ4_KCodec.vectorQ8DecodeEnabled()) {
                        // V6.32.0 Haswell/AVX2 packed-native integer-dot: no repack.
                        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KVectorQ8NativeKernel.dotRows(
                                        view, from, to, cols, q8, output));
                    } else if (KAIQ4_KCodec.llamaQ4KX8DecodeEnabled()) {
                        KAIQ4KLlamaX8RepackedMatrix repacked = ensureQ4KLlamaX8Repack();
                        if (repacked != null) {
                            KAIQ8_KActivation q8 = KAIQ4KLlamaX8VectorKernel.quantizeActivation(vector);
                            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                    KAIQ4KLlamaX8VectorKernel.dotRows(repacked, from, to, q8, output));
                        } else {
                            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                    KAIQ4KVectorApiKernel.dotRows(view, from, to, cols, vector, output));
                        }
                    } else if (KAIQ4_KCodec.fusedDecodeEnabled()) {
                        // V6.32.0: fuse adjacent Q4_K rows inside each worker
                        // range so one hot activation stream feeds 2/4 rows.
                        KAIQ4_KCodec.recordFusedProjection(rows);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4_KCodec.dotRowsDecodeFused(
                                        view, from, to, cols, vector, output));
                    } else if (KAIQ4_KCodec.repack8x8DecodeEnabled()) {
                        KAIQ4K8x8RepackedMatrix repacked = ensureQ4KRepack8x8();
                        if (repacked != null) {
                            // V6.32.0: quantize once to compact Q8, then race BLOCKEXP,
                            // DIRECTPAIR, and metadata-hoisted DIRECTPAIR_LOWREG.
                            KAIQ8_KActivation q8 = KAIQ4K8x8VectorKernel.quantizeActivation(vector);
                            if (KAIQ4_KCodec.lowRegRepackDecodeEnabled()) {
                                KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                        KAIQ4K8x8DirectPairLowRegKernel.dotRows(repacked, from, to, q8, output));
                            } else if (KAIQ4_KCodec.directPairRepackDecodeEnabled()) {
                                KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                        KAIQ4K8x8DirectPairKernel.dotRows(repacked, from, to, q8, output));
                            } else {
                                KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                        KAIQ4K8x8VectorKernel.dotRows(repacked, from, to, q8, output));
                            }
                        } else {
                            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                    KAIQ4KVectorApiKernel.dotRows(view, from, to, cols, vector, output));
                        }
                    } else if (KAIQ4_KCodec.vectorApiDecodeEnabled()) {
                        // V6.32.0 packed-native column-vector candidate.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ4KVectorApiKernel.dotRows(
                                        view, from, to, cols, vector, output));
                    } else {
                        if (KAIQ4_KCodec.wide64DecodeEnabled()) {
                            // V6.32.0: one projection-level accounting update;
                            // the hot row kernel itself performs no atomic stats.
                            KAIQ4_KCodec.recordWideProjection(rows, cols);
                        }
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                            for (int row = from; row < to; row++) {
                                output[row] = KAIQ4_KCodec.dotRowDecode(view, row, cols, vector);
                            }
                        });
                    }
                    router.maybeExecuteQ4KFragmentShadow(
                            name, packedView.asReadOnlyBuffer(), rows, cols, vector, output);
                }
            }
            case Q5_K -> {
                if (KAICudaQ4KRuntime.execute(this, vector, output)
                        || KAICudaAllQRuntime.execute(this, vector, output)) {
                    directCpu = true;
                } else {
                    // CPU remains authoritative failover for Q5_K.
                    directCpu = true;
                    KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                            KAIQ5_KCodec.dotRows(
                                    packedSegment, from, to, cols, vector, output));
                }
            }
            case Q6_K -> {
                if (!forceCpuRecovery && KAICudaQ4KRuntime.execute(this, vector, output)) {
                    directCpu = true;
                } else if (forceCpuRecovery || router.decideQ6KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK) {
                    directCpu = true;
                    ByteBuffer view = packedView; // absolute reads only
                    if (KAIQ6_KCodec.memorySegmentF32RowV6213RecoveryDecodeEnabled()) {
                        // V6.32.0 best-of-history: isolated copy of the exact
                        // V6.32.0 Q6/F32 kernel so HotSpot can compile it with a
                        // separate identity and the historical warm-up policy.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ6KMemorySegmentF32RowV6213Kernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ6_KCodec.memorySegmentF32RowDecodeEnabled()) {
                        // V6.32.0 Java-friendly Q6_K/F32 FloatVector challenger.
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ6KMemorySegmentF32RowKernel.dotRows(
                                        packedSegment, from, to, cols, vector, output));
                    } else if (KAIQ6_KCodec.memorySegmentQ8B8873DecodeEnabled()) {
                        // V6.32.0: llama.cpp-b8873-style Q6 zero-point correction.
                        KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ6KMemorySegmentQ8B8873Kernel.dotRows(
                                        packedSegment, from, to, cols, q8, output));
                    } else if (KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                        // V6.32.0: Java-25 MemorySegment Q6_K/Q8_K 1RED.
                        KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ6KMemorySegmentQ8OneReduceKernel.dotRows(
                                        packedSegment, from, to, cols, q8, output));
                    } else if (KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                        // V6.32.0: quantize once, then consume the original GGUF
                        // Q6_K packing through the AVX2 one-reduction kernel.
                        KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                                KAIQ6KVectorQ8OneReduceKernel.dotRows(
                                        view, from, to, cols, q8, output));
                    } else if (KAIQ6_KCodec.q8DecodeEnabled()) {
                        // Scalar Q6_K x Q8_K compatibility route.
                        KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                            for (int row = from; row < to; row++) {
                                output[row] = KAIQ6_KCodec.dotRowQ8(view, row, cols, q8);
                            }
                        });
                    } else {
                        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                            for (int row = from; row < to; row++) {
                                output[row] = KAIQ6_KCodec.dotRowDecode(view, row, cols, vector);
                            }
                        });
                    }
                    router.maybeExecuteQ6KFragmentShadow(
                            name, packedView.asReadOnlyBuffer(), rows, cols, vector, output);
                }
            }
            default -> { }
        }

        if (!directCpu) {
            float[] routed = matVec(router, vector);
            System.arraycopy(routed, 0, output, 0, rows);
        }

        long elapsed = System.nanoTime() - start;
        if (allocationBoundaryMark >= 0L) {
            KAICpuAllocationDiagnostics.recordMatrixBoundary(
                    allocationBoundaryMark, type, rows);
        }
        if (profile != null) profile.record(type, name, rows, cols, elapsed);
    }


    /**
     * V6.32.0 grouped CPU decode dispatch for Q/K/V projections sharing the
     * same activation. Tensor arithmetic and per-row accumulation order are
     * unchanged; only the persistent worker-team wakeup/barrier is shared.
     */
    public static void matVecIntoGroup3(
            KAITensorExecutionRouter router,
            float[] vector,
            KAILlamaWeightMatrix a, float[] outA,
            KAILlamaWeightMatrix b, float[] outB,
            KAILlamaWeightMatrix c, float[] outC,
            KAICpuKernelProfile profile) {

        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(vector, "vector");
        validateGroupProjection(a, vector, outA);
        validateGroupProjection(b, vector, outB);
        validateGroupProjection(c, vector, outC);

        // V6.32.0: Q/K/V can share one H2D activation and one CUDA sync.
        if (!KAICudaAttentionGqaRuntime.recoveryTokenActive()
                && KAICudaQ4KRuntime.executeQkvGroup3(a, outA, b, outB, c, outC, vector)) {
            return;
        }

        if (!a.canGroupedDirectCpu(router)
                || !b.canGroupedDirectCpu(router)
                || !c.canGroupedDirectCpu(router)) {
            a.matVecInto(router, vector, outA, profile);
            b.matVecInto(router, vector, outB, profile);
            c.matVecInto(router, vector, outC, profile);
            return;
        }

        a.recordGroupedKernelStats();
        b.recordGroupedKernelStats();
        c.recordGroupedKernelStats();
        long operations = groupOperations3(a, b, c);
        int rowsHint = Math.max(a.rows, Math.max(b.rows, c.rows));
        // V6.32.0: one Q8_K activation is owned by the whole group and can
        // be consumed by both Q4_K and Q6_K kernels.
        final KAIQ8_KActivation sharedQ8 = sharedGroupQ8(vector, a, b, c);
        // V6.32.0 outer boundary: snapshot after shared-Q8 preparation so the
        // measurement isolates the grouped matrix dispatch itself.
        long allocationBoundaryMark = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        KAICpuParallelExecutor.forWorkerGroup(
                rowsHint, operations, 3,
                (workerIndex, workerCount) -> {
                    a.computeGroupedWorkerRange(vector, outA, workerIndex, workerCount, sharedQ8);
                    b.computeGroupedWorkerRange(vector, outB, workerIndex, workerCount, sharedQ8);
                    c.computeGroupedWorkerRange(vector, outC, workerIndex, workerCount, sharedQ8);
                });
        a.maybeFragmentShadow(router, vector, outA);
        b.maybeFragmentShadow(router, vector, outB);
        c.maybeFragmentShadow(router, vector, outC);
        long elapsed = System.nanoTime() - start;
        KAICpuAllocationDiagnostics.recordGroup3Boundary(
                allocationBoundaryMark,
                a.type, a.rows, b.type, b.rows, c.type, c.rows);
        recordGroupedProfile3(profile, elapsed, operations, a, b, c);
    }

    /** V6.32.0 grouped CPU decode dispatch for FFN gate/up. */
    public static void matVecIntoGroup2(
            KAITensorExecutionRouter router,
            float[] vector,
            KAILlamaWeightMatrix a, float[] outA,
            KAILlamaWeightMatrix b, float[] outB,
            KAICpuKernelProfile profile) {

        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(vector, "vector");
        validateGroupProjection(a, vector, outA);
        validateGroupProjection(b, vector, outB);

        // V6.32.0: Gate/Up may share one H2D activation and one CUDA sync.
        // The runtime gate is real-tensor A/B selected; otherwise preserve the
        // established per-matrix CUDA/CPU routing unchanged.
        if (!KAICudaAttentionGqaRuntime.recoveryTokenActive()
                && KAICudaQ4KRuntime.executeGateUpPair(a, outA, b, outB, vector)) {
            return;
        }

        if (!a.canGroupedDirectCpu(router) || !b.canGroupedDirectCpu(router)) {
            a.matVecInto(router, vector, outA, profile);
            b.matVecInto(router, vector, outB, profile);
            return;
        }

        a.recordGroupedKernelStats();
        b.recordGroupedKernelStats();
        long operations = groupOperations2(a, b);
        int rowsHint = Math.max(a.rows, b.rows);
        // V6.32.0: share the same compact Q8_K activation across mixed
        // Q4_K/Q6_K gate/up groups as well.
        final KAIQ8_KActivation sharedQ8 = sharedGroupQ8(vector, a, b);
        long allocationBoundaryMark = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        KAICpuParallelExecutor.forWorkerGroup(
                rowsHint, operations, 2,
                (workerIndex, workerCount) -> {
                    a.computeGroupedWorkerRange(vector, outA, workerIndex, workerCount, sharedQ8);
                    b.computeGroupedWorkerRange(vector, outB, workerIndex, workerCount, sharedQ8);
                });
        a.maybeFragmentShadow(router, vector, outA);
        b.maybeFragmentShadow(router, vector, outB);
        long elapsed = System.nanoTime() - start;
        KAICpuAllocationDiagnostics.recordGroup2Boundary(
                allocationBoundaryMark,
                a.type, a.rows, b.type, b.rows);
        recordGroupedProfile2(profile, elapsed, operations, a, b);
    }

    private void maybeFragmentShadow(
            KAITensorExecutionRouter router,
            float[] vector,
            float[] cpuOutput) {
        if (KAICudaAttentionGqaRuntime.recoveryTokenActive()) return;
        // V6.32.0: grouped Q/K/V and Gate/Up dispatch must preserve the
        // tensor's actual quantization when entering the GPU shadow. V6.32.0
        // only forwarded Q4_K here, so grouped Q6_K projections (notably
        // attn_v in some sampled layers) were silently omitted from ML8.
        if (type == KAITensorType.Q4_K) {
            router.maybeExecuteQ4KFragmentShadow(
                    name, packedView.asReadOnlyBuffer(), rows, cols, vector, cpuOutput);
        } else if (type == KAITensorType.Q6_K) {
            router.maybeExecuteQ6KFragmentShadow(
                    name, packedView.asReadOnlyBuffer(), rows, cols, vector, cpuOutput);
        }
    }

    private static void validateGroupProjection(
            KAILlamaWeightMatrix matrix, float[] vector, float[] output) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(output, "output");
        if (matrix.cols != vector.length) {
            throw new IllegalArgumentException(
                    matrix.name + " input length " + vector.length + " != " + matrix.cols);
        }
        if (matrix.rows != output.length) {
            throw new IllegalArgumentException(
                    matrix.name + " output length " + output.length + " != " + matrix.rows);
        }
    }

    private boolean canGroupedDirectCpu(KAITensorExecutionRouter router) {
        return switch (type) {
            case F32, F16, BF16 ->
                    router.decideF32MatVec(rows, cols).mode() == KAITensorExecutionMode.CPU_FALLBACK;
            case Q4_K ->
                    !KAICudaQ4KRuntime.eligible(this)
                    && !KAIQ4_KCodec.q8DecodeEnabled()
                    && router.decideQ4KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK;
            case Q6_K ->
                    !KAIQ6_KCodec.q8DecodeEnabled()
                    && router.decideQ6KMatVec(rows, cols, name).mode() == KAITensorExecutionMode.CPU_FALLBACK;
            default -> false;
        };
    }

    private void recordGroupedKernelStats() {
        if (type != KAITensorType.Q4_K) return;
        if (KAIQ4_KCodec.fusedDecodeEnabled()) {
            KAIQ4_KCodec.recordFusedProjection(rows);
        } else if (KAIQ4_KCodec.wide64DecodeEnabled()) {
            KAIQ4_KCodec.recordWideProjection(rows, cols);
        }
    }

    private void computeGroupedWorkerRange(
            float[] vector, float[] output, int workerIndex, int workerCount,
            KAIQ8_KActivation sharedQ8) {
        int chunk = (rows + workerCount - 1) / workerCount;
        int from = workerIndex * chunk;
        int to = Math.min(rows, from + chunk);
        if (from >= to) return;

        switch (type) {
            case F32, F16, BF16 -> {
                for (int row = from; row < to; row++) {
                    int base = row * cols;
                    float sum = 0.0f;
                    for (int col = 0; col < cols; col++) {
                        sum += f32[base + col] * vector[col];
                    }
                    output[row] = sum;
                }
            }
            case Q4_K -> {
                ByteBuffer view = packedView;
                if (KAIQ4_KCodec.llamaQ4KX8DecodeEnabled()) {
                    KAIQ4KLlamaX8RepackedMatrix repacked = ensureQ4KLlamaX8Repack();
                    if (repacked != null) {
                        KAIQ8_KActivation q8 = sharedQ8 != null
                                ? sharedQ8 : KAIQ4KLlamaX8VectorKernel.quantizeActivation(vector);
                        // Worker ownership is tile-based so the 8-output kernel never
                        // duplicates a boundary tile inside grouped Q/K/V or gate/up.
                        int tileCount = repacked.tiles();
                        int tileChunk = (tileCount + workerCount - 1) / workerCount;
                        int fromTile = workerIndex * tileChunk;
                        int toTile = Math.min(tileCount, fromTile + tileChunk);
                        if (fromTile < toTile) {
                            KAIQ4KLlamaX8VectorKernel.dotTiles(
                                    repacked, fromTile, toTile, q8, output);
                        }
                    } else {
                        KAIQ4KVectorApiKernel.dotRows(view, from, to, cols, vector, output);
                    }
                } else if (KAIQ4_KCodec.fusedDecodeEnabled()) {
                    KAIQ4_KCodec.dotRowsDecodeFused(view, from, to, cols, vector, output);
                } else if (KAIQ4_KCodec.memorySegmentF32Llama3V4WideByteDecodeEnabled()) {
                    KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ4_KCodec.memorySegmentF32Llama3V3DecodeEnabled()) {
                    KAIQ4KMemorySegmentF32Llama3V3Kernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ4_KCodec.memorySegmentF32Llama3V2DecodeEnabled()) {
                    KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ4_KCodec.memorySegmentF32RowDecodeEnabled()) {
                    KAIQ4KMemorySegmentF32RowKernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : KAIQ4_KCodec.quantizeActivation(vector);
                    KAIQ4KMemorySegmentQ8OneReduceKernel.dotRows(
                            packedSegment, from, to, cols, q8, output);
                } else if (KAIQ4_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : KAIQ4_KCodec.quantizeActivation(vector);
                    KAIQ4KVectorQ8OneReduceKernel.dotRows(view, from, to, cols, q8, output);
                } else if (KAIQ4_KCodec.vectorQ8DecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : KAIQ4_KCodec.quantizeActivation(vector);
                    KAIQ4KVectorQ8NativeKernel.dotRows(view, from, to, cols, q8, output);
                } else if (KAIQ4_KCodec.repack8x8DecodeEnabled()) {
                    KAIQ4K8x8RepackedMatrix repacked = ensureQ4KRepack8x8();
                    if (repacked != null) {
                        KAIQ8_KActivation q8 = sharedQ8 != null
                                ? sharedQ8 : KAIQ4K8x8VectorKernel.quantizeActivation(vector);
                        if (KAIQ4_KCodec.lowRegRepackDecodeEnabled()) {
                            KAIQ4K8x8DirectPairLowRegKernel.dotRows(repacked, from, to, q8, output);
                        } else if (KAIQ4_KCodec.directPairRepackDecodeEnabled()) {
                            KAIQ4K8x8DirectPairKernel.dotRows(repacked, from, to, q8, output);
                        } else {
                            KAIQ4K8x8VectorKernel.dotRows(repacked, from, to, q8, output);
                        }
                    } else {
                        KAIQ4KVectorApiKernel.dotRows(view, from, to, cols, vector, output);
                    }
                } else if (KAIQ4_KCodec.vectorApiDecodeEnabled()) {
                    KAIQ4KVectorApiKernel.dotRows(view, from, to, cols, vector, output);
                } else {
                    for (int row = from; row < to; row++) {
                        output[row] = KAIQ4_KCodec.dotRowDecode(view, row, cols, vector);
                    }
                }
            }
            case Q6_K -> {
                ByteBuffer view = packedView;
                if (KAIQ6_KCodec.memorySegmentF32RowV6213RecoveryDecodeEnabled()) {
                    KAIQ6KMemorySegmentF32RowV6213Kernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ6_KCodec.memorySegmentF32RowDecodeEnabled()) {
                    KAIQ6KMemorySegmentF32RowKernel.dotRows(
                            packedSegment, from, to, cols, vector, output);
                } else if (KAIQ6_KCodec.memorySegmentQ8B8873DecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : quantizeQ6Owned(vector);
                    KAIQ6KMemorySegmentQ8B8873Kernel.dotRows(
                            packedSegment, from, to, cols, q8, output);
                } else if (KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : quantizeQ6Owned(vector);
                    KAIQ6KMemorySegmentQ8OneReduceKernel.dotRows(
                            packedSegment, from, to, cols, q8, output);
                } else if (KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                    // V6.32.0: never call dotRowDecode() here: in V6.32.0
                    // that re-quantized the activation once per Q6 row. The
                    // group-owned activation is immutable during this dispatch
                    // and is safe for all persistent workers.
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : quantizeQ6Owned(vector);
                    KAIQ6KVectorQ8OneReduceKernel.dotRows(
                            view, from, to, cols, q8, output);
                } else if (KAIQ6_KCodec.q8DecodeEnabled()) {
                    KAIQ8_KActivation q8 = sharedQ8 != null
                            ? sharedQ8 : quantizeQ6Owned(vector);
                    for (int row = from; row < to; row++) {
                        output[row] = KAIQ6_KCodec.dotRowQ8(view, row, cols, q8);
                    }
                } else {
                    for (int row = from; row < to; row++) {
                        output[row] = KAIQ6_KCodec.dotRowDecode(view, row, cols, vector);
                    }
                }
            }
            default -> throw new IllegalStateException(
                    "Unsupported grouped CPU matrix type: " + type);
        }
    }

    private static KAIQ8_KActivation quantizeQ6Owned(float[] vector) {
        KAIQ8_KActivation q8 = KAIQ6_KCodec.quantizeActivation(vector);
        Q6_Q8_OWNED_QUANTIZATIONS.incrementAndGet();
        return q8;
    }

    private static boolean q4NeedsSharedQ8(KAILlamaWeightMatrix m) {
        return m.type == KAITensorType.Q4_K
                && (KAIQ4_KCodec.repack8x8DecodeEnabled()
                    || KAIQ4_KCodec.llamaQ4KX8DecodeEnabled()
                    || KAIQ4_KCodec.anyVectorQ8DecodeEnabled());
    }

    private static boolean q6NeedsSharedQ8(KAILlamaWeightMatrix m) {
        return m.type == KAITensorType.Q6_K
                && (KAIQ6_KCodec.memorySegmentQ8B8873DecodeEnabled()
                    || KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()
                    || KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()
                    || KAIQ6_KCodec.q8DecodeEnabled());
    }

    /** V6.32.0 group-owned Q8_K activation, 2-projection form. */
    private static KAIQ8_KActivation sharedGroupQ8(
            float[] vector, KAILlamaWeightMatrix a, KAILlamaWeightMatrix b) {
        boolean q4 = q4NeedsSharedQ8(a) || q4NeedsSharedQ8(b);
        int q6Uses = (q6NeedsSharedQ8(a) ? 1 : 0) + (q6NeedsSharedQ8(b) ? 1 : 0);
        long q6Rows = (q6NeedsSharedQ8(a) ? a.rows : 0L)
                + (q6NeedsSharedQ8(b) ? b.rows : 0L);
        KAIQ8_KActivation q8 = quantizeGroupQ8(vector, q4, q6Uses > 0);
        recordQ6GroupSharing(q4, q6Uses, q6Rows, q8 != null);
        return q8;
    }

    /** V6.32.0 group-owned Q8_K activation, Q/K/V form. */
    private static KAIQ8_KActivation sharedGroupQ8(
            float[] vector, KAILlamaWeightMatrix a, KAILlamaWeightMatrix b,
            KAILlamaWeightMatrix c) {
        boolean q4 = q4NeedsSharedQ8(a) || q4NeedsSharedQ8(b) || q4NeedsSharedQ8(c);
        int q6Uses = (q6NeedsSharedQ8(a) ? 1 : 0)
                + (q6NeedsSharedQ8(b) ? 1 : 0)
                + (q6NeedsSharedQ8(c) ? 1 : 0);
        long q6Rows = (q6NeedsSharedQ8(a) ? a.rows : 0L)
                + (q6NeedsSharedQ8(b) ? b.rows : 0L)
                + (q6NeedsSharedQ8(c) ? c.rows : 0L);
        KAIQ8_KActivation q8 = quantizeGroupQ8(vector, q4, q6Uses > 0);
        recordQ6GroupSharing(q4, q6Uses, q6Rows, q8 != null);
        return q8;
    }

    private static KAIQ8_KActivation quantizeGroupQ8(
            float[] vector, boolean q4Needs, boolean q6Needs) {
        if (q4Needs) {
            return KAIQ4_KCodec.repack8x8DecodeEnabled()
                    ? KAIQ4K8x8VectorKernel.quantizeActivation(vector)
                    : KAIQ4_KCodec.quantizeActivation(vector);
        }
        if (q6Needs) return quantizeQ6Owned(vector);
        return null;
    }

    private static void recordQ6GroupSharing(
            boolean crossTypeQ4Provider, int q6Uses, long legacyRowQuantizations,
            boolean sharedAvailable) {
        if (!sharedAvailable || q6Uses <= 0) return;
        Q6_Q8_SHARED_GROUPS.incrementAndGet();
        Q6_Q8_SHARED_USES.addAndGet(q6Uses);
        if (crossTypeQ4Provider) Q6_Q8_CROSS_TYPE_SHARED_GROUPS.incrementAndGet();
        // V6.32.0 quantized once per Q6 row in grouped dispatch. If Q6 owns
        // this V6.32.0 group activation, one quantization remains; if Q4 owns
        // it, Q6 performs zero additional quantizations.
        long remainingQ6Quantizations = crossTypeQ4Provider ? 0L : 1L;
        Q6_Q8_AVOIDED_QUANTIZATIONS.addAndGet(
                Math.max(0L, legacyRowQuantizations - remainingQ6Quantizations));
    }

    private static long projectionOperations(KAILlamaWeightMatrix matrix) {
        return Math.multiplyExact((long) matrix.rows, matrix.cols);
    }

    private static long groupOperations2(
            KAILlamaWeightMatrix a, KAILlamaWeightMatrix b) {
        return Math.addExact(projectionOperations(a), projectionOperations(b));
    }

    private static long groupOperations3(
            KAILlamaWeightMatrix a,
            KAILlamaWeightMatrix b,
            KAILlamaWeightMatrix c) {
        return Math.addExact(groupOperations2(a, b), projectionOperations(c));
    }

    /**
     * A grouped dispatch has one wall-clock interval, so individual logical
     * projection latency is apportioned by rows*cols. Calls/rows/elements and
     * type/role cross-tabs remain exact; only the per-role time split is an
     * operation-weighted estimate. The sum remains exactly the group wall time.
     */
    private static void recordGroupedProfile2(
            KAICpuKernelProfile profile,
            long elapsed,
            long totalOperations,
            KAILlamaWeightMatrix a,
            KAILlamaWeightMatrix b) {
        if (profile == null) return;
        long shareA = proportionalShare(elapsed, projectionOperations(a), totalOperations);
        profile.record(a.type, a.name, a.rows, a.cols, shareA);
        profile.record(b.type, b.name, b.rows, b.cols, elapsed - shareA);
    }

    private static void recordGroupedProfile3(
            KAICpuKernelProfile profile,
            long elapsed,
            long totalOperations,
            KAILlamaWeightMatrix a,
            KAILlamaWeightMatrix b,
            KAILlamaWeightMatrix c) {
        if (profile == null) return;
        long shareA = proportionalShare(elapsed, projectionOperations(a), totalOperations);
        long remaining = elapsed - shareA;
        long remainingOps = totalOperations - projectionOperations(a);
        long shareB = proportionalShare(remaining, projectionOperations(b), remainingOps);
        profile.record(a.type, a.name, a.rows, a.cols, shareA);
        profile.record(b.type, b.name, b.rows, b.cols, shareB);
        profile.record(c.type, c.name, c.rows, c.cols, remaining - shareB);
    }

    private static long proportionalShare(long nanos, long operations, long totalOperations) {
        if (nanos <= 0L || operations <= 0L || totalOperations <= 0L) return 0L;
        long share = (long) ((double) nanos * (double) operations / (double) totalOperations);
        return Math.max(0L, Math.min(nanos, share));
    }




    /** V6.32.0 diagnostics for the Q4_K x Q8_K packed decode path. */
    public static void resetQ4KDecodeKernelStats() {
        KAIQ4_KCodec.resetQ8Stats();
    }

    public static Q4KDecodeKernelStats q4KDecodeKernelStats() {
        KAIQ4_KCodec.Stats stats = KAIQ4_KCodec.stats();
        return new Q4KDecodeKernelStats(
                stats.q8Enabled(), stats.quantizeCalls(), stats.quantizeNanos(),
                stats.fusedEnabled(), stats.fusedWidth(),
                stats.fusedProjections(), stats.fusedRows(),
                stats.wide64Enabled(), stats.wideProjections(), stats.wideRows(),
                stats.wideLoads(), stats.widePackedBytes());
    }

    /** V6.32.0 diagnostics for the llama.cpp-style Q6_K x Q8_K decode path. */
    public static void resetQ6KDecodeKernelStats() {
        KAIQ6_KCodec.resetStats();
        Q6_Q8_OWNED_QUANTIZATIONS.set(0L);
        Q6_Q8_SHARED_GROUPS.set(0L);
        Q6_Q8_CROSS_TYPE_SHARED_GROUPS.set(0L);
        Q6_Q8_SHARED_USES.set(0L);
        Q6_Q8_AVOIDED_QUANTIZATIONS.set(0L);
    }

    public static Q6KDecodeKernelStats q6KDecodeKernelStats() {
        KAIQ6_KCodec.Stats stats = KAIQ6_KCodec.stats();
        boolean vectorResolved = KAIQ4KVectorApiKernel.moduleResolved();
        return new Q6KDecodeKernelStats(
                stats.q8Enabled(), stats.quantizeCalls(), stats.quantizeNanos(),
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.rowCalls() : 0L,
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.q6VectorLoads() : 0L,
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.q8VectorLoads() : 0L,
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.integerProducts() : 0L,
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.scaledVectorAccumulations() : 0L,
                vectorResolved ? KAIQ6KVectorQ8OneReduceKernel.horizontalReductions() : 0L,
                Q6_Q8_OWNED_QUANTIZATIONS.get(),
                Q6_Q8_SHARED_GROUPS.get(),
                Q6_Q8_CROSS_TYPE_SHARED_GROUPS.get(),
                Q6_Q8_SHARED_USES.get(),
                Q6_Q8_AVOIDED_QUANTIZATIONS.get(),
                stats.quantizeCalls() == Q6_Q8_OWNED_QUANTIZATIONS.get());
    }

    public static String q6KDecodeKernelMode() {
        return KAIQ6_KCodec.decodeKernelMode();
    }

    public static String q6KRequestedDecodeMode() { return KAIQ6_KCodec.requestedDecodeMode(); }
    public static boolean q6KVectorQ8OneReduceCandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ6KVectorQ8OneReduceKernel.available();
    }
    public static String q6KVectorQ8OneReduceCandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ6KVectorQ8OneReduceKernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }

    // V6.32.0 Java-friendly MemorySegment Q6_K x F32 row-wide FloatVector challenger.
    public static boolean q6KMemorySegmentF32RowCandidateAvailable() {
        return KAIQ6KMemorySegmentF32RowKernel.available();
    }
    public static String q6KMemorySegmentF32RowCandidateStatus() {
        return KAIQ6KMemorySegmentF32RowKernel.status();
    }
    public static long q6KMemorySegmentF32RowCalls() { return KAIQ6KMemorySegmentF32RowKernel.rowCalls(); }
    public static long q6KMemorySegmentF32RowPackedLoads() { return KAIQ6KMemorySegmentF32RowKernel.packedVectorLoads(); }
    public static long q6KMemorySegmentF32RowF32Loads() { return KAIQ6KMemorySegmentF32RowKernel.f32VectorLoads(); }
    public static long q6KMemorySegmentF32RowFmaChains() { return KAIQ6KMemorySegmentF32RowKernel.fmaChains(); }
    public static long q6KMemorySegmentF32RowHorizontalReductions() { return KAIQ6KMemorySegmentF32RowKernel.horizontalReductions(); }

    // V6.32.0 isolated recovery instance of the exact V6.32.0 Q6/F32 source.
    public static boolean q6KMemorySegmentF32RowV6213RecoveryCandidateAvailable() { return KAIQ6KMemorySegmentF32RowV6213Kernel.available(); }
    public static String q6KMemorySegmentF32RowV6213RecoveryCandidateStatus() { return KAIQ6KMemorySegmentF32RowV6213Kernel.status(); }
    public static long q6KMemorySegmentF32RowV6213RecoveryCalls() { return KAIQ6KMemorySegmentF32RowV6213Kernel.rowCalls(); }
    public static long q6KMemorySegmentF32RowV6213RecoveryPackedLoads() { return KAIQ6KMemorySegmentF32RowV6213Kernel.packedVectorLoads(); }
    public static long q6KMemorySegmentF32RowV6213RecoveryF32Loads() { return KAIQ6KMemorySegmentF32RowV6213Kernel.f32VectorLoads(); }
    public static long q6KMemorySegmentF32RowV6213RecoveryFmaChains() { return KAIQ6KMemorySegmentF32RowV6213Kernel.fmaChains(); }
    public static long q6KMemorySegmentF32RowV6213RecoveryHorizontalReductions() { return KAIQ6KMemorySegmentF32RowV6213Kernel.horizontalReductions(); }

    // V6.32.0 Java-25 MemorySegment Q6_K x Q8_K one-reduction diagnostics.
    public static boolean q6KMemorySegmentQ8OneReduceCandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ6KMemorySegmentQ8OneReduceKernel.available();
    }
    public static String q6KMemorySegmentQ8OneReduceCandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ6KMemorySegmentQ8OneReduceKernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }
    public static long q6KMemorySegmentQ8OneReduceRowCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.rowCalls() : 0L; }
    public static long q6KMemorySegmentQ8OneReduceQ6VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.q6SegmentVectorLoads() : 0L; }
    public static long q6KMemorySegmentQ8OneReduceQ8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.q8SegmentVectorLoads() : 0L; }
    public static long q6KMemorySegmentQ8OneReduceIntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.integerProducts() : 0L; }
    public static long q6KMemorySegmentQ8OneReduceScaledVectorAccumulations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.scaledVectorAccumulations() : 0L; }
    public static long q6KMemorySegmentQ8OneReduceHorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8OneReduceKernel.horizontalReductions() : 0L; }

    // V6.32.0 llama.cpp-b8873-style Q6 zero-point correction diagnostics.
    public static boolean q6KMemorySegmentQ8B8873CandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ6KMemorySegmentQ8B8873Kernel.available();
    }
    public static String q6KMemorySegmentQ8B8873CandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ6KMemorySegmentQ8B8873Kernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }
    public static long q6KMemorySegmentQ8B8873RowCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.rowCalls() : 0L; }
    public static long q6KMemorySegmentQ8B8873Q6VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.q6SegmentVectorLoads() : 0L; }
    public static long q6KMemorySegmentQ8B8873Q8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.q8SegmentVectorLoads() : 0L; }
    public static long q6KMemorySegmentQ8B8873IntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.integerProducts() : 0L; }
    public static long q6KMemorySegmentQ8B8873ScaledVectorAccumulations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.scaledVectorAccumulations() : 0L; }
    public static long q6KMemorySegmentQ8B8873HorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KMemorySegmentQ8B8873Kernel.horizontalReductions() : 0L; }

    public static String q4KDecodeKernelMode() {
        return KAIQ4_KCodec.decodeKernelMode();
    }

    /** V6.32.0 diagnostic: AUTO plus portable/Vector/Q8/1RED/repack modes. */
    public static String q4KRequestedDecodeMode() {
        return KAIQ4_KCodec.requestedDecodeMode();
    }

    /**
     * V6.32.0 uses standard Java Math.fma plus independent accumulation
     * lanes (2ACC or 4ACC depending on the selected Q4_K kernel). HotSpot can lower Math.fma to the CPU FMA intrinsic while the
     * unrolled loops expose instruction-level parallelism without requiring
     * jdk.incubator.vector or any native dependency.
     */
    public static String kQuantVectorizationMode() {
        if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()
                && KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
            return "JAVA25_MEMORYSEGMENT_VECTOR_Q4_Q6_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()
                && KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
            return "JAVA25_MEMORYSEGMENT_Q4_VECTOR_Q6_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
            return "JAVA25_MEMORYSEGMENT_VECTOR_Q4_K_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ4_KCodec.vectorQ8OneReduceDecodeEnabled()
                && KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_Q4_Q6_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ4_KCodec.vectorQ8OneReduceDecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_Q4_K_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ4_KCodec.vectorQ8DecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_Q4_K_PACKED_NATIVE_Q8_K_INT_AVX2";
        }
        if (KAIQ4_KCodec.repack8x8DecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_Q4_K_REPACK_8X8_Q8_K_INT";
        }
        if (KAIQ4_KCodec.vectorApiDecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_F32_FMA";
        }
        if (KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
            return "JAVA25_MEMORYSEGMENT_VECTOR_Q6_K_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        if (KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
            return "JDK_INCUBATOR_VECTOR_Q6_K_PACKED_NATIVE_Q8_K_INT_AVX2_1RED";
        }
        return (KAIQ4_KCodec.fmaIlpDecodeEnabled() || KAIQ6_KCodec.fmaIlpDecodeEnabled())
                ? "HOTSPOT_C2_FMA_ILP_UNROLLED"
                : "PACKED_SCALAR";
    }

    public static int minimumPhoenixHostJava() {
        return KAIQ4KVectorApiKernel.MINIMUM_PHOENIX_HOST_JAVA;
    }

    public static int phoenixHostJavaFeature() {
        return KAIQ4KVectorApiKernel.hostJavaFeature();
    }

    public static boolean phoenixHostJavaSupported() {
        return KAIQ4KVectorApiKernel.hostJavaSupported();
    }

    public static boolean incubatorVectorModuleResolved() {
        return KAIQ4KVectorApiKernel.moduleResolved();
    }

    public static boolean q4KVectorApiCandidateAvailable() {
        return KAIQ4KVectorApiKernel.available();
    }

    public static String q4KVectorApiCandidateStatus() {
        return KAIQ4KVectorApiKernel.status();
    }

    public static int q4KVectorApiLanes() { return KAIQ4KVectorApiKernel.lanes(); }
    public static int q4KVectorApiBits() { return KAIQ4KVectorApiKernel.vectorBits(); }
    public static long q4KVectorApiRowCalls() { return KAIQ4KVectorApiKernel.rowCalls(); }
    public static long q4KVectorApiChunks() { return KAIQ4KVectorApiKernel.vectorChunks(); }
    public static long q4KVectorApiPackedLongLoads() { return KAIQ4KVectorApiKernel.packedLongLoads(); }
    public static long q4KVectorApiHorizontalReductions() { return KAIQ4KVectorApiKernel.horizontalReductions(); }
    public static String q4KVectorApiRequiredVmArg() { return KAIQ4KVectorApiKernel.REQUIRED_VM_ARG; }

    // V6.32.0 packed-native Q4_K x Q8_K AVX2 diagnostics.
    public static boolean q4KVectorQ8CandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KVectorQ8NativeKernel.available();
    }
    public static String q4KVectorQ8CandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ4KVectorQ8NativeKernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }
    public static long q4KVectorQ8RowCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.rowCalls() : 0L; }
    public static long q4KVectorQ8Q4LongLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.q4LongLoads() : 0L; }
    public static long q4KVectorQ8Q4VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.q4VectorLoads() : 0L; }
    public static long q4KVectorQ8Q8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.q8VectorLoads() : 0L; }
    public static long q4KVectorQ8IntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.integerProducts() : 0L; }
    public static long q4KVectorQ8HorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8NativeKernel.horizontalReductions() : 0L; }

    // V6.32.0 packed-native Q4_K x Q8_K one-reduction diagnostics.
    public static boolean q4KVectorQ8OneReduceCandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KVectorQ8OneReduceKernel.available();
    }
    public static String q4KVectorQ8OneReduceCandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ4KVectorQ8OneReduceKernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }
    public static long q4KVectorQ8OneReduceRowCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.rowCalls() : 0L; }
    public static long q4KVectorQ8OneReduceQ4LongLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.q4LongLoads() : 0L; }
    public static long q4KVectorQ8OneReduceQ4VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.q4VectorLoads() : 0L; }
    public static long q4KVectorQ8OneReduceQ8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.q8VectorLoads() : 0L; }
    public static long q4KVectorQ8OneReduceIntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.integerProducts() : 0L; }
    public static long q4KVectorQ8OneReduceScaledVectorAccumulations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.scaledVectorAccumulations() : 0L; }
    public static long q4KVectorQ8OneReduceHorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KVectorQ8OneReduceKernel.horizontalReductions() : 0L; }

    // V6.32.0 Java-friendly MemorySegment Q4_K x F32 row-wide FloatVector challenger.
    public static boolean q4KMemorySegmentF32RowCandidateAvailable() {
        return KAIQ4KMemorySegmentF32RowKernel.available();
    }
    public static String q4KMemorySegmentF32RowCandidateStatus() {
        return KAIQ4KMemorySegmentF32RowKernel.status();
    }
    public static long q4KMemorySegmentF32RowCalls() { return KAIQ4KMemorySegmentF32RowKernel.rowCalls(); }
    public static long q4KMemorySegmentF32RowPackedLoads() { return KAIQ4KMemorySegmentF32RowKernel.packedVectorLoads(); }
    public static long q4KMemorySegmentF32RowF32Loads() { return KAIQ4KMemorySegmentF32RowKernel.f32VectorLoads(); }
    public static long q4KMemorySegmentF32RowFmaChains() { return KAIQ4KMemorySegmentF32RowKernel.fmaChains(); }
    public static long q4KMemorySegmentF32RowHorizontalReductions() { return KAIQ4KMemorySegmentF32RowKernel.horizontalReductions(); }

    // V6.32.0 flattened llama3.java-style Q4_K x F32 row challenger.
    public static boolean q4KMemorySegmentF32Llama3V2CandidateAvailable() {
        return KAIQ4KMemorySegmentF32Llama3V2Kernel.available();
    }
    public static String q4KMemorySegmentF32Llama3V2CandidateStatus() {
        return KAIQ4KMemorySegmentF32Llama3V2Kernel.status();
    }
    public static long q4KMemorySegmentF32Llama3V2Calls() { return KAIQ4KMemorySegmentF32Llama3V2Kernel.rowCalls(); }
    public static long q4KMemorySegmentF32Llama3V2PackedLoads() { return KAIQ4KMemorySegmentF32Llama3V2Kernel.packedVectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V2F32Loads() { return KAIQ4KMemorySegmentF32Llama3V2Kernel.f32VectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V2FmaChains() { return KAIQ4KMemorySegmentF32Llama3V2Kernel.fmaChains(); }
    public static long q4KMemorySegmentF32Llama3V2HorizontalReductions() { return KAIQ4KMemorySegmentF32Llama3V2Kernel.horizontalReductions(); }

    // V6.32.0 llama3.java-faithful Q4_K x F32 castShape+broadcast challenger.
    public static boolean q4KMemorySegmentF32Llama3V3CandidateAvailable() {
        return KAIQ4KMemorySegmentF32Llama3V3Kernel.available();
    }
    public static String q4KMemorySegmentF32Llama3V3CandidateStatus() {
        return KAIQ4KMemorySegmentF32Llama3V3Kernel.status();
    }
    public static long q4KMemorySegmentF32Llama3V3Calls() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.rowCalls(); }
    public static long q4KMemorySegmentF32Llama3V3PackedLoads() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.packedVectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V3F32Loads() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.f32VectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V3FmaChains() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.fmaChains(); }
    public static long q4KMemorySegmentF32Llama3V3BroadcastVectors() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.broadcastVectors(); }
    public static long q4KMemorySegmentF32Llama3V3HorizontalReductions() { return KAIQ4KMemorySegmentF32Llama3V3Kernel.horizontalReductions(); }

    // V6.32.0 V2-math ByteVector256 packed-load challenger.
    public static boolean q4KMemorySegmentF32Llama3V4WideByteCandidateAvailable() {
        return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available();
    }
    public static String q4KMemorySegmentF32Llama3V4WideByteCandidateStatus() {
        return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.status();
    }
    public static long q4KMemorySegmentF32Llama3V4WideByteCalls() { return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.rowCalls(); }
    public static long q4KMemorySegmentF32Llama3V4WideBytePackedLoads() { return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.packedVectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V4WideByteF32Loads() { return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.f32VectorLoads(); }
    public static long q4KMemorySegmentF32Llama3V4WideByteFmaChains() { return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.fmaChains(); }
    public static long q4KMemorySegmentF32Llama3V4WideByteHorizontalReductions() { return KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.horizontalReductions(); }

    // V6.32.0 Java-25 MemorySegment Q4_K x Q8_K one-reduction diagnostics.
    public static boolean q4KMemorySegmentQ8OneReduceCandidateAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KMemorySegmentQ8OneReduceKernel.available();
    }
    public static String q4KMemorySegmentQ8OneReduceCandidateStatus() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ4KMemorySegmentQ8OneReduceKernel.status() : "VECTOR_MODULE_UNRESOLVED";
    }
    public static long q4KMemorySegmentQ8OneReduceRowCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.rowCalls() : 0L; }
    public static long q4KMemorySegmentQ8OneReduceQ4VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KMemorySegmentQ8OneReduceQ8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.q8SegmentVectorLoads() : 0L; }
    public static long q4KMemorySegmentQ8OneReduceIntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.integerProducts() : 0L; }
    public static long q4KMemorySegmentQ8OneReduceScaledVectorAccumulations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.scaledVectorAccumulations() : 0L; }
    public static long q4KMemorySegmentQ8OneReduceHorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KMemorySegmentQ8OneReduceKernel.horizontalReductions() : 0L; }

    // V6.32.0 blocked Q4_K prompt MATMUL diagnostics.
    public static boolean q4KPrefillMatmulAvailable() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchMatmulVectorKernel.available();
    }
    public static boolean q4KPrefillMatmulEnabled() {
        return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchMatmulVectorKernel.enabled();
    }
    public static String q4KPrefillMatmulRequested() {
        return System.getProperty("kai.cpu.prefill.q4.matmul", "auto").trim().toUpperCase(java.util.Locale.ROOT);
    }
    public static String q4KPrefillMatmulMode() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                ? KAIQ4KBatchMatmulVectorKernel.modeName()
                : "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR_VECTOR_MODULE_UNRESOLVED";
    }
    public static long q4KPrefillMatmulInvocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.invocations() : 0L; }
    public static long q4KPrefillMatmulRows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.rows() : 0L; }
    public static long q4KPrefillMatmulTokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.tokenPanels() : 0L; }
    public static long q4KPrefillMatmulWeightDecodes() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.weightDecodes() : 0L; }
    public static long q4KPrefillMatmulVectorFmas() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.vectorFmas() : 0L; }
    public static long q4KPrefillMatmulQ4SegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KPrefillMatmulMetaSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.metaSegmentVectorLoads() : 0L; }
    public static double q4KPrefillMatmulWorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchMatmulVectorKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 N16 + vector-unpack/reuse Q4_K prompt diagnostics.
    public static boolean q4KPrefillVectorUnpackAvailable() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchVectorUnpackReuseKernel.available(); }
    public static String q4KPrefillVectorUnpackStatus() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.status() : "VECTOR_MODULE_UNRESOLVED"; }
    public static long q4KPrefillVectorUnpackInvocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.invocations() : 0L; }
    public static long q4KPrefillVectorUnpackRows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.rows() : 0L; }
    public static long q4KPrefillVectorUnpackTokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.tokenPanels() : 0L; }
    public static long q4KPrefillVectorUnpackQ4SegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KPrefillVectorUnpackMetaSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.metaSegmentVectorLoads() : 0L; }
    public static long q4KPrefillVectorUnpackWeightVectorDecodes() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.weightVectorDecodes() : 0L; }
    public static long q4KPrefillVectorUnpackWeightScalarReuses() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.weightScalarReuses() : 0L; }
    public static long q4KPrefillVectorUnpackVectorFmas() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.vectorFmas() : 0L; }
    public static double q4KPrefillVectorUnpackWorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchVectorUnpackReuseKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 Q4_K x Q8_K batch-9 packed one-reduction prefill diagnostics.
    public static boolean q4KPrefillQ8K9Available() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchQ8K9OneReduceKernel.available(); }
    public static String q4KPrefillQ8K9Status() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.status() : "VECTOR_MODULE_UNRESOLVED"; }
    public static long q4KPrefillQ8K9PrepareCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.prepareCalls() : 0L; }
    public static long q4KPrefillQ8K9ActivationQuantizations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.activationQuantizations() : 0L; }
    public static double q4KPrefillQ8K9QuantizeMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.quantizeNanos() / 1_000_000.0 : 0.0; }
    public static long q4KPrefillQ8K9Invocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.invocations() : 0L; }
    public static long q4KPrefillQ8K9Rows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.rows() : 0L; }
    public static long q4KPrefillQ8K9TokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.tokenPanels() : 0L; }
    public static long q4KPrefillQ8K9Q4VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KPrefillQ8K9Q8VectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.q8SegmentVectorLoads() : 0L; }
    public static long q4KPrefillQ8K9IntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.integerProducts() : 0L; }
    public static long q4KPrefillQ8K9ScaledVectorAccumulations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.scaledVectorAccumulations() : 0L; }
    public static long q4KPrefillQ8K9HorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.horizontalReductions() : 0L; }
    public static double q4KPrefillQ8K9WorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchQ8K9OneReduceKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 hybrid feature-K9 + weight-vector reuse diagnostics.
    public static boolean q4KPrefillHybridK9Available() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchFeatureK9ReuseKernel.available(); }
    public static String q4KPrefillHybridK9Status() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.status() : "VECTOR_MODULE_UNRESOLVED"; }
    public static long q4KPrefillHybridK9Invocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.invocations() : 0L; }
    public static long q4KPrefillHybridK9Rows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.rows() : 0L; }
    public static long q4KPrefillHybridK9TokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.tokenPanels() : 0L; }
    public static long q4KPrefillHybridK9Q4SegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KPrefillHybridK9MetaSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.metaSegmentVectorLoads() : 0L; }
    public static long q4KPrefillHybridK9WeightVectorDecodes() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.weightVectorDecodes() : 0L; }
    public static long q4KPrefillHybridK9InputVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.inputVectorLoads() : 0L; }
    public static long q4KPrefillHybridK9WeightVectorTokenReuses() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.weightVectorTokenReuses() : 0L; }
    public static long q4KPrefillHybridK9WeightScalarReuses() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.weightScalarReuses() : 0L; }
    public static long q4KPrefillHybridK9VectorFmas() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.vectorFmas() : 0L; }
    public static long q4KPrefillHybridK9HorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.horizontalReductions() : 0L; }
    public static double q4KPrefillHybridK9WorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureK9ReuseKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 Q6_K feature-K9 + weight-vector reuse diagnostics.
    public static boolean q6KPrefillHybridK9Available() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ6KBatchFeatureK9ReuseKernel.available(); }
    public static String q6KPrefillHybridK9Status() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.status() : "VECTOR_MODULE_UNRESOLVED"; }
    public static String q6KPrefillMode() { return KAIQ6KBatchFeatureK9ReuseKernel.selectedMode(); }
    public static String q6KPrefillRequested() { return KAIQ6KBatchFeatureK9ReuseKernel.requestedMode(); }
    public static boolean q6KPrefillHybridK9Enabled() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ6KBatchFeatureK9ReuseKernel.enabled(); }
    public static long q6KPrefillHybridK9Invocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.invocations() : 0L; }
    public static long q6KPrefillHybridK9Rows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.rows() : 0L; }
    public static long q6KPrefillHybridK9TokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.tokenPanels() : 0L; }
    public static long q6KPrefillHybridK9QlSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.qlSegmentVectorLoads() : 0L; }
    public static long q6KPrefillHybridK9QhSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.qhSegmentVectorLoads() : 0L; }
    public static long q6KPrefillHybridK9ScaleSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.scaleSegmentVectorLoads() : 0L; }
    public static long q6KPrefillHybridK9WeightVectorDecodes() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.weightVectorDecodes() : 0L; }
    public static long q6KPrefillHybridK9WeightVectorTokenReuses() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.weightVectorTokenReuses() : 0L; }
    public static long q6KPrefillHybridK9WeightScalarReuses() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.weightScalarReuses() : 0L; }
    public static long q6KPrefillHybridK9InputVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.inputVectorLoads() : 0L; }
    public static long q6KPrefillHybridK9VectorFmas() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.vectorFmas() : 0L; }
    public static long q6KPrefillHybridK9HorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.horizontalReductions() : 0L; }
    public static double q6KPrefillHybridK9WorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ6KBatchFeatureK9ReuseKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 feature/K-lane Q4_K prompt diagnostics (probe/explicit only in V6.32.0+).
    public static boolean q4KPrefillFeatureAvailable() { return KAIQ4KVectorApiKernel.moduleResolved() && KAIQ4KBatchFeatureVectorKernel.available(); }
    public static String q4KPrefillFeatureStatus() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.status() : "VECTOR_MODULE_UNRESOLVED"; }
    public static long q4KPrefillFeatureInvocations() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.invocations() : 0L; }
    public static long q4KPrefillFeatureRows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.rows() : 0L; }
    public static long q4KPrefillFeatureTokenPanels() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.tokenPanels() : 0L; }
    public static long q4KPrefillFeatureQ4SegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.q4SegmentVectorLoads() : 0L; }
    public static long q4KPrefillFeatureMetaSegmentVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.metaSegmentVectorLoads() : 0L; }
    public static long q4KPrefillFeatureWeightVectorDecodes() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.weightVectorDecodes() : 0L; }
    public static long q4KPrefillFeatureInputVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.inputVectorLoads() : 0L; }
    public static long q4KPrefillFeatureVectorFmas() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.vectorFmas() : 0L; }
    public static long q4KPrefillFeatureHorizontalReductions() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.horizontalReductions() : 0L; }
    public static double q4KPrefillFeatureWorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KBatchFeatureVectorKernel.workerNanos() / 1_000_000.0 : 0.0; }

    // V6.32.0 llama.cpp-style Q4_Kx8 diagnostics.
    public static boolean q4KLlamaX8Enabled() { return KAIQ4KLlamaX8RepackedMatrix.enabled(); }
    public static boolean q4KLlamaX8CandidateAvailable() { return KAIQ4KLlamaX8VectorKernel.available(); }
    public static long q4KLlamaX8Matrices() { return KAIQ4KLlamaX8RepackedMatrix.matrixCount(); }
    public static long q4KLlamaX8DirectBytes() { return KAIQ4KLlamaX8RepackedMatrix.directBytes(); }
    public static long q4KLlamaX8HeapBytes() { return KAIQ4KLlamaX8RepackedMatrix.heapBytes(); }
    public static double q4KLlamaX8BuildMillis() { return KAIQ4KLlamaX8RepackedMatrix.buildNanos() / 1_000_000.0; }
    public static long q4KLlamaX8Skipped() { return KAIQ4KLlamaX8RepackedMatrix.skippedCount(); }
    public static long q4KLlamaX8Failed() { return KAIQ4KLlamaX8RepackedMatrix.failedCount(); }
    public static long q4KLlamaX8TileCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.tileCalls() : 0L; }
    public static long q4KLlamaX8Rows() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.rows() : 0L; }
    public static long q4KLlamaX8QLongLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.qLongLoads() : 0L; }
    public static long q4KLlamaX8QVectorLoads() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.qVectorLoads() : 0L; }
    public static long q4KLlamaX8IntegerProducts() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.integerProducts() : 0L; }
    public static long q4KLlamaX8VectorAccums() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.outputVectorAccumulations() : 0L; }
    public static long q4KLlamaX8WorkerCalls() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.workerCalls() : 0L; }
    public static double q4KLlamaX8WorkerMillis() { return KAIQ4KVectorApiKernel.moduleResolved() ? KAIQ4KLlamaX8VectorKernel.workerNanos() / 1_000_000.0 : 0.0; }

    public static boolean q4KRepack8x8Enabled() { return KAIQ4K8x8RepackedMatrix.enabled(); }
    public static boolean q4KRepack8x8CandidateAvailable() { return KAIQ4K8x8RepackedMatrix.globallyEligible(); }
    public static long q4KRepack8x8Matrices() { return KAIQ4K8x8RepackedMatrix.matrixCount(); }
    public static long q4KRepack8x8BytesTotal() { return KAIQ4K8x8RepackedMatrix.totalBytes(); }
    public static double q4KRepack8x8BuildMillis() { return KAIQ4K8x8RepackedMatrix.buildNanos() / 1_000_000.0; }
    public static long q4KRepack8x8Skipped() { return KAIQ4K8x8RepackedMatrix.skippedCount(); }
    public static long q4KRepack8x8Failed() { return KAIQ4K8x8RepackedMatrix.failedCount(); }
    public static long q4KRepack8x8TileCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.tileCalls() : 0L; }
    public static long q4KRepack8x8FusedTilePairs() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.fusedTilePairs() : 0L; }
    public static long q4KRepack8x8SingleTiles() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.singleTiles() : 0L; }
    public static long q4KRepack8x8Q8PairBuilds() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.q8PairBuilds() : 0L; }
    public static long q4KRepack8x8Q8BlockExpansions() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.q8BlockExpansions() : 0L; }
    public static int q4KRepack8x8Q8SharedBlockBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.q8SharedBlockBytes() : 0; }
    public static long q4KRepack8x8Rows() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.rows() : 0L; }
    public static long q4KRepack8x8QLongLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qLongLoads() : 0L; }
    public static long q4KRepack8x8MetaLongLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.metaScalarLoads() : 0L; }
    public static long q4KRepack8x8QVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qVectorLoads() : 0L; }
    public static int q4KRepack8x8QVectorBits() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qVectorBits() : 0; }
    public static long q4KRepack8x8MetaVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.metaVectorLoads() : 0L; }
    public static long q4KRepack8x8WorkerCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.workerCalls() : 0L; }
    public static double q4KRepack8x8WorkerMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.workerNanos() / 1_000_000.0 : 0.0; }
    public static long q4KRepack8x8ComputedTileRows() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.computedTileRows() : 0L; }
    public static long q4KRepack8x8QBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qBulkCopies() : 0L; }
    public static long q4KRepack8x8QBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qBulkBytes() : 0L; }
    public static long q4KRepack8x8MetaBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.metaBulkCopies() : 0L; }
    public static long q4KRepack8x8MetaBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.metaBulkBytes() : 0L; }
    public static long q4KRepack8x8HorizontalReductions() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.horizontalReductions() : 0L; }
    public static long q4KRepack8x8Q8PrepCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.q8PrepCalls() : 0L; }
    public static double q4KRepack8x8Q8PrepMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.q8PrepNanos() / 1_000_000.0 : 0.0; }
    public static double q4KRepack8x8QBulkMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.qBulkNanos() / 1_000_000.0 : 0.0; }
    public static double q4KRepack8x8MetaBulkMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.metaBulkNanos() / 1_000_000.0 : 0.0; }
    public static double q4KRepack8x8DotScaleMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.dotScaleNanos() / 1_000_000.0 : 0.0; }
    public static double q4KRepack8x8OutputStoreMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8VectorKernel.outputStoreNanos() / 1_000_000.0 : 0.0; }
    public static boolean q4KRepack8x8PhaseProfileEnabled() { return KAIQ4K8x8RepackedMatrix.globallyEligible() && KAIQ4K8x8VectorKernel.phaseProfileEnabled(); }

    // V6.32.0 direct-pair candidate diagnostics are separate from the
    // certified V6.32.0 block-expansion counters so the same A/B run can
    // expose both strategies without conflating their work.
    public static long q4KDirectPairTileCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.tileCalls() : 0L; }
    public static long q4KDirectPairFusedTilePairs() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.fusedTilePairs() : 0L; }
    public static long q4KDirectPairSingleTiles() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.singleTiles() : 0L; }
    public static long q4KDirectPairQ8PairBuilds() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.q8PairBuilds() : 0L; }
    public static long q4KDirectPairQ8BlockExpansions() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.q8BlockExpansions() : 0L; }
    public static int q4KDirectPairQ8SharedBlockBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.q8SharedBlockBytes() : 0; }
    public static long q4KDirectPairRows() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.rows() : 0L; }
    public static long q4KDirectPairQVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.qVectorLoads() : 0L; }
    public static long q4KDirectPairMetaVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.metaVectorLoads() : 0L; }
    public static long q4KDirectPairWorkerCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.workerCalls() : 0L; }
    public static double q4KDirectPairWorkerMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.workerNanos() / 1_000_000.0 : 0.0; }
    public static long q4KDirectPairQBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.qBulkCopies() : 0L; }
    public static long q4KDirectPairQBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.qBulkBytes() : 0L; }
    public static long q4KDirectPairMetaBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.metaBulkCopies() : 0L; }
    public static long q4KDirectPairMetaBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairKernel.metaBulkBytes() : 0L; }

    // V6.32.0 LOWREG direct-pair diagnostics.
    public static long q4KLowRegTileCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.tileCalls() : 0L; }
    public static long q4KLowRegFusedTilePairs() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.fusedTilePairs() : 0L; }
    public static long q4KLowRegSingleTiles() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.singleTiles() : 0L; }
    public static long q4KLowRegQ8PairBuilds() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.q8PairBuilds() : 0L; }
    public static long q4KLowRegRows() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.rows() : 0L; }
    public static long q4KLowRegQVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.qVectorLoads() : 0L; }
    public static long q4KLowRegMetaVectorLoads() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.metaVectorLoads() : 0L; }
    public static long q4KLowRegWorkerCalls() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.workerCalls() : 0L; }
    public static double q4KLowRegWorkerMillis() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.workerNanos() / 1_000_000.0 : 0.0; }
    public static long q4KLowRegQBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.qBulkCopies() : 0L; }
    public static long q4KLowRegQBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.qBulkBytes() : 0L; }
    public static long q4KLowRegMetaBulkCopies() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.metaBulkCopies() : 0L; }
    public static long q4KLowRegMetaBulkBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.metaBulkBytes() : 0L; }
    public static long q4KLowRegQ8BlockExpansions() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.q8BlockExpansions() : 0L; }
    public static int q4KLowRegQ8SharedBlockBytes() { return KAIQ4K8x8RepackedMatrix.globallyEligible() ? KAIQ4K8x8DirectPairLowRegKernel.q8SharedBlockBytes() : 0; }

    public record Q4KDecodeKernelStats(
            boolean q8Enabled,
            long activationQuantizations,
            long activationQuantizeNanos,
            boolean fusedEnabled,
            int fusedWidth,
            long fusedProjections,
            long fusedRows,
            boolean wide64Enabled,
            long wideProjections,
            long wideRows,
            long wideLoads,
            long widePackedBytes) {
        public double activationQuantizeMillis() {
            return activationQuantizeNanos / 1_000_000.0;
        }
    }


    public record Q6KDecodeKernelStats(
            boolean q8Enabled,
            long activationQuantizations,
            long activationQuantizeNanos,
            long vectorOneReduceRowCalls,
            long q6VectorLoads,
            long q8VectorLoads,
            long integerProducts,
            long scaledVectorAccumulations,
            long horizontalReductions,
            long ownedQuantizations,
            long groupedSharedGroups,
            long groupedCrossTypeSharedGroups,
            long groupedSharedUses,
            long avoidedQuantizations,
            boolean quantizeOwnershipInvariant) {
        public double activationQuantizeMillis() {
            return activationQuantizeNanos / 1_000_000.0;
        }
    }


    /**
     * V6.32.0 measured prompt-prefill path with optional reusable workspace.
     * Metrics travel with the projection itself so a real GGUF run proves
     * which physical path was used.
     */
    public BatchProjectionResult matBatchMeasured(
            KAITensorExecutionRouter router,
            float[][] vectors) {
        return matBatchMeasured(router, vectors, null);
    }

    public BatchProjectionResult matBatchMeasured(
            KAITensorExecutionRouter router,
            float[][] vectors,
            KAIPrefillWorkspace workspace) {

        Objects.requireNonNull(router, "router");
        Objects.requireNonNull(vectors, "vectors");
        if (vectors.length == 0) {
            throw new IllegalArgumentException("empty matrix batch");
        }
        for (int i = 0; i < vectors.length; i++) {
            if (vectors[i] == null || vectors[i].length != cols) {
                throw new IllegalArgumentException(
                        name + " batch vector[" + i + "] length mismatch");
            }
        }
        if (vectors.length == 1) {
            return new BatchProjectionResult(
                    new float[][] { matVec(router, vectors[0]) },
                    KAIPrefillMetrics.zero(),
                    null);
        }

        long start = System.nanoTime();
        BATCH_PROJECTION_INVOCATIONS.incrementAndGet();
        BATCH_VECTORS.addAndGet(vectors.length);

        float[][] output = workspace != null
                ? workspace.acquireOutput(vectors.length, rows)
                : new float[vectors.length][rows];
        boolean pooledOutput = workspace != null;
        boolean packedBatch = false;
        boolean f32Batch = false;
        boolean fallback = false;

        try {
            switch (type) {
                case F32, F16, BF16 -> {
                    if (router.decideF32MatVec(rows, cols).mode()
                            == KAITensorExecutionMode.CPU_FALLBACK) {
                        cpuF32Batch(vectors, output, workspace);
                        f32Batch = true;
                    } else {
                        fallbackBatchInto(router, vectors, output);
                        fallback = true;
                    }
                }
                case Q4_K -> {
                    KAITensorExecutionMode mode =
                            router.decideQ4KMatVec(rows, cols, name).mode();
                    if (KAICudaQ4KRuntime.executePrefillQ4BatchN(this, vectors, output)) {
                        packedBatch = true;
                    } else if (mode == KAITensorExecutionMode.CPU_FALLBACK) {
                        cpuQ4KBatch(vectors, output, workspace);
                        packedBatch = true;
                    } else {
                        // Direct CUDA was attempted above. Any remaining route
                        // is the portable CPU fallback; graphics APIs are not
                        // inference backends.
                        cpuQ4KBatch(vectors, output, workspace);
                        packedBatch = true;
                        fallback = true;
                    }
                }
                case Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q5_K, Q8_K, IQ4_NL, IQ4_XS -> {
                    if ((type==KAITensorType.Q2_K||type==KAITensorType.Q3_K) && KAICudaQ4KRuntime.executePrefillAllQBatchN(this,vectors,output)) {
                        packedBatch = true;
                    } else if (KAICudaAllQRuntime.executeBatch(this, vectors, output)) {
                        packedBatch = true;
                    } else if (type == KAITensorType.Q5_K) {
                        cpuQ5KBatch(vectors, output, workspace);
                        packedBatch = true;
                        fallback = true;
                    } else {
                        cpuAllQBatch(vectors, output);
                        packedBatch = true;
                        fallback = true;
                    }
                }
                case Q6_K -> {
                    KAITensorExecutionMode mode =
                            router.decideQ6KMatVec(rows, cols, name).mode();
                    if (KAICudaQ4KRuntime.executePrefillQ6BatchN(this, vectors, output)) {
                        packedBatch = true;
                    } else if (mode == KAITensorExecutionMode.CPU_FALLBACK) {
                        cpuQ6KBatch(vectors, output, workspace);
                        packedBatch = true;
                    } else {
                        // Direct CUDA was attempted above. Any remaining route
                        // is the portable CPU fallback.
                        cpuQ6KBatch(vectors, output, workspace);
                        packedBatch = true;
                        fallback = true;
                    }
                }
                default -> {
                    fallbackBatchInto(router, vectors, output);
                    fallback = true;
                }
            }

            if (packedBatch) PACKED_BATCH_PROJECTIONS.incrementAndGet();
            long elapsed = System.nanoTime() - start;
            KAICudaMatrixDescriptor.Role prefillRole = KAICudaMatrixDescriptor.role(name);
            boolean q2 = type == KAITensorType.Q2_K && packedBatch;
            boolean q3 = type == KAITensorType.Q3_K && packedBatch;
            KAIPrefillMetrics metrics = new KAIPrefillMetrics(
                    1, packedBatch ? 1 : 0, vectors.length,
                    type == KAITensorType.Q4_K && packedBatch ? 1 : 0,
                    type == KAITensorType.Q6_K && packedBatch ? 1 : 0,
                    q2 ? 1 : 0, q3 ? 1 : 0,
                    f32Batch ? 1 : 0, fallback ? 1 : 0,
                    elapsed,
                    type == KAITensorType.Q4_K && packedBatch ? elapsed : 0L,
                    type == KAITensorType.Q6_K && packedBatch ? elapsed : 0L,
                    q2 ? elapsed : 0L, q3 ? elapsed : 0L,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_Q ? 1 : 0,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_K ? 1 : 0,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_GATE ? 1 : 0,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_UP ? 1 : 0,
                    q3 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_O ? 1 : 0,
                    q3 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_DOWN ? 1 : 0,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_Q ? elapsed : 0L,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_K ? elapsed : 0L,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_GATE ? elapsed : 0L,
                    q2 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_UP ? elapsed : 0L,
                    q3 && prefillRole == KAICudaMatrixDescriptor.Role.ATTN_O ? elapsed : 0L,
                    q3 && prefillRole == KAICudaMatrixDescriptor.Role.FFN_DOWN ? elapsed : 0L);
            return new BatchProjectionResult(
                    output,
                    metrics,
                    pooledOutput ? workspace : null);
        } catch (Throwable failure) {
            if (pooledOutput) {
                workspace.releaseOutput(output);
            }
            throw failure;
        }
    }

    /** Compatibility API used by existing probes/callers. */
    public float[][] matBatch(
            KAITensorExecutionRouter router,
            float[][] vectors) {
        BatchProjectionResult result = matBatchMeasured(router, vectors, null);
        return result.output();
    }

    /**
     * V6.32.0 profile-hit micro warm-up. Execute the currently selected
     * batched Q4_K/Q6_K CPU kernel over a bounded prefix of real GGUF rows.
     * This intentionally keeps the full K/column dimension so HotSpot sees the
     * real inner loops, while avoiding a full representative projection.
     * Output is throw-away and never escapes into inference state.
     */
    void jitWarmupBatchSubset(
            float[][] vectors,
            int maxRows,
            KAIPrefillWorkspace workspace) {
        Objects.requireNonNull(vectors, "vectors");
        if (vectors.length < 2) return;
        int warmRows = Math.max(1, Math.min(rows, maxRows));
        int batch = vectors.length;
        float[][] out = new float[batch][warmRows];
        MemorySegment segment = packedSegment;

        switch (type) {
            case Q4_K -> {
                if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ4KBatchMatmulVectorKernel.q8K9PackedEnabled()) {
                    KAIQ4KBatchQ8K9OneReduceKernel.PreparedBatch prepared =
                            KAIQ4KBatchQ8K9OneReduceKernel.prepare(vectors, batch, cols);
                    KAIQ4KBatchQ8K9OneReduceKernel.dotRows(
                            segment, 0, warmRows, cols, prepared, out);
                    return;
                }
                if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ4KBatchMatmulVectorKernel.hybridK9Enabled()) {
                    KAIQ4KBatchFeatureK9ReuseKernel.dotRows(
                            segment, 0, warmRows, cols, vectors, batch, out);
                    return;
                }
                if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ4KBatchMatmulVectorKernel.featureK8Enabled()) {
                    KAIQ4KBatchFeatureVectorKernel.dotRows(
                            segment, 0, warmRows, cols, vectors, batch, out);
                    return;
                }
                float[] byColumn = workspace != null
                        ? workspace.transposeByColumn(vectors, cols)
                        : transposeByColumn(vectors, cols);
                if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ4KBatchMatmulVectorKernel.vectorUnpackEnabled()) {
                    KAIQ4KBatchVectorUnpackReuseKernel.dotRows(
                            segment, 0, warmRows, cols, byColumn, batch, out);
                } else if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ4KBatchMatmulVectorKernel.n16Enabled()) {
                    KAIQ4KBatchMatmulVectorKernel.dotRows(
                            segment, 0, warmRows, cols, byColumn, batch, out);
                } else {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) -> {
                        KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                                ? workspace.workerScratch(batch) : null;
                        float[] sums = scratch != null ? scratch.sums() : new float[batch];
                        float[] blockSums = scratch != null ? scratch.blockSums() : new float[batch];
                        for (int row = from; row < to; row++) {
                            KAIQ4_KCodec.dotRowBatchTransposed(
                                    segment, row, cols, byColumn, batch, out, sums, blockSums);
                        }
                    });
                }
            }
            case Q6_K -> {
                if (KAIQ4KVectorApiKernel.moduleResolved()
                        && KAIQ6KBatchFeatureK9ReuseKernel.enabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ6KBatchFeatureK9ReuseKernel.dotRows(
                                    segment, from, to, cols, vectors, batch, out));
                    return;
                }
                float[] byColumn = workspace != null
                        ? workspace.transposeByColumn(vectors, cols)
                        : transposeByColumn(vectors, cols);
                KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) -> {
                    KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                            ? workspace.workerScratch(batch) : null;
                    float[] sums = scratch != null ? scratch.sums() : new float[batch];
                    float[] blockSums = scratch != null ? scratch.blockSums() : new float[batch];
                    for (int row = from; row < to; row++) {
                        KAIQ6_KCodec.dotRowBatchTransposed(
                                segment, row, cols, byColumn, batch, out, sums, blockSums);
                    }
                });
            }
            default -> { /* Q4/Q6-only JIT micro warm-up. */ }
        }
    }

    /**
     * V6.32.0 bounded decode micro warm-up. It exercises the selected Q4/Q6
     * kernel on a real tensor prefix and full activation width without paying
     * the cost of one complete transformer layer. The output is throw-away.
     */
    void jitWarmupMatVecSubset(float[] vector, int maxRows) {
        Objects.requireNonNull(vector, "vector");
        if (vector.length != cols) {
            throw new IllegalArgumentException(name + " warm-up input length mismatch");
        }
        int warmRows = Math.max(1, Math.min(rows, maxRows));
        float[] out = new float[warmRows];
        ByteBuffer view = packedView;
        MemorySegment segment = packedSegment;

        switch (type) {
            case Q4_K -> {
                if (KAIQ4_KCodec.memorySegmentF32Llama3V4WideByteDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ4_KCodec.memorySegmentF32Llama3V3DecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KMemorySegmentF32Llama3V3Kernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ4_KCodec.memorySegmentF32Llama3V2DecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ4_KCodec.memorySegmentF32RowDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KMemorySegmentF32RowKernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ4_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KMemorySegmentQ8OneReduceKernel.dotRows(
                                    segment, from, to, cols, q8, out));
                } else if (KAIQ4_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KVectorQ8OneReduceKernel.dotRows(
                                    view, from, to, cols, q8, out));
                } else if (KAIQ4_KCodec.vectorQ8DecodeEnabled()) {
                    KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KVectorQ8NativeKernel.dotRows(
                                    view, from, to, cols, q8, out));
                } else if (KAIQ4_KCodec.vectorApiDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4KVectorApiKernel.dotRows(
                                    view, from, to, cols, vector, out));
                } else if (KAIQ4_KCodec.fusedDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ4_KCodec.dotRowsDecodeFused(
                                    view, from, to, cols, vector, out));
                } else {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) -> {
                        for (int row = from; row < to; row++) {
                            out[row] = KAIQ4_KCodec.dotRowDecode(view, row, cols, vector);
                        }
                    });
                }
            }
            case Q6_K -> {
                if (KAIQ6_KCodec.memorySegmentF32RowV6213RecoveryDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ6KMemorySegmentF32RowV6213Kernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ6_KCodec.memorySegmentF32RowDecodeEnabled()) {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ6KMemorySegmentF32RowKernel.dotRows(
                                    segment, from, to, cols, vector, out));
                } else if (KAIQ6_KCodec.memorySegmentQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ6KMemorySegmentQ8OneReduceKernel.dotRows(
                                    segment, from, to, cols, q8, out));
                } else if (KAIQ6_KCodec.vectorQ8OneReduceDecodeEnabled()) {
                    KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) ->
                            KAIQ6KVectorQ8OneReduceKernel.dotRows(
                                    view, from, to, cols, q8, out));
                } else if (KAIQ6_KCodec.q8DecodeEnabled()) {
                    KAIQ8_KActivation q8 = quantizeQ6Owned(vector);
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) -> {
                        for (int row = from; row < to; row++) {
                            out[row] = KAIQ6_KCodec.dotRowQ8(view, row, cols, q8);
                        }
                    });
                } else {
                    KAICpuParallelExecutor.forRows(warmRows, cols, (from, to) -> {
                        for (int row = from; row < to; row++) {
                            out[row] = KAIQ6_KCodec.dotRowDecode(view, row, cols, vector);
                        }
                    });
                }
            }
            default -> { /* Q4/Q6-only JIT micro warm-up. */ }
        }
    }

    private void fallbackBatchInto(
            KAITensorExecutionRouter router,
            float[][] vectors,
            float[][] out) {
        for (int i = 0; i < vectors.length; i++) {
            float[] row = matVec(router, vectors[i]);
            System.arraycopy(row, 0, out[i], 0, rows);
        }
    }

    /**
     * V6.32.0 uses one reusable column-major prompt buffer. Consecutive
     * projections sharing the same activation matrix (Q/K/V, Gate/Up) reuse
     * the already-transposed bytes without allocating/refilling it.
     */
    private void cpuF32Batch(
            float[][] vectors,
            float[][] out,
            KAIPrefillWorkspace workspace) {

        int batch = vectors.length;
        float[] byColumn = workspace != null
                ? workspace.transposeByColumn(vectors, cols)
                : transposeByColumn(vectors, cols);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                    ? workspace.workerScratch(batch) : null;
            float[] sums = scratch != null ? scratch.sums() : new float[batch];
            for (int row = from; row < to; row++) {
                java.util.Arrays.fill(sums, 0, batch, 0.0f);
                int base = row * cols;
                for (int col = 0; col < cols; col++) {
                    float weight = f32[base + col];
                    int xBase = col * batch;
                    for (int b = 0; b < batch; b++) {
                        sums[b] += weight * byColumn[xBase + b];
                    }
                }
                for (int b = 0; b < batch; b++) out[b][row] = sums[b];
            }
        });
    }

    private void cpuAllQBatch(float[][] vectors, float[][] out) {
        MemorySegment segment = packedSegmentForCuda();
        for (int b = 0; b < vectors.length; b++) {
            final int batchIndex = b;
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIAllQCodec.dotRows(type, segment, from, to, cols, vectors[batchIndex], out[batchIndex]));
        }
    }

    private void cpuQ5KBatch(
            float[][] vectors,
            float[][] out,
            KAIPrefillWorkspace workspace) {

        int batch = vectors.length;
        float[] byColumn = workspace != null
                ? workspace.transposeByColumn(vectors, cols)
                : transposeByColumn(vectors, cols);
        MemorySegment segment = packedSegment;
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                    ? workspace.workerScratch(batch) : null;
            float[] sums = scratch != null ? scratch.sums() : new float[batch];
            float[] blockSums = scratch != null ? scratch.blockSums() : new float[batch];
            for (int row = from; row < to; row++) {
                KAIQ5_KCodec.dotRowBatchTransposed(
                        segment, row, cols, byColumn, batch, out, sums, blockSums);
            }
        });
    }

    /** V6.32.0 exact established CPU prefill route for CUDA Batched-N A/B gating. */
    void q4KCpuBatchForCudaProbe(float[][] vectors, float[][] out) {
        if (type != KAITensorType.Q4_K || vectors == null || out == null || vectors.length != out.length) {
            throw new IllegalArgumentException("Q4 CUDA prefill CPU probe shape mismatch: " + name);
        }
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols || out[b] == null || out[b].length != rows) {
                throw new IllegalArgumentException("Q4 CUDA prefill CPU probe vector/output mismatch: " + name);
            }
        }
        cpuQ4KBatch(vectors, out, null);
    }

    private void cpuQ4KBatch(
            float[][] vectors,
            float[][] out,
            KAIPrefillWorkspace workspace) {

        int batch = vectors.length;
        MemorySegment segment = packedSegment;

        // V6.32.0 Q8_K batch-9 and V6.32.0 hybrid K9 consume original
        // token-major vectors directly. The Q8 path quantizes each token once
        // per projection, then all row workers share those immutable activations.
        if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KBatchMatmulVectorKernel.q8K9PackedEnabled()) {
            KAIQ4KBatchQ8K9OneReduceKernel.PreparedBatch prepared =
                    KAIQ4KBatchQ8K9OneReduceKernel.prepare(vectors, batch, cols);
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KBatchQ8K9OneReduceKernel.dotRows(
                            segment, from, to, cols, prepared, out));
            return;
        }
        if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KBatchMatmulVectorKernel.hybridK9Enabled()) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KBatchFeatureK9ReuseKernel.dotRows(
                            segment, from, to, cols, vectors, batch, out));
            return;
        }
        if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KBatchMatmulVectorKernel.featureK8Enabled()) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KBatchFeatureVectorKernel.dotRows(
                            segment, from, to, cols, vectors, batch, out));
            return;
        }

        float[] byColumn = workspace != null
                ? workspace.transposeByColumn(vectors, cols)
                : transposeByColumn(vectors, cols);
        if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KBatchMatmulVectorKernel.vectorUnpackEnabled()) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KBatchVectorUnpackReuseKernel.dotRows(
                            segment, from, to, cols, byColumn, batch, out));
        } else if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KBatchMatmulVectorKernel.n16Enabled()) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ4KBatchMatmulVectorKernel.dotRows(
                            segment, from, to, cols, byColumn, batch, out));
        } else {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
                KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                        ? workspace.workerScratch(batch) : null;
                float[] sums = scratch != null ? scratch.sums() : new float[batch];
                float[] blockSums = scratch != null ? scratch.blockSums() : new float[batch];
                for (int row = from; row < to; row++) {
                    KAIQ4_KCodec.dotRowBatchTransposed(
                            segment, row, cols, byColumn, batch, out, sums, blockSums);
                }
            });
        }
    }

    /** V6.32.0 exact established CPU Q6 prefill route for CUDA Batched-N A/B gating. */
    void q6KCpuBatchForCudaProbe(float[][] vectors, float[][] out) {
        if (type != KAITensorType.Q6_K || vectors == null || out == null || vectors.length != out.length) {
            throw new IllegalArgumentException("Q6 CUDA prefill CPU probe shape mismatch: " + name);
        }
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols || out[b] == null || out[b].length != rows) {
                throw new IllegalArgumentException("Q6 CUDA prefill CPU probe vector/output mismatch: " + name);
            }
        }
        cpuQ6KBatch(vectors, out, null);
    }

    private void cpuQ6KBatch(
            float[][] vectors,
            float[][] out,
            KAIPrefillWorkspace workspace) {

        int batch = vectors.length;
        MemorySegment segment = packedSegment;
        // V6.32.0: Q6_K feature-K9 consumes token-major activations directly,
        // mirroring the successful V56 Q4_K topology and avoiding the transpose.
        if (KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ6KBatchFeatureK9ReuseKernel.enabled()) {
            KAICpuParallelExecutor.forRows(rows, cols, (from, to) ->
                    KAIQ6KBatchFeatureK9ReuseKernel.dotRows(
                            segment, from, to, cols, vectors, batch, out));
            return;
        }
        float[] byColumn = workspace != null
                ? workspace.transposeByColumn(vectors, cols)
                : transposeByColumn(vectors, cols);
        KAICpuParallelExecutor.forRows(rows, cols, (from, to) -> {
            KAIPrefillWorkspace.WorkerScratch scratch = workspace != null
                    ? workspace.workerScratch(batch) : null;
            float[] sums = scratch != null ? scratch.sums() : new float[batch];
            float[] blockSums = scratch != null ? scratch.blockSums() : new float[batch];
            for (int row = from; row < to; row++) {
                KAIQ6_KCodec.dotRowBatchTransposed(
                        segment, row, cols, byColumn, batch, out, sums, blockSums);
            }
        });
    }

    private static float[] transposeByColumn(float[][] vectors, int cols) {
        int batch = vectors.length;
        float[] out = new float[Math.multiplyExact(batch, cols)];
        for (int col = 0; col < cols; col++) {
            int base = col * batch;
            for (int b = 0; b < batch; b++) out[base + b] = vectors[b][col];
        }
        return out;
    }

    /**
     * A pooled result must be closed after the caller has consumed its output.
     * Non-workspace results are ordinary heap arrays and close() is a no-op.
     */
    public static final class BatchProjectionResult implements AutoCloseable {
        private final float[][] output;
        private final KAIPrefillMetrics metrics;
        private final KAIPrefillWorkspace workspace;
        private boolean closed;

        BatchProjectionResult(
                float[][] output,
                KAIPrefillMetrics metrics,
                KAIPrefillWorkspace workspace) {
            this.output = Objects.requireNonNull(output, "output");
            this.metrics = Objects.requireNonNull(metrics, "metrics");
            this.workspace = workspace;
        }

        public float[][] output() {
            if (closed) throw new IllegalStateException("projection result already released");
            return output;
        }

        public KAIPrefillMetrics metrics() {
            return metrics;
        }

        @Override
        public void close() {
            if (closed) return;
            closed = true;
            if (workspace != null) {
                workspace.releaseOutput(output);
            }
        }
    }

    public static long batchProjectionInvocations() { return BATCH_PROJECTION_INVOCATIONS.get(); }
    public static long batchVectorsProcessed() { return BATCH_VECTORS.get(); }
    public static long packedBatchProjectionInvocations() { return PACKED_BATCH_PROJECTIONS.get(); }

    private static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat LE_FLOAT =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static byte[] readBytes(MemorySegment source) {
        if (source.byteSize() > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Packed tensor too large for byte[] compatibility backend");
        }
        int length = Math.toIntExact(source.byteSize());
        byte[] bytes = new byte[length];
        MemorySegment.copy(source, BYTE, 0L, bytes, 0, length);
        return bytes;
    }

    private static float[] readF32(MemorySegment source, int elements) {
        if (source.byteSize() != Math.multiplyExact((long) elements, Float.BYTES)) {
            throw new IllegalArgumentException("F32 tensor byte size mismatch");
        }
        float[] out = new float[elements];
        for (int i = 0; i < elements; i++) {
            out[i] = source.get(LE_FLOAT, (long) i * Float.BYTES);
        }
        return out;
    }

    private static float[] readF16(MemorySegment source, int elements) {
        if (source.byteSize() != Math.multiplyExact((long) elements, Short.BYTES)) {
            throw new IllegalArgumentException("F16 tensor byte size mismatch");
        }
        float[] out = new float[elements];
        for (int i = 0; i < elements; i++) {
            out[i] = Float.float16ToFloat(source.get(LE_SHORT, (long) i * Short.BYTES));
        }
        return out;
    }

    private static float[] readBF16(MemorySegment source, int elements) {
        if (source.byteSize() != Math.multiplyExact((long) elements, Short.BYTES)) {
            throw new IllegalArgumentException("BF16 tensor byte size mismatch");
        }
        float[] out = new float[elements];
        for (int i = 0; i < elements; i++) {
            int bits = (source.get(LE_SHORT, (long) i * Short.BYTES) & 0xffff) << 16;
            out[i] = Float.intBitsToFloat(bits);
        }
        return out;
    }

}
