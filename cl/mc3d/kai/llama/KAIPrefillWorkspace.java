package cl.mc3d.kai.llama;

import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 reusable CPU workspace for real GGUF prompt-prefill.
 *
 * The workspace deliberately contains only Java/CPU scratch. It does not
 * introduce any alternate GPU/OpenGL access path; tensor backend selection
 * remains the responsibility of KAITensorExecutionRouter.
 *
 * Main goals:
 * - reuse the column-major prompt transpose across Q/K/V and Gate/Up;
 * - pool projection output matrices across Transformer layers;
 * - reuse per-worker Q4_K/Q6_K accumulation scratch;
 * - keep accounting so a real-model run can prove the amount of reuse.
 */
public final class KAIPrefillWorkspace implements AutoCloseable {

    private static final ThreadLocal<WorkerScratch> WORKER_SCRATCH =
            ThreadLocal.withInitial(WorkerScratch::new);

    private final Map<Long, ArrayDeque<float[][]>> outputPool = new HashMap<>();

    private float[] transposed = new float[0];
    private float[][] lastTransposeSource;
    private int lastTransposeBatch;
    private int lastTransposeCols;

    private long transposeCalls;
    private long transposeReuseHits;
    private long transposeResizes;
    private long transposeAllocatedBytes;

    private long outputAcquires;
    private long outputReuseHits;
    private long outputAllocations;
    private long outputAllocatedBytes;
    private long outputReleases;

    private final AtomicLong workerScratchResizes = new AtomicLong();
    private volatile boolean closed;

    /**
     * Returns a reusable column-major view storage. The returned array may be
     * larger than batch*cols; consumers must use only that active prefix.
     */
    public float[] transposeByColumn(float[][] vectors, int cols) {
        ensureOpen();
        if (vectors == null || vectors.length == 0 || cols <= 0) {
            throw new IllegalArgumentException("invalid prefill transpose request");
        }
        final int batch = vectors.length;
        for (int i = 0; i < batch; i++) {
            if (vectors[i] == null || vectors[i].length != cols) {
                throw new IllegalArgumentException("prefill transpose row mismatch at " + i);
            }
        }

        transposeCalls++;
        if (lastTransposeSource == vectors
                && lastTransposeBatch == batch
                && lastTransposeCols == cols) {
            transposeReuseHits++;
            return transposed;
        }

        int required = Math.multiplyExact(batch, cols);
        if (transposed.length < required) {
            int capacity = growCapacity(transposed.length, required);
            transposed = new float[capacity];
            transposeResizes++;
            transposeAllocatedBytes += Math.multiplyExact((long) capacity, Float.BYTES);
        }

        for (int col = 0; col < cols; col++) {
            int base = col * batch;
            for (int b = 0; b < batch; b++) {
                transposed[base + b] = vectors[b][col];
            }
        }

        lastTransposeSource = vectors;
        lastTransposeBatch = batch;
        lastTransposeCols = cols;
        return transposed;
    }

    /** Acquire a projection output matrix. Every element is overwritten. */
    public float[][] acquireOutput(int batch, int rows) {
        ensureOpen();
        if (batch <= 0 || rows <= 0) {
            throw new IllegalArgumentException("invalid pooled matrix shape");
        }
        outputAcquires++;
        long key = matrixKey(batch, rows);
        ArrayDeque<float[][]> queue = outputPool.computeIfAbsent(key, ignored -> new ArrayDeque<>());
        float[][] result = queue.pollFirst();
        if (result != null) {
            outputReuseHits++;
            return result;
        }

        result = new float[batch][rows];
        outputAllocations++;
        outputAllocatedBytes += Math.multiplyExact(
                Math.multiplyExact((long) batch, rows), Float.BYTES);
        return result;
    }

    public void releaseOutput(float[][] matrix) {
        ensureOpen();
        if (matrix == null || matrix.length == 0 || matrix[0] == null) {
            return;
        }
        int rows = matrix[0].length;
        for (int i = 1; i < matrix.length; i++) {
            if (matrix[i] == null || matrix[i].length != rows) {
                throw new IllegalArgumentException("non-rectangular pooled matrix");
            }
        }
        outputPool.computeIfAbsent(matrixKey(matrix.length, rows), ignored -> new ArrayDeque<>())
                .addFirst(matrix);
        outputReleases++;
    }

    /**
     * Per-worker scratch is shared across contexts through ThreadLocal so the
     * fixed KAI CPU worker pool does not retain a different context/workspace.
     */
    public WorkerScratch workerScratch(int batch) {
        ensureOpen();
        if (batch <= 0) throw new IllegalArgumentException("batch <= 0");
        WorkerScratch scratch = WORKER_SCRATCH.get();
        if (scratch.ensure(batch)) {
            workerScratchResizes.incrementAndGet();
        }
        return scratch;
    }

    /** Drop references to layer activations while retaining allocated buffers. */
    public void clearTransientReferences() {
        lastTransposeSource = null;
        lastTransposeBatch = 0;
        lastTransposeCols = 0;
    }

    public Snapshot snapshot() {
        ensureOpen();
        long pooledMatrices = 0;
        for (ArrayDeque<float[][]> queue : outputPool.values()) {
            pooledMatrices += queue.size();
        }
        return new Snapshot(
                transposed.length,
                transposeCalls,
                transposeReuseHits,
                transposeResizes,
                transposeAllocatedBytes,
                outputAcquires,
                outputReuseHits,
                outputAllocations,
                outputAllocatedBytes,
                outputReleases,
                pooledMatrices,
                workerScratchResizes.get());
    }

    @Override
    public void close() {
        if (closed) return;
        clearTransientReferences();
        outputPool.clear();
        transposed = new float[0];
        closed = true;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("prefill workspace closed");
    }

    private static long matrixKey(int batch, int rows) {
        return ((long) batch << 32) ^ (rows & 0xffffffffL);
    }

    private static int growCapacity(int current, int required) {
        int capacity = Math.max(1024, current);
        while (capacity < required) {
            int next = capacity + (capacity >>> 1);
            if (next <= capacity || next < 0) return required;
            capacity = next;
        }
        return capacity;
    }

    public static final class WorkerScratch {
        private float[] sums = new float[0];
        private float[] blockSums = new float[0];

        private boolean ensure(int batch) {
            if (sums.length >= batch && blockSums.length >= batch) return false;
            int capacity = growCapacity(Math.max(sums.length, blockSums.length), batch);
            sums = new float[capacity];
            blockSums = new float[capacity];
            return true;
        }

        public float[] sums() { return sums; }
        public float[] blockSums() { return blockSums; }
    }

    public record Snapshot(
            int transposeCapacityFloats,
            long transposeCalls,
            long transposeReuseHits,
            long transposeResizes,
            long transposeAllocatedBytes,
            long outputAcquires,
            long outputReuseHits,
            long outputAllocations,
            long outputAllocatedBytes,
            long outputReleases,
            long pooledMatrices,
            long workerScratchResizes) {

        public static Snapshot zero() {
            return new Snapshot(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        }

        public long retainedBytesEstimate() {
            return Math.multiplyExact((long) transposeCapacityFloats, Float.BYTES)
                    + outputAllocatedBytes;
        }

        public double outputReuseRatio() {
            return outputAcquires == 0 ? 0.0 : (double) outputReuseHits / outputAcquires;
        }

        public double transposeReuseRatio() {
            return transposeCalls == 0 ? 0.0 : (double) transposeReuseHits / transposeCalls;
        }
    }
}
