package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 CPU-authoritative causal GQA tensor engine for multimodal/M-RoPE
 * prefill and single-token continuation decode.  This is deliberately separate
 * from the stable TTT branch: only Qwen3-VL/M-RoPE work is routed here.
 *
 * <p>Execution mirrors the non-flash llama.cpp shape at primitive level:
 * Q*K^T -> row softmax once -> P*V.  The KV cache remains the permanent CPU
 * authority/failover and is read directly as contiguous head slices.</p>
 */
public final class KAILlamaCausalGqaCpuTensorEngine {
    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_PREFERRED;
    private static final ByteOrder NATIVE_ORDER = ByteOrder.nativeOrder();
    private static final int DEFAULT_THREADS = Math.max(1,
            Math.min(12, Math.max(1, Runtime.getRuntime().availableProcessors() - 2)));
    private static final int THREADS = Math.max(1,
            Integer.getInteger("kai.llm.mrope.cpu.threads", DEFAULT_THREADS));
    private static final ForkJoinPool POOL = new ForkJoinPool(
            THREADS,
            pool -> {
                ForkJoinWorkerThread t = ForkJoinPool.defaultForkJoinWorkerThreadFactory.newThread(pool);
                t.setDaemon(true);
                t.setName("kai-llm-mrope-cpu-" + t.getPoolIndex());
                return t;
            },
            null,
            false);
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private KAILlamaCausalGqaCpuTensorEngine() { }

    public static int threads() { return THREADS; }
    public static int vectorLanes() { return F32.length(); }
    public static int vectorBits() { return F32.vectorBitSize(); }

    public static Result execute(
            float[][] queries,
            int startPosition,
            KAILlamaBlockKVCache cache,
            int qHeads,
            int kvHeads,
            int headDim) {

        if (queries == null || queries.length == 0 || startPosition < 0 || cache == null
                || qHeads <= 0 || kvHeads <= 0 || headDim <= 0 || qHeads % kvHeads != 0) {
            throw new IllegalArgumentException("invalid causal GQA geometry");
        }
        int qWidth = Math.multiplyExact(qHeads, headDim);
        for (int t = 0; t < queries.length; t++) {
            if (queries[t] == null || queries[t].length != qWidth) {
                throw new IllegalArgumentException("query width mismatch at token " + t);
            }
        }
        int requiredPositions = Math.addExact(startPosition, queries.length);
        if (cache.usedPositions() < requiredPositions
                || cache.kvHeadCount() != kvHeads || cache.headDim() != headDim) {
            throw new IllegalArgumentException("KV cache does not contain required causal prefix");
        }

        cache.requireHostMirrorThrough(requiredPositions);

        long begin = System.nanoTime();
        final int batch = queries.length;
        final int qPerKv = qHeads / kvHeads;
        final int kvSize = cache.kvSize();
        final float[] keys = cache.keysInternal();
        final float[] values = cache.valuesInternal();
        final MemorySegment keysSegment = cache.keysSegmentInternal();
        final MemorySegment valuesSegment = cache.valuesSegmentInternal();
        if ((keys == null) != (keysSegment != null) || (values == null) != (valuesSegment != null)) {
            throw new IllegalStateException("invalid KV storage representation");
        }
        final float scale = (float) (1.0 / Math.sqrt(headDim));
        final int lanes = F32.length();
        final int upper = F32.loopBound(headDim);
        final float[][] out = new float[batch][qWidth];
        final int tasks = Math.multiplyExact(batch, qHeads);
        final double[] probabilityErrors = new double[tasks];

        parallelFor(tasks, task -> {
            int localToken = task / qHeads;
            int qHead = task - localToken * qHeads;
            int kvHead = qHead / qPerKv;
            int attentionPositions = startPosition + localToken + 1;
            int qBase = qHead * headDim;
            int kvHeadOffset = kvHead * headDim;
            float[] q = queries[localToken];

            Scratch scratch = SCRATCH.get();
            float[] probabilities = scratch.scores(attentionPositions);
            float max = -Float.MAX_VALUE;

            // Q * K^T for one query/head. K is contiguous by head within each
            // physical KV position; no accessor/bounds-check inner loop.
            for (int p = 0; p < attentionPositions; p++) {
                int kBase = p * kvSize + kvHeadOffset;
                FloatVector acc = FloatVector.zero(F32);
                int d = 0;
                for (; d < upper; d += lanes) {
                    FloatVector qv = FloatVector.fromArray(F32, q, qBase + d);
                    FloatVector kv = keys != null
                            ? FloatVector.fromArray(F32, keys, kBase + d)
                            : FloatVector.fromMemorySegment(
                                    F32, keysSegment,
                                    Math.multiplyExact((long) kBase + d, (long) Float.BYTES),
                                    NATIVE_ORDER);
                    acc = qv.fma(kv, acc);
                }
                float score = acc.reduceLanes(VectorOperators.ADD);
                for (; d < headDim; d++) {
                    float kval = keys != null ? keys[kBase + d] : cache.key(p, kvHead, d);
                    score = Math.fma(q[qBase + d], kval, score);
                }
                score *= scale;
                probabilities[p] = score;
                if (score > max) max = score;
            }

            // Stable row softmax exactly once.  probabilities[] is overwritten
            // with P and then reused by P*V.
            double denom = 0.0;
            for (int p = 0; p < attentionPositions; p++) {
                float value = (float) Math.exp(probabilities[p] - max);
                probabilities[p] = value;
                denom += value;
            }
            float inv = (float) (1.0 / denom);
            double probabilitySum = 0.0;
            for (int p = 0; p < attentionPositions; p++) {
                float value = probabilities[p] * inv;
                probabilities[p] = value;
                probabilitySum += value;
            }
            probabilityErrors[task] = Math.abs(probabilitySum - 1.0);

            // P * V. Accumulate a full head vector so each V row is streamed
            // once for this query/head instead of recomputing softmax per d.
            float[] accum = scratch.accum(headDim);
            Arrays.fill(accum, 0, headDim, 0.0f);
            for (int p = 0; p < attentionPositions; p++) {
                float prob = probabilities[p];
                int vBase = p * kvSize + kvHeadOffset;
                FloatVector pv = FloatVector.broadcast(F32, prob);
                int d = 0;
                for (; d < upper; d += lanes) {
                    FloatVector av = FloatVector.fromArray(F32, accum, d);
                    FloatVector vv = values != null
                            ? FloatVector.fromArray(F32, values, vBase + d)
                            : FloatVector.fromMemorySegment(
                                    F32, valuesSegment,
                                    Math.multiplyExact((long) vBase + d, (long) Float.BYTES),
                                    NATIVE_ORDER);
                    vv.fma(pv, av).intoArray(accum, d);
                }
                for (; d < headDim; d++) {
                    float vval = values != null ? values[vBase + d] : cache.value(p, kvHead, d);
                    accum[d] = Math.fma(prob, vval, accum[d]);
                }
            }
            System.arraycopy(accum, 0, out[localToken], qBase, headDim);
        });

        double maxProbabilitySumError = 0.0;
        for (double error : probabilityErrors) maxProbabilitySumError = Math.max(maxProbabilitySumError, error);
        long pairs = 0L;
        for (int t = 0; t < batch; t++) pairs += (long) (startPosition + t + 1) * qHeads;
        return new Result(out, maxProbabilitySumError, pairs, System.nanoTime() - begin);
    }


    /**
     * V6.32.0 single-token continuation kernel. The caller has already
     * applied the logical RoPE/M-RoPE-equivalent rotation and appended the
     * current K/V at physicalPosition. QK, softmax and P*V are executed as
     * three parallel tensor phases so decode diagnostics report real wall time.
     */
    public static SingleResult executeSingleInto(
            float[] query,
            int physicalPosition,
            KAILlamaBlockKVCache cache,
            int qHeads,
            int kvHeads,
            int headDim,
            float[] output) {

        if (query == null || output == null || physicalPosition < 0 || cache == null
                || qHeads <= 0 || kvHeads <= 0 || headDim <= 0 || qHeads % kvHeads != 0) {
            throw new IllegalArgumentException("invalid single-token causal GQA geometry");
        }
        int qWidth = Math.multiplyExact(qHeads, headDim);
        if (query.length != qWidth || output.length != qWidth) {
            throw new IllegalArgumentException("single-token Q/output width mismatch");
        }
        int attentionPositions = physicalPosition + 1;
        if (cache.usedPositions() < attentionPositions
                || cache.kvHeadCount() != kvHeads || cache.headDim() != headDim) {
            throw new IllegalArgumentException("KV cache does not contain single-token causal prefix");
        }

        cache.requireHostMirrorThrough(attentionPositions);

        long begin = System.nanoTime();
        final int qPerKv = qHeads / kvHeads;
        final int kvSize = cache.kvSize();
        final float[] keys = cache.keysInternal();
        final float[] values = cache.valuesInternal();
        final MemorySegment keysSegment = cache.keysSegmentInternal();
        final MemorySegment valuesSegment = cache.valuesSegmentInternal();
        if ((keys == null) != (keysSegment != null) || (values == null) != (valuesSegment != null)) {
            throw new IllegalStateException("invalid KV storage representation");
        }
        final float scale = (float) (1.0 / Math.sqrt(headDim));
        final int lanes = F32.length();
        final int upper = F32.loopBound(headDim);
        SingleScratch shared = SINGLE_SCRATCH.get();
        final float[] probabilities = shared.probabilities(Math.multiplyExact(qHeads, attentionPositions));
        final double[] probabilityErrors = shared.errors(qHeads);

        long qkStarted = System.nanoTime();
        parallelFor(qHeads, qHead -> {
            int kvHead = qHead / qPerKv;
            int qBase = qHead * headDim;
            int kvHeadOffset = kvHead * headDim;
            int probBase = qHead * attentionPositions;
            for (int p = 0; p < attentionPositions; p++) {
                int kBase = p * kvSize + kvHeadOffset;
                FloatVector acc = FloatVector.zero(F32);
                int d = 0;
                for (; d < upper; d += lanes) {
                    FloatVector qv = FloatVector.fromArray(F32, query, qBase + d);
                    FloatVector kv = keys != null
                            ? FloatVector.fromArray(F32, keys, kBase + d)
                            : FloatVector.fromMemorySegment(
                                    F32, keysSegment,
                                    Math.multiplyExact((long) kBase + d, (long) Float.BYTES),
                                    NATIVE_ORDER);
                    acc = qv.fma(kv, acc);
                }
                float score = acc.reduceLanes(VectorOperators.ADD);
                for (; d < headDim; d++) {
                    float kval = keys != null ? keys[kBase + d] : cache.key(p, kvHead, d);
                    score = Math.fma(query[qBase + d], kval, score);
                }
                probabilities[probBase + p] = score * scale;
            }
        });
        long qkNanos = System.nanoTime() - qkStarted;

        long softmaxStarted = System.nanoTime();
        parallelFor(qHeads, qHead -> {
            int probBase = qHead * attentionPositions;
            float max = -Float.MAX_VALUE;
            for (int p = 0; p < attentionPositions; p++) max = Math.max(max, probabilities[probBase + p]);
            double denom = 0.0;
            for (int p = 0; p < attentionPositions; p++) {
                float e = (float) Math.exp(probabilities[probBase + p] - max);
                probabilities[probBase + p] = e;
                denom += e;
            }
            float inv = (float) (1.0 / denom);
            double sum = 0.0;
            for (int p = 0; p < attentionPositions; p++) {
                float value = probabilities[probBase + p] * inv;
                probabilities[probBase + p] = value;
                sum += value;
            }
            probabilityErrors[qHead] = Math.abs(sum - 1.0);
        });
        long softmaxNanos = System.nanoTime() - softmaxStarted;

        long valueStarted = System.nanoTime();
        parallelFor(qHeads, qHead -> {
            int kvHead = qHead / qPerKv;
            int qBase = qHead * headDim;
            int kvHeadOffset = kvHead * headDim;
            int probBase = qHead * attentionPositions;
            Scratch scratch = SCRATCH.get();
            float[] accum = scratch.accum(headDim);
            Arrays.fill(accum, 0, headDim, 0.0f);
            for (int p = 0; p < attentionPositions; p++) {
                float prob = probabilities[probBase + p];
                int vBase = p * kvSize + kvHeadOffset;
                FloatVector pv = FloatVector.broadcast(F32, prob);
                int d = 0;
                for (; d < upper; d += lanes) {
                    FloatVector av = FloatVector.fromArray(F32, accum, d);
                    FloatVector vv = values != null
                            ? FloatVector.fromArray(F32, values, vBase + d)
                            : FloatVector.fromMemorySegment(
                                    F32, valuesSegment,
                                    Math.multiplyExact((long) vBase + d, (long) Float.BYTES),
                                    NATIVE_ORDER);
                    vv.fma(pv, av).intoArray(accum, d);
                }
                for (; d < headDim; d++) {
                    float vval = values != null ? values[vBase + d] : cache.value(p, kvHead, d);
                    accum[d] = Math.fma(prob, vval, accum[d]);
                }
            }
            System.arraycopy(accum, 0, output, qBase, headDim);
        });
        long valueNanos = System.nanoTime() - valueStarted;

        double maxProbabilitySumError = 0.0;
        for (int h = 0; h < qHeads; h++) maxProbabilitySumError = Math.max(maxProbabilitySumError, probabilityErrors[h]);
        return new SingleResult(maxProbabilitySumError, (long) attentionPositions * qHeads,
                qkNanos, softmaxNanos, valueNanos, System.nanoTime() - begin);
    }

    public static String runtimeDescription() {
        return String.format(Locale.ROOT, "threads=%d vectorBits=%d lanes=%d", THREADS, vectorBits(), vectorLanes());
    }

    private static void parallelFor(int count, IntConsumer body) {
        if (count <= 0) return;
        if (THREADS <= 1 || count < 4) {
            for (int i = 0; i < count; i++) body.accept(i);
            return;
        }
        POOL.submit(() -> IntStream.range(0, count).parallel().forEach(body)).join();
    }

    public record Result(
            float[][] output,
            double maxProbabilitySumError,
            long causalHeadPairs,
            long elapsedNanos) {
        public Result {
            if (output == null || output.length == 0 || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || causalHeadPairs <= 0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid causal GQA result");
            }
        }
    }


    public record SingleResult(
            double maxProbabilitySumError,
            long causalHeadPairs,
            long qkNanos,
            long softmaxNanos,
            long valueNanos,
            long elapsedNanos) {
        public SingleResult {
            if (!Double.isFinite(maxProbabilitySumError) || maxProbabilitySumError < 0.0
                    || causalHeadPairs <= 0 || qkNanos < 0L || softmaxNanos < 0L
                    || valueNanos < 0L || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid single-token causal GQA result");
            }
        }
    }

    private static final ThreadLocal<SingleScratch> SINGLE_SCRATCH = ThreadLocal.withInitial(SingleScratch::new);

    private static final class SingleScratch {
        private float[] probabilities = new float[0];
        private double[] errors = new double[0];
        float[] probabilities(int n) {
            if (probabilities.length < n) probabilities = new float[n];
            return probabilities;
        }
        double[] errors(int n) {
            if (errors.length < n) errors = new double[n];
            return errors;
        }
    }

    private static final class Scratch {
        private float[] scores = new float[0];
        private float[] accum = new float[0];
        float[] scores(int n) {
            if (scores.length < n) scores = new float[n];
            return scores;
        }
        float[] accum(int n) {
            if (accum.length < n) accum = new float[n];
            return accum;
        }
    }
}
