package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFlashWarp;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFlashSplitKv;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 residency-aware CUDA GQA attention runtime.
 *
 * The legacy path still accepts host Q/K/V after CPU bias/QK-norm.  When the
 * V6.32.0 resident handoff is certified, grouped QKV stays in the production
 * MatVec CUDA context and GPU bias + per-head Q/K RMSNorm feed attention without
 * the intermediate QKV D2H/H2D round-trip. From that boundary forward,
 * RoPE, KV append, QK, row softmax and P*V execute in one CUDA command batch.
 * V6.36.0 makes the CUDA KV buffers authoritative for GPU-primary contexts.
 * The host KV surface is lazy/growable and is materialized only when a CPU path
 * actually owns history or when an explicit diagnostic mirror is requested.
 */
public final class KAICudaAttentionGqaRuntime {
    private static KAICudaAttentionGqaRuntime INSTANCE;
    private static boolean shutdownHookRegistered;

    private static final AtomicLong EXECUTIONS = new AtomicLong();
    private static final AtomicLong PIPELINE_NANOS = new AtomicLong();
    private static final AtomicLong H2D_NANOS = new AtomicLong();
    private static final AtomicLong D2H_NANOS = new AtomicLong();
    private static final AtomicLong BOOTSTRAP_NANOS = new AtomicLong();
    private static final AtomicLong BOOTSTRAP_BYTES = new AtomicLong();
    private static final AtomicLong INPUT_H2D_BYTES = new AtomicLong();
    private static final AtomicLong OUTPUT_D2H_BYTES = new AtomicLong();
    private static final AtomicLong STATE_CREATES = new AtomicLong();
    private static final AtomicLong STATE_REUSES = new AtomicLong();
    private static final AtomicLong STATE_GROWS = new AtomicLong();
    private static final AtomicLong FAILOVERS = new AtomicLong();
    private static final AtomicLong SHORT_CONTEXT_CPU_SKIPS = new AtomicLong();
    // V6.32.0: number of Attention executions kept on GPU below the isolated
    // local crossover because breaking the certified resident chain was not
    // justified by the configured CPU-advantage hysteresis.
    private static final AtomicLong RESIDENCY_OVERRIDES = new AtomicLong();
    // V6.32.0: specialized Q4_K/Q6_K resident chains may bypass the isolated
    // Attention crossover because keeping the whole decoder on device is the
    // optimized authority; isolated CPU Attention remains governed by crossover.
    private static final AtomicLong SPECIALIZED_CHAIN_OVERRIDES = new AtomicLong();
    // V6.32.0: every fully-certified mixed Any-Q decoder may preserve the
    // complete resident chain from token 0. The isolated Attention crossover
    // remains relevant only when the caller would otherwise cross a host boundary.
    private static final AtomicLong ANYQ_CHAIN_OVERRIDES = new AtomicLong();
    private static final AtomicLong RESIDENT_EXECUTIONS = new AtomicLong();
    private static final AtomicLong RESIDENT_VALIDATIONS = new AtomicLong();
    private static final AtomicLong RESIDENT_VALIDATION_FAILURES = new AtomicLong();
    private static final AtomicLong RESIDENT_PREP_NANOS = new AtomicLong();
    private static final AtomicLong RESIDENT_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong RESIDENT_AVOIDED_QKV_D2H_BYTES = new AtomicLong();
    // V6.32.0: Attention host output is lazy. Normal resident decode keeps the
    // attention vector on device; it is materialized only for certification or
    // failover. K/V still cross to host to preserve the exact CPU KV mirror.
    private static final AtomicLong LAZY_ATTENTION_MATERIALIZATIONS = new AtomicLong();
    private static final AtomicLong LAZY_ATTENTION_MATERIALIZE_NANOS = new AtomicLong();
    private static final AtomicLong LAZY_ATTENTION_MATERIALIZE_BYTES = new AtomicLong();
    private static final AtomicLong LAZY_ATTENTION_MATERIALIZE_FAILURES = new AtomicLong();
    private static final AtomicLong LAZY_ATTENTION_AVOIDED_D2H_BYTES = new AtomicLong();
    // V6.32.0: RoPE cos/sin are shared by all decoder layers for the same
    // token position. This removes the 512-byte synchronous H2D barrier from
    // layers 1..N while preserving the exact same device inputs.
    private static final AtomicLong ROPE_SHARED_UPLOADS = new AtomicLong();
    private static final AtomicLong ROPE_SHARED_REUSES = new AtomicLong();
    private static final AtomicLong ROPE_SHARED_H2D_NANOS = new AtomicLong();
    private static final AtomicLong ROPE_SHARED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong ROPE_SHARED_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong ROPE_SHARED_REALLOCATIONS = new AtomicLong();
    // V6.32.0 Qwen3-VL text continuation: physical KV position and logical
    // RoPE position diverge after the visual span. For generated text all four
    // IM-RoPE coordinates are equal, so standard NeoX RoPE at logical position
    // is exactly equivalent to rope_multi for that token.
    private static final AtomicLong MROPE_LOGICAL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong MROPE_LOGICAL_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong MROPE_LOGICAL_REJECTIONS = new AtomicLong();
    // V6.32.0 Qwen3-VL prompt IM-RoPE: distinct [t,x,y,z] tuples are
    // cached as tiny device trig tables and reused across all decoder layers.
    private static final AtomicLong MROPE_PREFILL_EXECUTIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_FAILURES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_TABLE_UPLOADS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_TABLE_REUSES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_TABLE_EVICTIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GPU_NANOS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_REJECTIONS = new AtomicLong();
    // V6.32.0 resident BatchN/microbatch prompt path. QKV stays in the shared
    // CUDA context; only microbatch attention output plus one exact K/V mirror
    // cross to host. This removes one sync/H2D/D2H boundary per prompt token.
    private static final AtomicLong MROPE_PREFILL_BATCH_CALLS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_TOKENS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_MICROBATCHES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_FALLBACKS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_CERTIFICATIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_REJECTIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_GPU_NANOS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_D2H_NANOS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_AVOIDED_H2D_BYTES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_AVOIDED_SYNC = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_RESIDENT_CALLS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_HOST_CALLS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_HOST_H2D_NANOS = new AtomicLong();
    // v6.54.41: wall-clock attribution for state allocation, KV restore,
    // resident workspace and execution. These are not CUDA kernel timings.
    private static final AtomicLong PREFILL_STATE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_RESTORE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_WORKSPACE_NANOS = new AtomicLong();
    private static final AtomicLong PREFILL_EXECUTION_NANOS = new AtomicLong();

    // V6.32.0 keeps the whole Stage2 attention batch device-resident until
    // Attention-O consumes it; only K/V cross to host for the exact mirror.
    private static final AtomicLong MROPE_PREFILL_BATCH_ATTN_RESIDENT_HANDOFFS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_ATTN_AVOIDED_D2H_BYTES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_ATTN_MATERIALIZATIONS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_BATCH_ATTN_MATERIALIZE_NANOS = new AtomicLong();
    // V6.32.0 true causal-GQA microbatch grid. M-RoPE remains token-table driven,
    // but KV append/QK/softmax/PV are four launches per microbatch instead of
    // a complete GQA graph per token.
    private static final AtomicLong MROPE_PREFILL_GRID_CALLS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_TOKENS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_MICROBATCHES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_FALLBACKS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_AVOIDED_TOKEN_GRAPHS = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_ROPE_BATCH_LAUNCHES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_AVOIDED_TOKEN_ROPE_LAUNCHES = new AtomicLong();
    private static final AtomicLong MROPE_PREFILL_GRID_ROPE_TABLE_UPLOADS = new AtomicLong();

    // V6.32.0: the resident Attention pipeline itself is now queued without an
    // explicit cuCtxSynchronize. The exact CPU K/V mirror D2H remains the
    // authoritative barrier. Metrics deliberately separate launch, explicit
    // sync and mirror D2H so wait inheritance is visible.
    private static final AtomicLong ATTENTION_NOSYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong ATTENTION_SYNC_DISPATCHES = new AtomicLong();
    private static final AtomicLong ATTENTION_SYNC_NANOS = new AtomicLong();
    private static final AtomicLong KV_MIRROR_D2H_CALLS = new AtomicLong();
    private static final AtomicLong KV_MIRROR_D2H_NANOS = new AtomicLong();
    private static final AtomicLong KV_MIRROR_D2H_BYTES = new AtomicLong();
    private static final AtomicLong KV_MIRROR_DIRTY_MARKS = new AtomicLong();
    private static final AtomicLong KV_MIRROR_CLEAN_COMMITS = new AtomicLong();
    private static final AtomicLong KV_MIRROR_CHECKPOINT_CANDIDATES = new AtomicLong();
    // V6.36.0: device-authoritative KV avoids a full host mirror during normal GPU inference.
    private static final AtomicLong GPU_KV_PRIMARY_COMMITS = new AtomicLong();
    private static final AtomicLong GPU_KV_HOST_MIRROR_SKIPS = new AtomicLong();
    private static final AtomicLong GPU_KV_GROW_D2D_BYTES = new AtomicLong();
    private static final AtomicLong GPU_KV_RELEASED_BYTES = new AtomicLong();
    private static final AtomicLong GPU_EPOCH_SEQUENCE = new AtomicLong();
    private static final AtomicLong GPU_EPOCH_COMMITS = new AtomicLong();
    private static final AtomicLong KV_SEED_API_CALLS = new AtomicLong();
    private static final AtomicLong ROPE_PRELOAD_API_CALLS = new AtomicLong();
    // V6.32.0 exact token-end KV checkpoint: 28 per-layer K/V mirrors are
    // staged device-to-device without blocking and materialized with one D2H.
    private static final AtomicLong TOKEN_CHECKPOINT_BEGINS = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_COMMITS = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_ABORTS = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_RECOVERIES = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_D2H_CALLS = new AtomicLong();
    // V6.32.0 separates device-drain wait from the physical host copy.
    // Previously cuMemcpyDtoH inherited all outstanding default-stream work,
    // making D2H look as expensive as the FFN even though the copy is tiny.
    private static final AtomicLong TOKEN_CHECKPOINT_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_D2H_NANOS = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_D2H_BYTES = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINT_AVOIDED_BARRIERS = new AtomicLong();
    private static final AtomicLong KV_STAGING_D2D_CALLS = new AtomicLong();
    private static final AtomicLong KV_STAGING_D2D_BYTES = new AtomicLong();
    private static final AtomicLong KV_STAGING_LAYERS = new AtomicLong();
    private static final AtomicLong DIRTY_BITMAP_PEAK = new AtomicLong();
    private static final ThreadLocal<Boolean> RECOVERY_TOKEN = ThreadLocal.withInitial(() -> Boolean.FALSE);
    // V6.32.0: a CUDA failure discovered inside an uncommitted resident token
    // cannot release resources and then continue the same token on host. Defer
    // permanent CUDA shutdown until the exact CPU replay has completed.
    private static final ThreadLocal<Throwable> DEFERRED_PRODUCTION_FAILURE = new ThreadLocal<>();

    private final PhoenixCudaF32Primitives cuda;
    // v6.54.48: one PTX sidecar shared by FP16 KV states; never paired with an F32 KV mirror.
    private PhoenixCudaFp16KvExperimental fp16;
    private boolean fp16GateChecked;
    private boolean fp16GatePassed;
    // v6.54.52: separately loaded, opt-in Flash warp. Certification precedes
    // state allocation; never switch mode in the middle of a resident KV state.
    private PhoenixCudaFlashWarp flashWarp;
    private PhoenixCudaFlashSplitKv flashSplitKv;
    private boolean flashGateChecked;
    private boolean flashGatePassed;
    private boolean flashPrefillGatePassed;
    private FlashDecodeMode flashDecodeMode = FlashDecodeMode.MATRIX;
    private int flashDecodeSplits;
    private static final int FLASH_SPLIT_MIN_POSITION = 1023;
    private enum FlashDecodeMode { MATRIX, WARP, SPLIT_KV }
    private static final AtomicLong FLASH_LAUNCHES = new AtomicLong();
    private static final AtomicLong FLASH_REJECTIONS = new AtomicLong();
    private final Map<KAILlamaBlockKVCache, State> states = new IdentityHashMap<>();
    private final Set<String> residentPrepCertifiedGeometries = new HashSet<>();
    private PhoenixCudaF32Primitives.Buffer sharedRopeCos;
    private PhoenixCudaF32Primitives.Buffer sharedRopeSin;
    private int sharedRopeHalf = -1;
    private int sharedRopePosition = Integer.MIN_VALUE;
    private int sharedRopeFreqBits = 0;
    // V6.32.0 bounded access-order cache.  IM-RoPE tables are tiny, but a
    // long-lived UI session can otherwise accumulate one table for every
    // distinct visual coordinate across prompts.  Bound the cache without
    // changing the one-upload/many-layer-reuse behavior inside a prompt.
    private final Map<MropeKey, MropeDeviceTable> sharedMropeTables =
            new LinkedHashMap<>(256, 0.75f, true);
    private MropePrefillBatchWorkspace mropePrefillBatchWorkspace;
    private ResidentPrefillAttention lastPrefillAttention;
    private long prefillAttentionGeneration;
    private TokenCheckpointBuffers tokenCheckpointBuffers;
    private TokenCheckpoint tokenCheckpoint;
    private final KAICudaRecoveryJournal recoveryJournal = new KAICudaRecoveryJournal();
    private final KAICudaCheckpointRing checkpointRing = new KAICudaCheckpointRing(KAICudaExecutionPolicy.checkpointRingCapacity());
    private boolean closed;
    private boolean failed;

    private KAICudaAttentionGqaRuntime() {
        cuda = KAICudaQ4KRuntime.openSharedAttentionPrimitives();
    }

    /** Physically validate the actual FP16 PTX path before selecting it for a GPU-primary context.
     * A failed test leaves the proven F32 route available; no FP16 state was committed. */
    private boolean fp16Eligible(KAILlamaBlockKVCache cache, KAILlamaTransformerBlockWeights w,
            boolean prefill, State previous) {
        if (previous != null) return previous.fp16;
        if (!KAICudaFp16KvPolicy.eligible(prefill, cache.gpuPrimary(), hostMirrorRequested(),
                Boolean.parseBoolean(System.getProperty("kai.cuda.kv.fp16.enabled", "true")),
                Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.grid.enabled", "true"))
                        && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.grid.disabled"),
                w.headCount(), w.kvHeadCount(), w.headDim())) return false;
        if (!fp16GateChecked) {
            fp16GateChecked = true;
            try {
                fp16 = PhoenixCudaFp16KvExperimental.open(cuda);
                double error = certifyFp16Pipeline(fp16);
                boolean numerical = Double.isFinite(error) && error <= 0.003;
                double relativeWall = numerical ? benchmarkFp16ToF32(fp16) : Double.POSITIVE_INFINITY;
                // Memory-pressure use cases can justify some kernel overhead,
                // but an unbounded regression must never be auto-promoted.
                fp16GatePassed = numerical && Double.isFinite(relativeWall) && relativeWall <= 3.0;
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-KV-FP16] stage=CERTIFY result=%s maxAbs=%.9g f16OverF32=%.3fx maxAllowed=3.000x mode=%s%n",
                        fp16GatePassed ? "PASS" : "REJECT", error, relativeWall,
                        fp16GatePassed ? "GPU_PRIMARY_MATRIX_CAUSAL" : "F32_FALLBACK");
            } catch (Throwable failure) {
                System.out.println("[KAI-CUDA-KV-FP16] stage=CERTIFY result=REJECT fallback=F32 reason="
                        + rootMessage(failure));
                fp16GatePassed = false;
            }
            if (!fp16GatePassed && fp16 != null) {
                try { cuda.synchronize(); } catch (Throwable ignored) { }
                try { fp16.close(); } catch (Throwable ignored) { }
                fp16 = null;
            }
            System.setProperty("kai.cuda.kv.fp16.certified", Boolean.toString(fp16GatePassed));
        }
        return fp16GatePassed;
    }

    /** End-to-end CUDA check: FP32->FP16 append, causal matrix attention, and
     * continuation decode at a nonzero position; compared with FP16 CPU oracle. */
    private double certifyFp16Pipeline(PhoenixCudaFp16KvExperimental half) {
        final int qHeads = 8, kvHeads = 2, dim = 128, capacity = 16, batch = 4;
        float[] q = new float[batch * qHeads * dim];
        float[] k = new float[batch * kvHeads * dim];
        float[] v = new float[k.length];
        for (int i = 0; i < q.length; i++) q[i] = (float)Math.sin(i * 0.071) * 0.15f;
        for (int i = 0; i < k.length; i++) {
            k[i] = (float)Math.cos(i * 0.113) * 0.12f;
            v[i] = (float)Math.sin(i * 0.137) * 0.12f;
        }
        short[] expectedK = new short[kvHeads * capacity * dim];
        short[] expectedV = new short[expectedK.length];
        double max = 0.0;
        try (PhoenixCudaF32Primitives.Buffer keys = half.allocateKvHalf(kvHeads, capacity, dim);
             PhoenixCudaF32Primitives.Buffer values = half.allocateKvHalf(kvHeads, capacity, dim)) {
            for (int start = 0; start < batch; ) {
                int n = start == 0 ? 2 : 1;
                float[] qb = java.util.Arrays.copyOfRange(q, start * qHeads * dim, (start + n) * qHeads * dim);
                float[] kb = java.util.Arrays.copyOfRange(k, start * kvHeads * dim, (start + n) * kvHeads * dim);
                float[] vb = java.util.Arrays.copyOfRange(v, start * kvHeads * dim, (start + n) * kvHeads * dim);
                KAICudaAttentionReference.append(expectedK, expectedV, kb, vb, start, n, capacity, kvHeads, dim);
                float[] reference = KAICudaAttentionReference.attentionFp16Online(qb, expectedK, expectedV,
                        start, n, capacity, qHeads, kvHeads, dim);
                try (PhoenixCudaF32Primitives.Buffer qd = cuda.upload(qb);
                     PhoenixCudaF32Primitives.Buffer kd = cuda.upload(kb);
                     PhoenixCudaF32Primitives.Buffer vd = cuda.upload(vb);
                     PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(n * qHeads * capacity);
                     PhoenixCudaF32Primitives.Buffer probabilities = cuda.allocateFloats(n * qHeads * capacity);
                     PhoenixCudaF32Primitives.Buffer out = cuda.allocateFloats(n * qHeads * dim)) {
                    half.appendBatch(kd, vd, keys, values, start, n, capacity, kvHeads, dim);
                    half.matrixCausalGqa(qd, keys, values, scores, probabilities, out,
                            start, n, capacity, qHeads, kvHeads, dim);
                    cuda.synchronize();
                    float[] got = new float[reference.length];
                    cuda.downloadInto(out, got, got.length);
                    for (int i = 0; i < got.length; i++) {
                        if (!Float.isFinite(got[i])) return Double.POSITIVE_INFINITY;
                        max = Math.max(max, Math.abs((double)reference[i] - got[i]));
                    }
                }
                start += n;
            }
        }
        return max;
    }

    /** Short CUDA A/B of the same causal microbatch geometry, outside the
     * production KV state. Return FP16/F32 wall ratio (smaller is better).
     * Reject severe slowdowns even if the FP16 numerical test passed. */
    private double benchmarkFp16ToF32(PhoenixCudaFp16KvExperimental half) {
        final int batch = 16, qHeads = 32, kvHeads = 8, dim = 128, capacity = 256;
        float[] q = new float[batch * qHeads * dim];
        float[] k = new float[batch * kvHeads * dim];
        float[] v = new float[k.length];
        for (int i = 0; i < q.length; i++) q[i] = (float)Math.sin(i * 0.079) * 0.1f;
        for (int i = 0; i < k.length; i++) {
            k[i] = (float)Math.cos(i * 0.091) * 0.1f;
            v[i] = (float)Math.sin(i * 0.109) * 0.1f;
        }
        long f16Ns = 0L, f32Ns = 0L;
        try (PhoenixCudaF32Primitives.Buffer query = cuda.upload(q);
             PhoenixCudaF32Primitives.Buffer keys = cuda.upload(k);
             PhoenixCudaF32Primitives.Buffer values = cuda.upload(v);
             PhoenixCudaF32Primitives.Buffer halfK = half.allocateKvHalf(kvHeads, capacity, dim);
             PhoenixCudaF32Primitives.Buffer halfV = half.allocateKvHalf(kvHeads, capacity, dim);
             PhoenixCudaF32Primitives.Buffer floatK = cuda.allocateFloats(kvHeads * capacity * dim);
             PhoenixCudaF32Primitives.Buffer floatV = cuda.allocateFloats(kvHeads * capacity * dim);
             PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(batch * qHeads * capacity);
             PhoenixCudaF32Primitives.Buffer probabilities = cuda.allocateFloats(batch * qHeads * capacity);
             PhoenixCudaF32Primitives.Buffer output = cuda.allocateFloats(batch * qHeads * dim)) {
            // Discard first iteration: PTX JIT, GPU clocks and lazy allocations.
            for (int iteration = 0; iteration < 4; iteration++) {
                long start = System.nanoTime();
                half.appendBatch(keys, values, halfK, halfV, 0, batch, capacity, kvHeads, dim);
                half.matrixCausalGqa(query, halfK, halfV, scores, probabilities, output,
                        0, batch, capacity, qHeads, kvHeads, dim);
                cuda.synchronize();
                long halfElapsed = System.nanoTime() - start;
                start = System.nanoTime();
                cuda.causalGqaPrefillMicroBatchNoSync(query, keys, values,
                        floatK, floatV, scores, probabilities, output,
                        0, batch, capacity, qHeads, kvHeads, dim);
                cuda.synchronize();
                long floatElapsed = System.nanoTime() - start;
                if (iteration > 0) {
                    f16Ns += halfElapsed;
                    f32Ns += floatElapsed;
                }
            }
        }
        return f32Ns > 0L ? f16Ns / (double)f32Ns : Double.POSITIVE_INFINITY;
    }

    /**
     * v6.54.54: certify prefill and decode independently, preserving the old
     * FP16 Matrix path whenever neither Flash backend is measurably faster.
     * Split-KV is optional: a PTX/JIT failure cannot disable prefill Flash.
     */
    private boolean flashEligible(boolean fp16Selected, KAILlamaTransformerBlockWeights w,
            State previous) {
        if (previous != null) return previous.flash;
        if (!fp16Selected || !KAICudaFlashPolicy.eligible(
                Boolean.parseBoolean(System.getProperty("kai.cuda.flash.enabled", "false")),
                Boolean.getBoolean("kai.cuda.flash.disabled"), w.headCount(), w.kvHeadCount(), w.headDim()))
            return false;
        if (!flashGateChecked) {
            flashGateChecked = true;
            double prefillRatio=Double.POSITIVE_INFINITY, warpDecodeRatio=Double.POSITIVE_INFINITY;
            double splitDecodeRatio=Double.POSITIVE_INFINITY, maxAbs=Double.POSITIVE_INFINITY;
            final double limit=KAICudaFlashPolicy.maxRatio();
            try {
                flashWarp = PhoenixCudaFlashWarp.open(cuda);
                maxAbs = certifyFlashWarp();
                boolean numerical = Double.isFinite(maxAbs) && maxAbs <= 0.003;
                if (numerical) {
                    prefillRatio=benchmarkFlashVsMatrix(128,16,256,"PREFILL_WARP",0);
                    warpDecodeRatio=benchmarkFlashVsMatrix(1535,1,2048,"DECODE_WARP",0);
                    flashPrefillGatePassed=Double.isFinite(prefillRatio) && prefillRatio<=limit;
                    if (Double.isFinite(warpDecodeRatio) && warpDecodeRatio<=limit)
                        flashDecodeMode=FlashDecodeMode.WARP;
                }
            } catch(Throwable error) {
                System.setProperty("kai.cuda.flash.lastFailure",rootMessage(error));
                System.out.println("[KAI-CUDA-FLASH] stage=WARP_CERT result=REJECT reason="+rootMessage(error));
            }
            // Split-KV is tested independently of the warp prefill decision.
            if (flashWarp!=null && Double.isFinite(maxAbs) && maxAbs<=0.003
                    && !Boolean.getBoolean("kai.cuda.flash.split.disabled")) {
                try {
                    flashSplitKv = PhoenixCudaFlashSplitKv.open(cuda);
                    double splitAbs = certifyFlashSplitKv();
                    if (Double.isFinite(splitAbs) && splitAbs <= 0.003) {
                        for (int partitions : new int[]{2,4,8}) {
                            double ratio=benchmarkFlashVsMatrix(1535,1,2048,
                                    "DECODE_SPLIT"+partitions,partitions);
                            if (Double.isFinite(ratio) && ratio < splitDecodeRatio) {
                                splitDecodeRatio=ratio;
                                flashDecodeSplits=partitions;
                            }
                        }
                        if (splitDecodeRatio<=limit && splitDecodeRatio<warpDecodeRatio)
                            flashDecodeMode=FlashDecodeMode.SPLIT_KV;
                    } else {
                        System.out.printf(Locale.ROOT,"[KAI-CUDA-FLASH-SPLIT] stage=NUMERICAL result=REJECT maxAbs=%.9g%n",splitAbs);
                    }
                } catch(Throwable error) {
                    System.setProperty("kai.cuda.flash.split.lastFailure",rootMessage(error));
                    System.out.println("[KAI-CUDA-FLASH-SPLIT] stage=CERTIFY result=REJECT reason="+rootMessage(error));
                }
            }
            flashGatePassed=flashPrefillGatePassed || flashDecodeMode!=FlashDecodeMode.MATRIX;
            double decodeRatio=flashDecodeMode==FlashDecodeMode.SPLIT_KV
                    ?splitDecodeRatio:flashDecodeMode==FlashDecodeMode.WARP?warpDecodeRatio:Double.POSITIVE_INFINITY;
            System.setProperty("kai.cuda.flash.maxAbs",String.format(Locale.ROOT,"%.9g",maxAbs));
            System.setProperty("kai.cuda.flash.prefillRatio",String.format(Locale.ROOT,"%.6f",prefillRatio));
            System.setProperty("kai.cuda.flash.decodeRatio",String.format(Locale.ROOT,"%.6f",decodeRatio));
            double selectedRatio=flashPrefillGatePassed && flashDecodeMode!=FlashDecodeMode.MATRIX
                    ?Math.max(prefillRatio,decodeRatio)
                    :flashPrefillGatePassed?prefillRatio:decodeRatio;
            System.setProperty("kai.cuda.flash.ratio",String.format(Locale.ROOT,"%.6f",selectedRatio));
            System.setProperty("kai.cuda.flash.prefillSelected",Boolean.toString(flashPrefillGatePassed));
            System.setProperty("kai.cuda.flash.decodeSelected",Boolean.toString(flashDecodeMode!=FlashDecodeMode.MATRIX));
            System.setProperty("kai.cuda.flash.decodeMode",flashDecodeMode.name());
            System.setProperty("kai.cuda.flash.decodeSplits",Integer.toString(flashDecodeMode==FlashDecodeMode.SPLIT_KV?flashDecodeSplits:0));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-FLASH] stage=CERTIFY result=%s maxAbs=%.9g prefillRatio=%.4fx decodeWarpRatio=%.4fx decodeSplitRatio=%.4fx maxAllowed=%.4fx prefill=%s decode=%s splits=%d%n",
                    flashGatePassed?"PASS":"REJECT",maxAbs,prefillRatio,warpDecodeRatio,splitDecodeRatio,limit,
                    flashPrefillGatePassed?"WARP_FLASH":"MATRIX",flashDecodeMode,flashDecodeMode==FlashDecodeMode.SPLIT_KV?flashDecodeSplits:0);
            if (flashDecodeMode!=FlashDecodeMode.SPLIT_KV && flashSplitKv!=null) {
                try {cuda.synchronize();flashSplitKv.close();} catch(Throwable ignored) { }
                flashSplitKv=null;
            }
            if (!flashGatePassed) {
                FLASH_REJECTIONS.incrementAndGet();
                // The current JVM's selector failed; opt-out avoids repeated JIT.
                System.setProperty("kai.cuda.flash.disabled","true");
                if (flashWarp!=null) {
                    try {cuda.synchronize();flashWarp.close();} catch(Throwable ignored) { }
                    flashWarp=null;
                }
            }
            System.setProperty("kai.cuda.flash.certified",Boolean.toString(flashGatePassed));
            System.setProperty("kai.cuda.flash.selected",Boolean.toString(flashGatePassed));
        }
        return flashGatePassed;
    }

    /** Distinct causal layouts: prefix, non-zero start, microbatch and decode. */
    private double certifyFlashWarp() {
        double maxAbs = 0.0;
        for (int[] c : new int[][]{{8,2,0,4},{8,2,17,1},{32,8,32,4},{32,8,71,1}}) {
            int qh = c[0], kvh = c[1], start = c[2], batch = c[3], dim = 128, capacity = 96;
            int fill = start + batch;
            float[] k = new float[fill * kvh * dim], v = new float[k.length];
            float[] q = new float[batch * qh * dim];
            for (int i = 0; i < k.length; i++) {
                k[i] = (float)Math.sin((i + 7) * 0.017) * 0.23f;
                v[i] = (float)Math.cos((i + 11) * 0.021) * 0.21f;
            }
            for (int i = 0; i < q.length; i++) q[i] = (float)Math.sin((i + 19) * 0.043) * 0.2f;
            short[] hk = new short[kvh * capacity * dim], hv = new short[hk.length];
            KAICudaAttentionReference.append(hk, hv, k, v, 0, fill, capacity, kvh, dim);
            float[] expected = KAICudaAttentionReference.attentionFp16Online(q, hk, hv,
                    start, batch, capacity, qh, kvh, dim);
            try (PhoenixCudaF32Primitives.Buffer keys = cuda.upload(k);
                 PhoenixCudaF32Primitives.Buffer values = cuda.upload(v);
                 PhoenixCudaF32Primitives.Buffer query = cuda.upload(q);
                 PhoenixCudaF32Primitives.Buffer kk = fp16.allocateKvHalf(kvh, capacity, dim);
                 PhoenixCudaF32Primitives.Buffer vv = fp16.allocateKvHalf(kvh, capacity, dim);
                 PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(batch*qh*capacity);
                 PhoenixCudaF32Primitives.Buffer probs = cuda.allocateFloats(batch*qh*capacity);
                 PhoenixCudaF32Primitives.Buffer matrix = cuda.allocateFloats(q.length);
                 PhoenixCudaF32Primitives.Buffer flash = cuda.allocateFloats(q.length)) {
                fp16.appendBatch(keys, values, kk, vv, 0, fill, capacity, kvh, dim);
                fp16.matrixCausalGqa(query, kk, vv, scores, probs, matrix,
                        start, batch, capacity, qh, kvh, dim);
                flashWarp.causalGqa(query, kk, vv, flash, start, batch, capacity, qh, kvh, dim);
                cuda.synchronize();
                float[] matrixHost = new float[q.length], flashHost = new float[q.length];
                cuda.downloadInto(matrix, matrixHost, q.length);
                cuda.downloadInto(flash, flashHost, q.length);
                for (int i = 0; i < expected.length; i++) {
                    if (!Float.isFinite(matrixHost[i]) || !Float.isFinite(flashHost[i]))
                        return Double.POSITIVE_INFINITY;
                    maxAbs = Math.max(maxAbs, Math.abs((double)expected[i] - matrixHost[i]));
                    maxAbs = Math.max(maxAbs, Math.abs((double)expected[i] - flashHost[i]));
                    maxAbs = Math.max(maxAbs, Math.abs((double)matrixHost[i] - flashHost[i]));
                }
            }
        }
        return maxAbs;
    }

    /** Independent physical oracle/matrix parity for the split reduction. */
    private double certifyFlashSplitKv() {
        double maxAbs=0.0;
        for (int[] c:new int[][]{{1023,1,1152,8,2,2},{1023,1,1152,32,8,4},
                {1535,1,2048,32,8,8},{1535,1,2048,32,8,2}}) {
            int start=c[0],batch=c[1],capacity=c[2],qh=c[3],kvh=c[4],splits=c[5],dim=128;
            float[] k=new float[(start+1)*kvh*dim],v=new float[k.length],q=new float[qh*dim];
            for(int i=0;i<k.length;i++){k[i]=(float)Math.sin((i+1)*.013)*.19f;v[i]=(float)Math.cos((i+5)*.023)*.21f;}
            for(int i=0;i<q.length;i++)q[i]=(float)Math.sin((i+3)*.037)*.22f;
            short[] hk=new short[capacity*kvh*dim],hv=new short[hk.length];
            KAICudaAttentionReference.append(hk,hv,k,v,0,start+1,capacity,kvh,dim);
            float[] expected=KAICudaAttentionReference.attentionFp16Online(q,hk,hv,start,1,capacity,qh,kvh,dim);
            try(PhoenixCudaF32Primitives.Buffer query=cuda.upload(q);
                PhoenixCudaF32Primitives.Buffer keys=cuda.upload(k);
                PhoenixCudaF32Primitives.Buffer values=cuda.upload(v);
                PhoenixCudaF32Primitives.Buffer kk=fp16.allocateKvHalf(kvh,capacity,dim);
                PhoenixCudaF32Primitives.Buffer vv=fp16.allocateKvHalf(kvh,capacity,dim);
                PhoenixCudaF32Primitives.Buffer scratch=cuda.allocateFloats(PhoenixCudaFlashSplitKv.scratchFloats(qh,splits));
                PhoenixCudaF32Primitives.Buffer out=cuda.allocateFloats(q.length);
                PhoenixCudaF32Primitives.Buffer matrix=cuda.allocateFloats(q.length);
                PhoenixCudaF32Primitives.Buffer scores=cuda.allocateFloats(qh*capacity);
                PhoenixCudaF32Primitives.Buffer probs=cuda.allocateFloats(qh*capacity)) {
                fp16.appendBatch(keys,values,kk,vv,0,start+1,capacity,kvh,dim);
                fp16.matrixCausalGqa(query,kk,vv,scores,probs,matrix,start,1,capacity,qh,kvh,dim);
                flashSplitKv.causalGqa(query,kk,vv,out,scratch,start,1,capacity,qh,kvh,dim,splits);
                cuda.synchronize();
                float[] actual=cuda.download(out,q.length), baseline=cuda.download(matrix,q.length);
                for(int i=0;i<actual.length;i++) {
                    if(!Float.isFinite(actual[i]) || !Float.isFinite(baseline[i]))return Double.POSITIVE_INFINITY;
                    maxAbs=Math.max(maxAbs,Math.abs((double)expected[i]-actual[i]));
                    maxAbs=Math.max(maxAbs,Math.abs((double)baseline[i]-actual[i]));
                }
            }
        }
        System.out.printf(Locale.ROOT,"[KAI-CUDA-FLASH-SPLIT] stage=NUMERICAL result=PASS maxAbs=%.9g%n",maxAbs);
        return maxAbs;
    }

    /** Same GPU, same K/V, same causal geometry; warm-up then alternating A/B. */
    private double benchmarkFlashVsMatrix(int start,int batch,int capacity,String phase,int partitions) {
        final int qh = 32, kvh = 8, dim = 128;
        float[] k = new float[(start + batch) * kvh * dim], v = new float[k.length];
        float[] q = new float[batch * qh * dim];
        for (int i = 0; i < k.length; i++) {
            k[i] = (float)Math.sin(i * 0.031) * 0.19f;
            v[i] = (float)Math.cos(i * 0.023) * 0.18f;
        }
        for (int i = 0; i < q.length; i++) q[i] = (float)Math.cos(i * 0.041) * 0.2f;
        long[] flashNs = new long[7], matrixNs = new long[7];
        try (PhoenixCudaF32Primitives.Buffer keys = cuda.upload(k);
             PhoenixCudaF32Primitives.Buffer values = cuda.upload(v);
             PhoenixCudaF32Primitives.Buffer query = cuda.upload(q);
             PhoenixCudaF32Primitives.Buffer kk = fp16.allocateKvHalf(kvh, capacity, dim);
             PhoenixCudaF32Primitives.Buffer vv = fp16.allocateKvHalf(kvh, capacity, dim);
             PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(batch * qh * capacity);
             PhoenixCudaF32Primitives.Buffer probs = cuda.allocateFloats(batch * qh * capacity);
             PhoenixCudaF32Primitives.Buffer out = cuda.allocateFloats(q.length);
             PhoenixCudaF32Primitives.Buffer scratch = partitions > 0 ?
                     cuda.allocateFloats(PhoenixCudaFlashSplitKv.scratchFloats(qh,partitions)) : null) {
            fp16.appendBatch(keys, values, kk, vv, 0, start + batch, capacity, kvh, dim);
            cuda.synchronize();
            for (int i = 0; i < 9; i++) {
                boolean flashFirst = (i & 1) == 0;
                for (int b = 0; b < 2; b++) {
                    boolean runFlash = (b == 0) == flashFirst;
                    long before = System.nanoTime();
                    if (runFlash && partitions>0) flashSplitKv.causalGqa(query,kk,vv,out,scratch,
                            start,batch,capacity,qh,kvh,dim,partitions);
                    else if (runFlash) flashWarp.causalGqa(query, kk, vv, out,
                            start, batch, capacity, qh, kvh, dim);
                    else fp16.matrixCausalGqa(query, kk, vv, scores, probs, out,
                            start, batch, capacity, qh, kvh, dim);
                    cuda.synchronize();
                    if (i >= 2) {
                        if (runFlash) flashNs[i-2] = System.nanoTime()-before;
                        else matrixNs[i-2] = System.nanoTime()-before;
                    }
                }
            }
        }
        java.util.Arrays.sort(flashNs);
        java.util.Arrays.sort(matrixNs);
        double ratio = matrixNs[3] > 0 ? flashNs[3] / (double)matrixNs[3] : Double.POSITIVE_INFINITY;
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-FLASH-AB] phase=%s batch=%d start=%d capacity=%d flashMedianMs=%.3f matrixMedianMs=%.3f ratio=%.4fx baselineScoreWorkspaceMiB=%.2f%n",
                phase, batch, start, capacity, flashNs[3]/1e6, matrixNs[3]/1e6, ratio,
                (2.0 * batch * qh * capacity * Float.BYTES)/1048576.0);
        return ratio;
    }

    /** Both the F32 and FP16 pipelines consume the same prepared/rotated QKV.
     * No separate F32 KV cache or FP16 dequantization workspace is retained. */
    private void fp16AttentionNoSync(PhoenixCudaF32Primitives.Buffer q,
            PhoenixCudaF32Primitives.Buffer k, PhoenixCudaF32Primitives.Buffer v,
            PhoenixCudaF32Primitives.Buffer cos, PhoenixCudaF32Primitives.Buffer sin,
            State state, PhoenixCudaF32Primitives.Buffer scores,
            PhoenixCudaF32Primitives.Buffer probabilities, PhoenixCudaF32Primitives.Buffer output,
            int position, int batch, int qHeads, int kvHeads, int dim, int ropeDims, boolean neox,
            boolean alreadyRotated, boolean prefillRoute) {
        if (!state.fp16 || fp16 == null) throw new IllegalStateException("FP16 CUDA state missing");
        if (!alreadyRotated) {
            if (batch != 1) throw new IllegalArgumentException("FP16 RoPE requires per-token table");
            cuda.ropeHeadsInPlaceNoSync(q, cos, sin, qHeads, dim, ropeDims, neox);
            cuda.ropeHeadsInPlaceNoSync(k, cos, sin, kvHeads, dim, ropeDims, neox);
        }
        fp16.appendBatch(k, v, state.kvK, state.kvV,
                position, batch, state.capacity, kvHeads, dim);
        FlashDecodeMode mode=prefillRoute ? (state.flashPrefill?FlashDecodeMode.WARP:FlashDecodeMode.MATRIX)
                :state.flashDecodeMode;
        if (mode==FlashDecodeMode.SPLIT_KV && position<FLASH_SPLIT_MIN_POSITION)
            mode=FlashDecodeMode.MATRIX; // small decode has insufficient KV parallelism
        if (mode!=FlashDecodeMode.MATRIX) {
            try {
                if (mode==FlashDecodeMode.SPLIT_KV) {
                    if (flashSplitKv==null || state.flashScratch==null)
                        throw new IllegalStateException("Split-KV Flash resources unavailable");
                    flashSplitKv.causalGqa(q,state.kvK,state.kvV,output,state.flashScratch,
                            position,batch,state.capacity,qHeads,kvHeads,dim,state.flashDecodeSplits);
                } else {
                    if (flashWarp==null) throw new IllegalStateException("Flash warp module unavailable");
                    flashWarp.causalGqa(q,state.kvK,state.kvV,output,
                            position,batch,state.capacity,qHeads,kvHeads,dim);
                }
                FLASH_LAUNCHES.incrementAndGet();
            } catch (Throwable error) {
                // A submitted CUDA operation must NEVER silently retry or
                // reinterpret the KV cache. Recovery owns full replay.
                System.setProperty("kai.cuda.flash.disabled","true");
                System.setProperty("kai.cuda.flash.lastFailure",rootMessage(error));
                throw error;
            }
        } else {
            fp16.matrixCausalGqa(q,state.kvK,state.kvV,scores,probabilities,output,
                    position,batch,state.capacity,qHeads,kvHeads,dim);
        }

    }

    public static boolean preDecodeWarmup(KAILlamaTransformerBlockWeights w) {
        if (w == null || !Boolean.getBoolean("kai.cuda.attention.gqa.certified")) return false;
        try { instance().warmupLocked(w); return true; }
        catch (Throwable failure) {
            System.out.println("[KAI-CUDA-ATTENTION-WARMUP] status=SKIP reason=" + rootMessage(failure));
            return false;
        }
    }

    public static boolean productionReady() {
        return Boolean.getBoolean("kai.cuda.attention.gqa.certified")
                && Boolean.getBoolean("kai.cuda.attention.pipeline.shadow.certified")
                && Boolean.getBoolean("kai.cuda.kv.storage.shadow.certified")
                && Boolean.getBoolean("kai.cuda.production.enabled")
                && !Boolean.getBoolean("kai.cuda.attention.gqa.disabled");
    }

    public static boolean residentReady(int position) {
        if (Boolean.TRUE.equals(RECOVERY_TOKEN.get())) return false;
        boolean residentSurface = productionReady()
                && Boolean.parseBoolean(System.getProperty("kai.cuda.qkvAttention.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.qkvAttention.resident.disabled");
        if (!residentSurface) return false;
        // V6.32.0 specialized-chain fast path: all Q4_K/Q6_K decoder types are
        // exact-context certified before preload and the complete resident chain
        // performs its own first-use numerical validations. Do not force six host
        // boundary tokens merely because isolated Attention crosses over at 16.
        if (anyQChainBypassReady()) {
            if (position + 1 < minGpuTokens()) {
                ANYQ_CHAIN_OVERRIDES.incrementAndGet();
                if (specializedChainBypassReady()) SPECIALIZED_CHAIN_OVERRIDES.incrementAndGet();
            }
            return true;
        }
        return position + 1 >= minGpuTokens();
    }

    /** V6.32.0: M-RoPE continuation may use the normal resident token chain
     * after the V6.32.0 logical-RoPE path has passed its CPU numerical gate. */
    static boolean mropeLogicalResidentReady() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.mrope.decode.enabled", "true"))
                && Boolean.getBoolean("kai.cuda.mrope.decode.certified")
                && Boolean.getBoolean("kai.cuda.mrope.decode.selected")
                && productionReady()
                && !Boolean.TRUE.equals(RECOVERY_TOKEN.get());
    }

    /**
     * V6.53.1 GPU-primary multimodal decode handoff.  Qwen3-VL prefill may leave
     * the complete causal history authoritative only in CUDA while the host KV
     * mirror intentionally remains empty/lazy.  In that state the first decode
     * token must continue from the resident per-layer state instead of entering
     * the CPU certification path (which would require a host replay first).
     */
    static boolean mropeDeviceContinuationReady(
            KAILlamaDecoderKVCache decoderCache, int position, KAILlamaDecoderWeights weights) {
        if (decoderCache == null || weights == null || position <= 0
                || decoderCache.layerCount() != weights.layerCount()
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.mrope.decode.enabled", "true"))
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.decodeHandoff.active", "false"))
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.decodeHandoff.stage2Reuse", "false"))
                || Boolean.TRUE.equals(RECOVERY_TOKEN.get())) return false;
        for (int i = 0; i < decoderCache.layerCount(); i++) {
            KAILlamaBlockKVCache block = decoderCache.layer(i);
            if (!block.gpuPrimary() || hostMirrorRequested()
                    || block.usedPositions() != position
                    || block.hostValidPositions() >= position) return false;
        }
        return prefillKvAlreadyResident(decoderCache, position, weights);
    }

    /** Per-layer equivalent used inside TransformerBlock without rebuilding history. */
    static boolean mropeDeviceContinuationReady(KAILlamaBlockKVCache cache, int position) {
        if (cache == null || position <= 0 || !cache.gpuPrimary() || hostMirrorRequested()
                || cache.usedPositions() != position || cache.hostValidPositions() >= position
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.mrope.decode.enabled", "true"))
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.decodeHandoff.active", "false"))
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.decodeHandoff.stage2Reuse", "false"))
                || Boolean.TRUE.equals(RECOVERY_TOKEN.get())) return false;
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || r.closed || r.failed) return false;
        synchronized (r) {
            State state = r.states.get(cache);
            return state != null && state.usedPositions == position;
        }
    }

    /**
     * V6.32.0 consumes grouped QKV directly from the production MatVec context.
     * The first use of each layer validates GPU bias/QK-norm against the exact CPU
     * formulation before this path becomes authoritative. Numerical rejection
     * falls back to the established host-QKV GPU path; a CUDA/context exception
     * disables production CUDA so the caller recomputes on CPU.
     */
    public static boolean executeResident(
            KAICudaQ4KRuntime.ResidentQkv resident,
            float[] qHost, float[] kHost, float[] vHost, float[] attentionOut,
            int position, KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (!residentReady(position) || resident == null || qHost == null || kHost == null
                || vHost == null || attentionOut == null || w == null || cpuCache == null) return false;
        try {
            noteResidencyOverride(position);
            return instance().executeResidentLocked(resident,qHost,kHost,vHost,attentionOut,position,position,w,cpuCache);
        } catch (Throwable failure) {
            FAILOVERS.incrementAndGet();
            System.out.println("[KAI-CUDA-QKV-ATTENTION-RESIDENT] FAILOVER=CPU reason=" + rootMessage(failure));
            publishMetrics();
            KAICudaQ4KRuntime.disableSharedProductionAfterFailure(failure);
            return false;
        }
    }

    /**
     * V6.32.0 resident Qwen3-VL continuation path. Physical KV position and
     * logical RoPE position remain independent while QKV, RoPE, GQA and the
     * downstream O/FFN chain stay on the shared CUDA stream. CPU remains the
     * permanent failover authority through the token-wide exact KV checkpoint.
     */
    public static boolean executeResidentLogicalRope(
            KAICudaQ4KRuntime.ResidentQkv resident,
            float[] qHost, float[] kHost, float[] vHost, float[] attentionOut,
            int physicalPosition, int logicalRopePosition,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        boolean deviceHandoff = mropeDeviceContinuationReady(cpuCache, physicalPosition);
        if (!(mropeLogicalResidentReady() || deviceHandoff) || !residentReady(physicalPosition) || resident == null
                || qHost == null || kHost == null || vHost == null || attentionOut == null
                || w == null || cpuCache == null || physicalPosition < 0 || logicalRopePosition < 0) return false;
        if (deviceHandoff) {
            System.setProperty("kai.cuda.mrope.decode.deviceHandoff", "true");
            System.setProperty("kai.cuda.mrope.decode.authority",
                    "GPU_PRIMARY_PREFILL_KV_CONTINUATION_V6.53.1");
        }
        try {
            noteResidencyOverride(physicalPosition);
            boolean ok = instance().executeResidentLocked(resident, qHost, kHost, vHost, attentionOut,
                    physicalPosition, logicalRopePosition, w, cpuCache);
            if (ok) {
                MROPE_LOGICAL_EXECUTIONS.incrementAndGet();
                System.setProperty("kai.cuda.mrope.decode.executions",
                        Long.toString(MROPE_LOGICAL_EXECUTIONS.get()));
                System.setProperty("kai.cuda.mrope.decode.residentChain", "true");
            }
            return ok;
        } catch (Throwable failure) {
            FAILOVERS.incrementAndGet();
            System.setProperty("kai.cuda.mrope.decode.selected", "false");
            System.setProperty("kai.cuda.mrope.decode.residentChain", "false");
            System.setProperty("kai.cuda.mrope.decode.runtimeFallback", "true");
            System.out.println("[KAI-CUDA-MROPE-RESIDENT] FAILOVER=CPU_FULL_TOKEN_REPLAY reason=" + rootMessage(failure));
            publishMetrics();
            abortTokenForCudaFailure("MROPE_RESIDENT layer=" + w.layer(), failure);
            return false;
        }
    }

    /**
     * Executes authoritative attention. On success, attentionOut is filled and
     * k is replaced with its GPU-RoPE result so the caller can append the exact
     * same K to the CPU failover mirror. On failure q/k remain safe for the CPU
     * path because rotated K is downloaded only after the complete GPU batch.
     */
    public static boolean execute(
            float[] q,
            float[] k,
            float[] v,
            float[] attentionOut,
            int position,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cpuCache) {
        if (!productionReady() || q == null || k == null || v == null || attentionOut == null
                || w == null || cpuCache == null) return false;
        int tokens = position + 1;
        if (tokens < minGpuTokens()) {
            SHORT_CONTEXT_CPU_SKIPS.incrementAndGet();
            return false;
        }
        try {
            noteResidencyOverride(position);
            return instance().executeLocked(q, k, v, attentionOut, position, position, w, cpuCache);
        } catch (Throwable failure) {
            FAILOVERS.incrementAndGet();
            try {
                KAICudaAttentionGqaRuntime r = INSTANCE;
                if (r != null) r.failed = true;
            } catch (Throwable ignored) { }
            System.out.println("[KAI-CUDA-ATTENTION-PRODUCTION] FAILOVER=CPU reason=" + rootMessage(failure));
            publishMetrics();
            // V6.32.0 shares the production MatVec context. A CUDA exception may
            // poison that shared context, so release all GPU production resources
            // and let the caller continue on the established CPU path.
            KAICudaQ4KRuntime.disableSharedProductionAfterFailure(failure);
            return false;
        }
    }


    /**
     * V6.32.0 authoritative Qwen3-VL continuation attention with distinct
     * physical KV and logical RoPE positions. This is valid for generated text
     * after a visual span because its IM-RoPE tuple is [p,p,p,p]. The caller
     * keeps CPU as numerical authority and may reject this path at any time.
     */
    public static boolean executeLogicalRope(
            float[] q, float[] k, float[] v, float[] attentionOut,
            int physicalPosition, int logicalRopePosition,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (Boolean.TRUE.equals(RECOVERY_TOKEN.get()) || !productionReady() || !Boolean.parseBoolean(System.getProperty(
                "kai.cuda.mrope.decode.enabled", "true"))
                || q == null || k == null || v == null || attentionOut == null
                || w == null || cpuCache == null || physicalPosition < 0 || logicalRopePosition < 0) return false;
        int tokens = physicalPosition + 1;
        if (tokens < minGpuTokens()) {
            SHORT_CONTEXT_CPU_SKIPS.incrementAndGet();
            return false;
        }
        try {
            noteResidencyOverride(physicalPosition);
            boolean ok = instance().executeLocked(q, k, v, attentionOut,
                    physicalPosition, logicalRopePosition, w, cpuCache);
            if (ok) {
                MROPE_LOGICAL_EXECUTIONS.incrementAndGet();
                System.setProperty("kai.cuda.mrope.decode.executions",
                        Long.toString(MROPE_LOGICAL_EXECUTIONS.get()));
            }
            return ok;
        } catch (Throwable failure) {
            FAILOVERS.incrementAndGet();
            System.setProperty("kai.cuda.mrope.decode.selected", "false");
            System.setProperty("kai.cuda.mrope.decode.runtimeFallback", "true");
            System.out.println("[KAI-CUDA-MROPE-DECODE] FAILOVER=CPU reason=" + rootMessage(failure));
            publishMetrics();
            KAICudaQ4KRuntime.disableSharedProductionAfterFailure(failure);
            return false;
        }
    }

    /**
     * V6.32.0 authoritative Qwen3-VL prompt IM-RoPE + causal GQA on CUDA.
     * q/k/v already contain projection+bias+Q/K head RMSNorm, exactly like the
     * V6.32.0 CPU prompt path.  The four-coordinate IM-RoPE table is generated
     * once per distinct tuple and reused across decoder layers.  On success k
     * is replaced by the exact GPU-rotated K so the CPU KV replay mirror stays
     * exact.
     */
    public static boolean executeMropePrefill(
            float[] q, float[] k, float[] v, float[] attentionOut,
            int physicalPosition, int[] mropePosition, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.prefill.mropeGqa.disabled")
                || (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.certified")
                    && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.selected"))
                || !productionReady() || q == null || k == null || v == null || attentionOut == null
                || mropePosition == null || mropePosition.length < 4
                || mropeSections == null || mropeSections.length < 4
                || w == null || cpuCache == null || physicalPosition < 0) return false;
        try {
            boolean needsGate = !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.certified");
            float[] rawK = needsGate ? k.clone() : null;
            float[] qRef = needsGate ? q.clone() : null;
            float[] kRef = needsGate ? k.clone() : null;
            float[] vRef = needsGate ? v.clone() : null;
            long started = System.nanoTime();
            boolean ok = instance().executeMropePrefillLocked(q, k, v, attentionOut,
                    physicalPosition, mropePosition, mropeSections, w, cpuCache);
            long elapsed = System.nanoTime() - started;
            if (ok && needsGate) {
                applyMropeHost(qRef, w.headCount(), w.headDim(), w.ropeDims(), mropePosition, mropeSections, w.ropeFreqBase());
                applyMropeHost(kRef, w.kvHeadCount(), w.headDim(), w.ropeDims(), mropePosition, mropeSections, w.ropeFreqBase());
                float[] expected = causalGqaHost(qRef, kRef, vRef, physicalPosition, w, cpuCache);
                double maxAbs = Math.max(maxAbs(expected, attentionOut), maxAbs(kRef, k));
                double maxRel = Math.max(maxRel(expected, attentionOut), maxRel(kRef, k));
                boolean pass = Double.isFinite(maxAbs) && Double.isFinite(maxRel) && (maxAbs <= 5e-4 || maxRel <= 5e-3);
                if (pass) MROPE_PREFILL_CERTIFICATIONS.incrementAndGet(); else MROPE_PREFILL_REJECTIONS.incrementAndGet();
                boolean selected = pass && Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.promote", "true"));
                System.setProperty("kai.cuda.prefill.mropeGqa.certified", Boolean.toString(pass));
                System.setProperty("kai.cuda.prefill.mropeGqa.selected", Boolean.toString(selected));
                System.setProperty("kai.cuda.prefill.mropeGqa.maxAbs", String.format(Locale.ROOT, "%.9g", maxAbs));
                System.setProperty("kai.cuda.prefill.mropeGqa.maxRel", String.format(Locale.ROOT, "%.9g", maxRel));
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-MROPE-PREFILL-CERT] layer=%d position=%d maxAbs=%.9g maxRel=%.9g RESULT=%s selected=%s stableBaseline=V6.32.0%n",
                        w.layer(), physicalPosition, maxAbs, maxRel, pass ? "PASS" : "REJECT", selected);
                if (!selected) {
                    System.arraycopy(rawK, 0, k, 0, k.length);
                    if (!pass) {
                        System.setProperty("kai.cuda.prefill.mropeGqa.disabled", "true");
                    }
                    publishMetrics();
                    return false;
                }
            }
            if (ok) {
                MROPE_PREFILL_EXECUTIONS.incrementAndGet();
                MROPE_PREFILL_GPU_NANOS.addAndGet(elapsed);
            }
            publishMetrics();
            return ok;
        } catch (Throwable failure) {
            MROPE_PREFILL_FAILURES.incrementAndGet();
            System.out.println("[KAI-CUDA-MROPE-PREFILL] FAILOVER=CPU layer=" + w.layer()
                    + " position=" + physicalPosition + " reason=" + rootMessage(failure));
            publishMetrics();
            return false;
        }
    }

    /**
     * V6.32.0 resident BatchN IM-RoPE/GQA. The Q4 projection workspace is
     * consumed in-place on the shared CUDA default stream. The path is gated
     * independently from the V6.32.0 token route because its synchronization
     * topology is different even though it reuses the same certified kernels.
     */
    public static boolean executeMropePrefillBatchResident(
            KAICudaQ4KRuntime.ResidentPrefillQkv resident, float[][] attentionOut,
            int startPosition, int[][] mropePositions, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (resident == null || attentionOut == null || mropePositions == null || w == null || cpuCache == null
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.batch.enabled", "true"))
                || Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.disabled")
                || (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.certified")
                    && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.selected"))
                || !productionReady()) return false;
        try {
            return instance().executeMropePrefillBatchResidentLocked(
                    resident, attentionOut, startPosition, mropePositions, mropeSections, w, cpuCache);
        } catch (Throwable failure) {
            MROPE_PREFILL_BATCH_FALLBACKS.incrementAndGet();
            MROPE_PREFILL_FAILURES.incrementAndGet();
            System.setProperty("kai.cuda.prefill.mropeGqa.batch.disabled", "true");
            System.setProperty("kai.cuda.prefill.mropeGqa.batch.lastFailure", rootMessage(failure));
            System.out.println("[KAI-CUDA-MROPE-PREFILL-BATCH] FAILOVER=HOST_RECOMPUTE layer=" + w.layer()
                    + " start=" + startPosition + " batch=" + resident.batch + " reason=" + rootMessage(failure));
            publishMetrics();
            return false;
        }
    }

    /**
     * v6.54.55: causal text-prefill in microbatches on the same CUDA stream.
     * Standard RoPE uses the model's pairing flag; IM-RoPE is NOT assumed.
     * A separate first-token numerical gate prevents promoting an unverified
     * geometry. Rejection leaves the host projections untouched so Stage2 can
     * replay them token by token, including the wide-head host KV mirror.
     */
    public static boolean executeTextPrefillBatchHost(
            float[][] q, float[][] k, float[][] v, float[][] attentionOut,
            int startPosition, KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cpuCache) {
        if (q == null || k == null || v == null || attentionOut == null || w == null
                || cpuCache == null || !productionReady()
                || !Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.textGqa.batch.enabled", "false"))
                || Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.disabled")
                || (Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.certified")
                    && !Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.selected"))) return false;
        try {
            if (!KAICudaTextBatchRopePlan.eligible(q.length,w.headDim(),w.ropeDims(),w.ropeFreqBase()))
                return false;
            int[][] positions = KAICudaTextBatchRopePlan.positions(startPosition,q.length);
            int[] sections = KAICudaTextBatchRopePlan.sections(w.ropeDims());
            return instance().executeMropePrefillBatchHostLocked(
                    q, k, v, attentionOut, startPosition, positions, sections, w, cpuCache, true);
        } catch (Throwable failure) {
            System.setProperty("kai.cuda.prefill.textGqa.batch.disabled", "true");
            System.setProperty("kai.cuda.prefill.textGqa.batch.lastFailure", rootMessage(failure));
            System.out.println("[KAI-CUDA-TEXT-PREFILL-BATCH] stage=FALLBACK mode=TOKEN_STAGE2 layer="
                    + w.layer() + " start=" + startPosition + " reason=" + rootMessage(failure));
            return false;
        }
    }

    /** V6.32.0 batched Stage2 for mixed Q4/Q6 projection sets that still materialize Q/K/V on host. */
    public static boolean executeMropePrefillBatchHost(
            float[][] q,float[][] k,float[][] v,float[][] attentionOut,
            int startPosition,int[][] mropePositions,int[] mropeSections,
            KAILlamaTransformerBlockWeights w,KAILlamaBlockKVCache cpuCache){
        if(q==null||k==null||v==null||attentionOut==null||mropePositions==null||w==null||cpuCache==null
                ||!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.batch.enabled","true"))
                ||Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.disabled")
                ||(Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.certified")&&!Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.selected"))
                ||!productionReady())return false;
        try{return instance().executeMropePrefillBatchHostLocked(q,k,v,attentionOut,startPosition,mropePositions,mropeSections,w,cpuCache,false);}
        catch(Throwable failure){
            MROPE_PREFILL_BATCH_FALLBACKS.incrementAndGet();MROPE_PREFILL_FAILURES.incrementAndGet();
            System.setProperty("kai.cuda.prefill.mropeGqa.batch.disabled","true");
            System.setProperty("kai.cuda.prefill.mropeGqa.batch.lastFailure",rootMessage(failure));
            System.out.println("[KAI-CUDA-MROPE-PREFILL-BATCH] FAILOVER=TOKEN_PATH layer="+w.layer()+" start="+startPosition+" batch="+q.length+" reason="+rootMessage(failure));
            publishMetrics();return false;
        }
    }

    private static void applyMropeHost(float[] vector,int heads,int headDim,int ropeDims,
            int[] position,int[] sections,float freqBase){
        int half=ropeDims/2,sectDims=sections[0]+sections[1]+sections[2]+sections[3];
        double thetaScale=Math.pow((double)freqBase,-2.0d/ropeDims);
        for(int h=0;h<heads;h++){
            int base=h*headDim;double theta=1.0d;
            for(int pair=0;pair<half;pair++){
                int sector=pair%sectDims,pos;
                if(sector%3==1&&sector<3*sections[1])pos=position[2];
                else if(sector%3==2&&sector<3*sections[2])pos=position[1];
                else if(sector%3==0&&sector<3*sections[0])pos=position[0];
                else pos=position[3];
                double angle=pos*theta,c=Math.cos(angle),sn=Math.sin(angle);
                float x0=vector[base+pair],x1=vector[base+half+pair];
                vector[base+pair]=(float)(x0*c-x1*sn);vector[base+half+pair]=(float)(x0*sn+x1*c);theta*=thetaScale;
            }
        }
    }

    private static float[] causalGqaHost(float[] q,float[] currentK,float[] currentV,int position,
            KAILlamaTransformerBlockWeights w,KAILlamaBlockKVCache cache){
        int qHeads=w.headCount(),kvHeads=w.kvHeadCount(),dim=w.headDim(),qPerKv=qHeads/kvHeads,tokens=position+1;
        float scale=(float)(1.0/Math.sqrt(dim));float[] out=new float[qHeads*dim];float[] score=new float[tokens];
        for(int qh=0;qh<qHeads;qh++){
            int kvh=qh/qPerKv,qBase=qh*dim,kBase=kvh*dim;float max=-Float.MAX_VALUE;
            for(int p=0;p<tokens;p++){
                double dot=0.0;for(int d=0;d<dim;d++){float kval=p==position?currentK[kBase+d]:cache.key(p,kvh,d);dot=Math.fma((double)q[qBase+d],(double)kval,dot);}float sc=(float)(dot*scale);score[p]=sc;if(sc>max)max=sc;
            }
            double den=0.0;for(int p=0;p<tokens;p++){float e=(float)Math.exp(score[p]-max);score[p]=e;den+=e;}float inv=(float)(1.0/den);
            for(int d=0;d<dim;d++){double sum=0.0;for(int p=0;p<tokens;p++){float vv=p==position?currentV[kBase+d]:cache.value(p,kvh,d);sum+=score[p]*inv*vv;}out[qBase+d]=(float)sum;}
        }
        return out;
    }

    /** Host oracle against the uncommitted new batch and the committed prefix. */
    private static float[] causalGqaHostBatch(float[] q,int position,int start,
            KAILlamaTransformerBlockWeights w,KAILlamaBlockKVCache cache,
            float[] keys,float[] values) {
        int qHeads=w.headCount(),kvHeads=w.kvHeadCount(),dim=w.headDim(),perKv=qHeads/kvHeads;
        int kvRows=kvHeads*dim;
        float scale=(float)(1.0/Math.sqrt(dim));
        float[] out=new float[qHeads*dim],scores=new float[position+1];
        for(int qh=0;qh<qHeads;qh++) {
            int kvh=qh/perKv,qOff=qh*dim,kvOff=kvh*dim;
            float maximum=-Float.MAX_VALUE;
            for(int p=0;p<=position;p++){
                double dot=0;
                for(int d=0;d<dim;d++){
                    float key=(p<start)?cache.key(p,kvh,d):keys[(p-start)*kvRows+kvOff+d];
                    dot=Math.fma((double)q[qOff+d],(double)key,dot);
                }
                scores[p]=(float)(dot*scale);
                maximum=Math.max(maximum,scores[p]);
            }
            double denominator=0;
            for(int p=0;p<=position;p++){
                scores[p]=(float)Math.exp(scores[p]-maximum);
                denominator+=scores[p];
            }
            float inv=(float)(1.0/denominator);
            for(int d=0;d<dim;d++){
                double sum=0;
                for(int p=0;p<=position;p++){
                    float value=(p<start)?cache.value(p,kvh,d):values[(p-start)*kvRows+kvOff+d];
                    sum+=(double)scores[p]*inv*value;
                }
                out[qOff+d]=(float)sum;
            }
        }
        return out;
    }

    static void noteMropeLogicalCertification(boolean pass, double maxAbs, double maxRel,
            double gpuMs, double cpuMs) {
        if (pass) MROPE_LOGICAL_CERTIFICATIONS.incrementAndGet();
        else MROPE_LOGICAL_REJECTIONS.incrementAndGet();
        double speedup = gpuMs > 0.0 ? cpuMs / gpuMs : 0.0;
        boolean selected = pass && Boolean.parseBoolean(System.getProperty(
                "kai.cuda.mrope.decode.promote", "true"));
        System.setProperty("kai.cuda.mrope.decode.certified", Boolean.toString(pass));
        System.setProperty("kai.cuda.mrope.decode.selected", Boolean.toString(selected));
        System.setProperty("kai.cuda.mrope.decode.maxAbs", String.format(Locale.ROOT, "%.9g", maxAbs));
        System.setProperty("kai.cuda.mrope.decode.maxRel", String.format(Locale.ROOT, "%.9g", maxRel));
        System.setProperty("kai.cuda.mrope.decode.gpu.ms", String.format(Locale.ROOT, "%.6f", gpuMs));
        System.setProperty("kai.cuda.mrope.decode.cpu.ms", String.format(Locale.ROOT, "%.6f", cpuMs));
        System.setProperty("kai.cuda.mrope.decode.speedup", String.format(Locale.ROOT, "%.6f", speedup));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-MROPE-DECODE-CERT] maxAbs=%.9g maxRel=%.9g gpu.ms=%.3f cpu.ms=%.3f speedup=%.3fx RESULT=%s selected=%s authority=CPU_TENSOR_REFERENCE_V6.32.0%n",
                maxAbs, maxRel, gpuMs, cpuMs, speedup, pass ? "PASS" : "REJECT", selected);
        publishMetrics();
    }

    private synchronized void warmupLocked(KAILlamaTransformerBlockWeights w) {
        if (closed || failed) return;
        int qHeads=w.headCount(), kvHeads=w.kvHeadCount(), dim=w.headDim(), ropeDims=w.ropeDims(), capacity=1;
        float[] qh=new float[qHeads*dim], kh=new float[kvHeads*dim], vh=new float[kvHeads*dim];
        for(int i=0;i<qh.length;i++) qh[i]=(float)(((i%31)-15)*0.005);
        for(int i=0;i<kh.length;i++) kh[i]=(float)(((i%23)-11)*0.006);
        for(int i=0;i<vh.length;i++) vh[i]=(float)(((i%19)-9)*0.004);
        float[] expectedQ=qh.clone(),expectedK=kh.clone(),expectedV=vh.clone();
        cpuPrepare(expectedQ,expectedK,expectedV,w);
        float[][] trig=ropeTable(0,ropeDims,w.ropeFreqBase());
        String prepKey=qHeads+"/"+kvHeads+"x"+dim+":qb="+(w.queryBiasInternal()!=null)+":kb="+(w.keyBiasInternal()!=null)+":vb="+(w.valueBiasInternal()!=null)+":qn="+(w.queryNormInternal()!=null)+":kn="+(w.keyNormInternal()!=null);
        try (PhoenixCudaF32Primitives.Buffer q=cuda.upload(qh);
             PhoenixCudaF32Primitives.Buffer k=cuda.upload(kh);
             PhoenixCudaF32Primitives.Buffer v=cuda.upload(vh);
             PhoenixCudaF32Primitives.Buffer qb=State.uploadOptional(cuda,w.queryBiasInternal());
             PhoenixCudaF32Primitives.Buffer kb=State.uploadOptional(cuda,w.keyBiasInternal());
             PhoenixCudaF32Primitives.Buffer vb=State.uploadOptional(cuda,w.valueBiasInternal());
             PhoenixCudaF32Primitives.Buffer qn=State.uploadOptional(cuda,w.queryNormInternal());
             PhoenixCudaF32Primitives.Buffer kn=State.uploadOptional(cuda,w.keyNormInternal());
             PhoenixCudaF32Primitives.Buffer c=cuda.upload(trig[0]);
             PhoenixCudaF32Primitives.Buffer sn=cuda.upload(trig[1]);
             PhoenixCudaF32Primitives.Buffer kvK=cuda.allocateFloats(kvHeads*capacity*dim);
             PhoenixCudaF32Primitives.Buffer kvV=cuda.allocateFloats(kvHeads*capacity*dim);
             PhoenixCudaF32Primitives.Buffer scores=cuda.allocateFloats(qHeads*capacity);
             PhoenixCudaF32Primitives.Buffer prob=cuda.allocateFloats(qHeads*capacity);
             PhoenixCudaF32Primitives.Buffer out=cuda.allocateFloats(qHeads*dim)) {
            if(!residentPrepCertifiedGeometries.contains(prepKey)){
                cuda.prepareQkvInPlace(q,k,v,qb,kb,vb,qn,kn,qHeads,kvHeads,dim,w.rmsEpsilon());
                float[] gotQ=new float[qh.length],gotK=new float[kh.length],gotV=new float[vh.length];
                cuda.downloadInto(q,gotQ,gotQ.length); cuda.downloadInto(k,gotK,gotK.length); cuda.downloadInto(v,gotV,gotV.length);
                double ma=Math.max(maxAbs(expectedQ,gotQ),Math.max(maxAbs(expectedK,gotK),maxAbs(expectedV,gotV)));
                double mr=Math.max(maxRel(expectedQ,gotQ),Math.max(maxRel(expectedK,gotK),maxRel(expectedV,gotV)));
                boolean ok=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=5e-4||mr<=5e-3);
                if(ok) residentPrepCertifiedGeometries.add(prepKey);
                else System.setProperty("kai.cuda.qkvAttention.resident.disabled","true");
                System.out.printf(Locale.ROOT,"[KAI-CUDA-QKV-ATTENTION-WARM-CERT] geometry=%s maxAbs=%.9g maxRel=%.9g RESULT=%s scope=OUTSIDE_DECODE_WINDOW%n",prepKey,ma,mr,ok?"PASS":"REJECT");
            }
            // Re-upload raw Q/K because prepareQkvInPlace mutates them; pipeline
            // warmup remains a pure first-touch operation with no model state.
            cuda.copyFrom(qh,q); cuda.copyFrom(kh,k); cuda.copyFrom(vh,v);
            cuda.attentionGqaPipeline(q,k,v,c,sn,kvK,kvV,scores,prob,out,0,capacity,qHeads,kvHeads,dim,ropeDims,w.ropeNeox());
        }
        System.out.println("[KAI-CUDA-ATTENTION-WARMUP] status=READY scope=OUTSIDE_DECODE_WINDOW prepCertified="+residentPrepCertifiedGeometries.contains(prepKey));
    }

    /**
     * v6.54.56 diagnostic-only readback of sparse historical GPU KV rows.
     * The CUDA layout is [kvHead][capacity][headDim]. On FP16 states the
     * selected row is unpacked to F32 before comparing with the F32 host mirror.
     * No device state or CPU cache content is modified.
     */
    private void traceWideDeviceKvPrefix(State state, KAILlamaBlockKVCache cache,
            int position, KAILlamaTransformerBlockWeights w) {
        int valid = Math.min(position, cache.hostValidPositions());
        KAIQwen3WideCudaTrace.event("KV_PREFIX_BEGIN", w.layer(), position,
                "hostValid=" + cache.hostValidPositions()
                + " deviceUsed=" + state.usedPositions
                + " kvFormat=" + (state.fp16 ? "FP16" : "FP32")
                + " capacity=" + state.capacity);
        if (valid != position || state.usedPositions != position) {
            KAIQwen3WideCudaTrace.event("KV_PREFIX_UNAVAILABLE", w.layer(), position,
                    "result=SKIP_NONMATCHING_PREFIX");
            return;
        }
        int dim = state.dim;
        // Reuse one staging pair per selected row to keep the diagnostic small.
        try (PhoenixCudaF32Primitives.Buffer unpackedK = state.fp16 ? cuda.allocateFloats(dim) : null;
             PhoenixCudaF32Primitives.Buffer unpackedV = state.fp16 ? cuda.allocateFloats(dim) : null;
             PhoenixCudaF32Primitives.Buffer halfK = state.fp16 ? cuda.allocateBytes((long)dim * Short.BYTES) : null;
             PhoenixCudaF32Primitives.Buffer halfV = state.fp16 ? cuda.allocateBytes((long)dim * Short.BYTES) : null) {
            for (int p : KAIQwen3WideCudaTrace.samplePositions(position)) {
                for (int head : KAIQwen3WideCudaTrace.sampleHeads(state.kvHeads)) {
                    long baseElements = ((long)head * state.capacity + p) * dim;
                    float[] gpuKey = new float[dim], gpuValue = new float[dim];
                    if (state.fp16) {
                        long sourceOffset = baseElements * Short.BYTES;
                        cuda.copyDeviceToDeviceAsyncBytes(state.kvK, sourceOffset,
                                halfK, 0L, (long)dim * Short.BYTES);
                        cuda.copyDeviceToDeviceAsyncBytes(state.kvV, sourceOffset,
                                halfV, 0L, (long)dim * Short.BYTES);
                        fp16.unpackFloats(halfK, unpackedK, dim);
                        fp16.unpackFloats(halfV, unpackedV, dim);
                        cuda.synchronize();
                        cuda.downloadInto(unpackedK, gpuKey, dim);
                        cuda.downloadInto(unpackedV, gpuValue, dim);
                    } else {
                        int offset = Math.toIntExact(baseElements);
                        try (PhoenixCudaF32Primitives.Buffer gpuK = cuda.slice(state.kvK, offset, dim);
                             PhoenixCudaF32Primitives.Buffer gpuV = cuda.slice(state.kvV, offset, dim)) {
                            cuda.downloadInto(gpuK, gpuKey, dim);
                            cuda.downloadInto(gpuV, gpuValue, dim);
                        }
                    }
                    float[] hostKey = new float[dim], hostValue = new float[dim];
                    for (int d = 0; d < dim; d++) {
                        hostKey[d] = cache.key(p, head, d);
                        hostValue[d] = cache.value(p, head, d);
                    }
                    KAIQwen3WideCudaTrace.log("KV_PREFIX_SAMPLE", w.layer(), p,
                            "DEVICE_K_VS_HOST", KAIQwen3WideCudaTrace.compare(
                                    gpuKey, hostKey, dim), "kvHead=" + head
                                    + " format=" + (state.fp16 ? "FP16" : "FP32"));
                    KAIQwen3WideCudaTrace.log("KV_PREFIX_SAMPLE", w.layer(), p,
                            "DEVICE_V_VS_HOST", KAIQwen3WideCudaTrace.compare(
                                    gpuValue, hostValue, dim), "kvHead=" + head
                                    + " format=" + (state.fp16 ? "FP16" : "FP32"));
                }
            }
        }
    }

    private synchronized boolean executeLocked(
            float[] q, float[] k, float[] v, float[] attentionOut, int position, int ropePosition,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (closed || failed) return false;
        int qHeads = w.headCount(), kvHeads = w.kvHeadCount(), dim = w.headDim();
        if (q.length != qHeads * dim || k.length != kvHeads * dim || v.length != kvHeads * dim
                || attentionOut.length != qHeads * dim || cpuCache.usedPositions() != position) {
            throw new IllegalArgumentException("CUDA GQA runtime shape/cache mismatch");
        }
        State state = ensureState(cpuCache, position, w);
        int devicePositionsBeforePrepare = state.usedPositions;
        prepareStateForPosition(state, cpuCache, position);
        if (w.headCount() * w.headDim() != w.embeddingSize()
                && KAIQwen3WideCudaTrace.firstGpuKv(w, w.layer())) {
            KAIQwen3WideCudaTrace.event("KV_PREFIX_PROVENANCE", w.layer(), position,
                    "devicePositionsBeforePrepare=" + devicePositionsBeforePrepare
                    + " devicePositionsAfterPrepare=" + state.usedPositions
                    + " hostValid=" + cpuCache.hostValidPositions()
                    + " route=" + (devicePositionsBeforePrepare == position
                            ? "GPU_STATE_REUSED" : "HOST_MIRROR_BOOTSTRAP"));
            // Instrument the PREVIOUS KV prefix before this token is appended.
            // Compare a few device F16/F32 rows against the existing host
            // mirror without changing the cache, attention or fallback policy.
            try {
                traceWideDeviceKvPrefix(state, cpuCache, position, w);
            } catch (Throwable diagnosticFailure) {
                KAIQwen3WideCudaTrace.event("DEVICE_KV_DIAGNOSTIC_ERROR",
                        w.layer(), position, "type=" + diagnosticFailure.getClass().getSimpleName());
            }
        }

        ensureSharedRope(ropePosition, w.ropeDims(), w.ropeFreqBase());
        long t = System.nanoTime();
        cuda.copyFrom(q, state.q);
        cuda.copyFrom(k, state.k);
        cuda.copyFrom(v, state.v);
        long h2d = System.nanoTime() - t;
        H2D_NANOS.addAndGet(h2d);
        long inputBytes = ((long)q.length + k.length + v.length) * Float.BYTES;
        INPUT_H2D_BYTES.addAndGet(inputBytes);

        t = System.nanoTime();
        if (state.fp16) {
            fp16AttentionNoSync(state.q, state.k, state.v, sharedRopeCos, sharedRopeSin,
                    state, state.scores, state.probabilities, state.attention,
                    position, 1, qHeads, kvHeads, dim, w.ropeDims(), w.ropeNeox(), false, false);
        } else {
            cuda.attentionGqaPipelineNoSync(
                    state.q, state.k, state.v, sharedRopeCos, sharedRopeSin,
                    state.kvK, state.kvV, state.scores, state.probabilities, state.attention,
                    position, state.capacity, qHeads, kvHeads, dim, w.ropeDims(), w.ropeNeox());
        }
        PIPELINE_NANOS.addAndGet(System.nanoTime() - t);
        ATTENTION_NOSYNC_DISPATCHES.incrementAndGet();
        t = System.nanoTime();
        cuda.synchronize();
        ATTENTION_SYNC_NANOS.addAndGet(System.nanoTime() - t);
        ATTENTION_SYNC_DISPATCHES.incrementAndGet();
        if (w.headCount() * w.headDim() != w.embeddingSize()
                && KAIQwen3WideCudaTrace.firstGpuRope(w, w.layer())) {
            try {
                float[] gpuQ = new float[q.length], gpuK = new float[k.length];
                cuda.downloadInto(state.q, gpuQ, gpuQ.length);
                cuda.downloadInto(state.k, gpuK, gpuK.length);
                float[] cpuQ = q.clone(), cpuK = k.clone();
                KAIDecodeWorkspace.ropeByHeadInPlace(cpuQ, qHeads, dim,
                        w.ropeDims(), ropePosition, w.ropeFreqBase(), w.ropeNeox());
                KAIDecodeWorkspace.ropeByHeadInPlace(cpuK, kvHeads, dim,
                        w.ropeDims(), ropePosition, w.ropeFreqBase(), w.ropeNeox());
                KAIQwen3WideCudaTrace.log("DECODE_DEVICE_ROPE", w.layer(), position,
                        "ROTATED_Q_GPU_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                gpuQ, cpuQ, dim), "ropePosition=" + ropePosition);
                KAIQwen3WideCudaTrace.log("DECODE_DEVICE_ROPE", w.layer(), position,
                        "ROTATED_K_GPU_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                gpuK, cpuK, dim), "ropePosition=" + ropePosition);
                KAIQwen3WideCudaTrace.event("DECODE_GPU_BACKEND", w.layer(), position,
                        "kvFormat=" + (state.fp16 ? "FP16" : "FP32")
                        + " flashDecode=" + state.flashDecodeMode
                        + " splits=" + state.flashDecodeSplits
                        + " kvCapacity=" + state.capacity
                        + " hostValidBeforeCommit=" + cpuCache.hostValidPositions());
            } catch (Throwable diagnosticFailure) {
                KAIQwen3WideCudaTrace.event("DEVICE_ROPE_DIAGNOSTIC_ERROR",
                        w.layer(), position, "type=" + diagnosticFailure.getClass().getSimpleName());
            }
        }

        // Only the block output and rotated K return to the host. Scores,
        // probabilities and historical KV remain GPU-resident.
        boolean needHostK = !cpuCache.gpuPrimary() || hostMirrorRequested() || ropePosition != position
                || (w.headCount() * w.headDim() != w.embeddingSize());
        float[] rotatedK = needHostK ? new float[k.length] : null;
        t = System.nanoTime();
        cuda.downloadInto(state.attention, attentionOut, attentionOut.length);
        if (needHostK) cuda.downloadInto(state.k, rotatedK, rotatedK.length);
        D2H_NANOS.addAndGet(System.nanoTime() - t);
        OUTPUT_D2H_BYTES.addAndGet(((long)attentionOut.length + (needHostK ? rotatedK.length : 0)) * Float.BYTES);
        if (needHostK) System.arraycopy(rotatedK, 0, k, 0, k.length);
        else GPU_KV_HOST_MIRROR_SKIPS.incrementAndGet();
        state.usedPositions = position + 1;
        EXECUTIONS.incrementAndGet();
        publishMetrics();
        return true;
    }

    /**
     * v6.54.58: first-use fallback gate for Qwen3 Wide with GPU-resident FP16 KV.
     * Called ONLY after the original F32 CPU reference rejected a GPU result.
     * A positive verdict requires (1) Flash-vs-Matrix parity on the SAME actual
     * device FP16 KV, (2) parity with an independent CPU oracle reconstructed
     * from that exact device KV, and (3) representational consistency with the
     * F32 host failover mirror. No threshold is relaxed; unsafe/unavailable
     * checks reject, leaving the exact pre-existing CPU result authoritative.
     */
    static WideFp16Gate validateWideFp16FirstUse(float[] gpuOutput, int position,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache hostCache) {
        try {
            KAICudaAttentionGqaRuntime runtime = INSTANCE;
            if (runtime == null || runtime.closed || runtime.failed)
                return WideFp16Gate.rejected("CUDA_RUNTIME_UNAVAILABLE");
            return runtime.validateWideFp16FirstUseLocked(gpuOutput, position, w, hostCache);
        } catch (Throwable failure) {
            // Any CUDA failure invalidates the shared context. Unlike a pure
            // numerical layer rejection, a real driver failure must fail closed.
            KAICudaAttentionGqaRuntime runtime = INSTANCE;
            if (runtime != null) runtime.failed = true;
            KAICudaQ4KRuntime.disableSharedProductionAfterFailure(failure);
            return WideFp16Gate.rejected("CUDA_GATE_EXCEPTION_" + failure.getClass().getSimpleName());
        }
    }

    record WideFp16Gate(boolean passed, double matrixMaxAbs, double matrixMaxRel,
                        double oracleMaxAbs, double oracleMaxRel, double kvMaxAbs,
                        String reason) {
        static WideFp16Gate rejected(String reason) {
            return new WideFp16Gate(false, Double.NaN, Double.NaN, Double.NaN,
                    Double.NaN, Double.NaN, reason);
        }
    }

    private synchronized WideFp16Gate validateWideFp16FirstUseLocked(float[] gpuOutput,
            int position, KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache hostCache) {
        State state = states.get(hostCache);
        if (state == null || !state.fp16 || fp16 == null || state.usedPositions != position + 1
                || hostCache.usedPositions() != position + 1
                || hostCache.hostValidPositions() < position + 1
                || state.qHeads != w.headCount() || state.kvHeads != w.kvHeadCount()
                || state.dim != w.headDim() || gpuOutput.length != state.qHeads * state.dim)
            return WideFp16Gate.rejected("FP16_KV_OR_HOST_MIRROR_NOT_READY");

        int width = state.qHeads * state.dim;
        float[] matrixOutput = new float[width];
        // Preserve live state.attention, state.q, and device KV: only a separate
        // temporary matrix output is written by this independent A/B test.
        try (PhoenixCudaF32Primitives.Buffer matrixOut = cuda.allocateFloats(width);
             PhoenixCudaF32Primitives.Buffer matrixScores = cuda.allocateFloats(state.qHeads * state.capacity);
             PhoenixCudaF32Primitives.Buffer matrixProb = cuda.allocateFloats(state.qHeads * state.capacity)) {
            fp16.matrixCausalGqa(state.q, state.kvK, state.kvV,
                    matrixScores, matrixProb, matrixOut, position, 1, state.capacity,
                    state.qHeads, state.kvHeads, state.dim);
            cuda.synchronize();
            cuda.downloadInto(matrixOut, matrixOutput, width);
        }
        double matrixAbs = maxAbs(gpuOutput, matrixOutput);
        double matrixRel = maxRel(gpuOutput, matrixOutput);
        if (!KAIWideAttentionPrecisionGate.withinAttentionTolerance(matrixAbs, matrixRel))
            return new WideFp16Gate(false, matrixAbs, matrixRel,
                    Double.NaN, Double.NaN, Double.NaN, "FLASH_MATRIX_MISMATCH");

        // Download the actual FP16 KV, not a synthetic half-precision copy of
        // the CPU host cache. The latter could hide a bad CUDA prefill write.
        int headElements = Math.multiplyExact(state.usedPositions, state.dim);
        int kvElements = Math.multiplyExact(Math.multiplyExact(state.kvHeads, state.capacity), state.dim);
        short[] keys = new short[kvElements], values = new short[kvElements];
        float[] unpackK = new float[headElements], unpackV = new float[headElements];
        float[] qActual = new float[width];
        cuda.downloadInto(state.q, qActual, width);
        double largestKvError = 0.0;
        boolean kvConsistent = true;
        try (PhoenixCudaF32Primitives.Buffer packedK = cuda.allocateBytes((long) headElements * Short.BYTES);
             PhoenixCudaF32Primitives.Buffer packedV = cuda.allocateBytes((long) headElements * Short.BYTES);
             PhoenixCudaF32Primitives.Buffer decodedK = cuda.allocateFloats(headElements);
             PhoenixCudaF32Primitives.Buffer decodedV = cuda.allocateFloats(headElements)) {
            for (int h = 0; h < state.kvHeads; h++) {
                long off = (long) h * state.capacity * state.dim * Short.BYTES;
                long count = (long) headElements * Short.BYTES;
                cuda.copyDeviceToDeviceAsyncBytes(state.kvK, off, packedK, 0L, count);
                cuda.copyDeviceToDeviceAsyncBytes(state.kvV, off, packedV, 0L, count);
                fp16.unpackFloats(packedK, decodedK, headElements);
                fp16.unpackFloats(packedV, decodedV, headElements);
                cuda.synchronize();
                cuda.downloadInto(decodedK, unpackK, headElements);
                cuda.downloadInto(decodedV, unpackV, headElements);
                for (int p = 0; p <= position; p++) {
                    int row = p * state.dim;
                    int dst = (h * state.capacity + p) * state.dim;
                    for (int d = 0; d < state.dim; d++) {
                        int index = row + d;
                        float key = unpackK[index], value = unpackV[index];
                        float hostKey = hostCache.key(p, h, d), hostValue = hostCache.value(p, h, d);
                        if (!KAIWideAttentionPrecisionGate.fitsFp16Storage(key, hostKey)
                                || !KAIWideAttentionPrecisionGate.fitsFp16Storage(value, hostValue))
                            kvConsistent = false;
                        if (Float.isFinite(key) && Float.isFinite(hostKey))
                            largestKvError = Math.max(largestKvError, Math.abs((double) key - hostKey));
                        if (Float.isFinite(value) && Float.isFinite(hostValue))
                            largestKvError = Math.max(largestKvError, Math.abs((double) value - hostValue));
                        keys[dst + d] = Float.floatToFloat16(key);
                        values[dst + d] = Float.floatToFloat16(value);
                    }
                }
            }
        }
        if (!kvConsistent)
            return new WideFp16Gate(false, matrixAbs, matrixRel,
                    Double.NaN, Double.NaN, largestKvError, "DEVICE_HOST_KV_DRIFT");

        float[] reference = KAICudaAttentionReference.attentionFp16Online(qActual, keys, values,
                position, 1, state.capacity, state.qHeads, state.kvHeads, state.dim);
        double oracleAbs = maxAbs(gpuOutput, reference);
        double oracleRel = maxRel(gpuOutput, reference);
        boolean pass = KAIWideAttentionPrecisionGate.canPromoteFp16(
                state.fp16, kvConsistent, matrixAbs, matrixRel, oracleAbs, oracleRel);
        return new WideFp16Gate(pass, matrixAbs, matrixRel, oracleAbs, oracleRel,
                largestKvError, pass ? "FP16_DEVICE_PARITY" : "FP16_ORACLE_MISMATCH");
    }

    private synchronized boolean executeMropePrefillLocked(
            float[] q, float[] k, float[] v, float[] attentionOut, int position,
            int[] mropePosition, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (closed || failed) return false;
        int qHeads = w.headCount(), kvHeads = w.kvHeadCount(), dim = w.headDim();
        if (q.length != qHeads * dim || k.length != kvHeads * dim || v.length != kvHeads * dim
                || attentionOut.length != qHeads * dim || cpuCache.usedPositions() != position)
            throw new IllegalArgumentException("CUDA IM-RoPE GQA runtime shape/cache mismatch");
        State state = ensureState(cpuCache, position, w);
        prepareStateForPosition(state, cpuCache, position);
        MropeDeviceTable trig = ensureSharedMrope(mropePosition, mropeSections,
                w.ropeDims(), w.ropeFreqBase());

        long t = System.nanoTime();
        cuda.copyFrom(q, state.q);
        cuda.copyFrom(k, state.k);
        cuda.copyFrom(v, state.v);
        long h2d = System.nanoTime() - t;
        H2D_NANOS.addAndGet(h2d);
        INPUT_H2D_BYTES.addAndGet(((long)q.length + k.length + v.length) * Float.BYTES);

        t = System.nanoTime();
        // IM-RoPE is NeoX pairing (first half against second half), independent
        // of the text model's ordinary ropeNeox flag.
        if (state.fp16) {
            fp16AttentionNoSync(state.q, state.k, state.v, trig.cos, trig.sin,
                    state, state.scores, state.probabilities, state.attention,
                    position, 1, qHeads, kvHeads, dim, w.ropeDims(), true, false, false);
        } else {
            cuda.attentionGqaPipelineNoSync(
                    state.q, state.k, state.v, trig.cos, trig.sin,
                    state.kvK, state.kvV, state.scores, state.probabilities, state.attention,
                    position, state.capacity, qHeads, kvHeads, dim, w.ropeDims(), true);
        }
        PIPELINE_NANOS.addAndGet(System.nanoTime() - t);
        ATTENTION_NOSYNC_DISPATCHES.incrementAndGet();
        t = System.nanoTime();
        cuda.synchronize();
        ATTENTION_SYNC_NANOS.addAndGet(System.nanoTime() - t);
        ATTENTION_SYNC_DISPATCHES.incrementAndGet();

        boolean needHostK = !cpuCache.gpuPrimary() || hostMirrorRequested();
        float[] rotatedK = needHostK ? new float[k.length] : null;
        t = System.nanoTime();
        cuda.downloadInto(state.attention, attentionOut, attentionOut.length);
        if (needHostK) cuda.downloadInto(state.k, rotatedK, rotatedK.length);
        D2H_NANOS.addAndGet(System.nanoTime() - t);
        OUTPUT_D2H_BYTES.addAndGet(((long)attentionOut.length + (needHostK ? rotatedK.length : 0)) * Float.BYTES);
        if (needHostK) System.arraycopy(rotatedK, 0, k, 0, k.length);
        else GPU_KV_HOST_MIRROR_SKIPS.incrementAndGet();
        state.usedPositions = position + 1;
        EXECUTIONS.incrementAndGet();
        return true;
    }

    private synchronized boolean executeMropePrefillBatchResidentLocked(
            KAICudaQ4KRuntime.ResidentPrefillQkv resident, float[][] attentionOut,
            int startPosition, int[][] mropePositions, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (closed || failed) return false;
        int batch=resident.batch, qHeads=w.headCount(), kvHeads=w.kvHeadCount(), dim=w.headDim();
        int qRows=Math.multiplyExact(qHeads,dim), kvRows=Math.multiplyExact(kvHeads,dim);
        validateMropeBatch(batch,qRows,kvRows,attentionOut,startPosition,mropePositions,mropeSections,resident.qRows,resident.kRows,resident.vRows,cpuCache);
        final boolean trace=Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.vram.trace","true"));
        final long[] before=trace?cuda.deviceMemoryBytes():null;
        long mark=System.nanoTime();
        State state=ensureState(cpuCache,Math.addExact(startPosition,batch-1),w,true);
        long stateNs=System.nanoTime()-mark;
        mark=System.nanoTime();
        prepareStateForPosition(state,cpuCache,startPosition);
        long restoreNs=System.nanoTime()-mark;
        mark=System.nanoTime();
        MropePrefillBatchWorkspace ws=ensureMropePrefillBatchWorkspace(batch,qRows,kvRows,qHeads,state.capacity,false,state.flashPrefill);
        long wsNs=System.nanoTime()-mark;
        PREFILL_STATE_NANOS.addAndGet(stateNs);
        PREFILL_RESTORE_NANOS.addAndGet(restoreNs);
        PREFILL_WORKSPACE_NANOS.addAndGet(wsNs);
        final long[] after=trace?cuda.deviceMemoryBytes():null;
        if(trace)System.out.printf(Locale.ROOT,
            "[KAI-CUDA-PREFILL-PREP] layer=%d batch=%d start=%d kvCapacity=%d kvMiB=%.2f workspaceMiB=%.2f hostUploads=%s stateMs=%.3f restoreMs=%.3f workspaceMs=%.3f vramFreeBeforeMiB=%.1f vramFreeAfterMiB=%.1f%n",
            w.layer(),batch,startPosition,state.capacity,state.kvBytes()/1048576.0,ws.deviceBytes()/1048576.0,false,
            stateNs/1e6,restoreNs/1e6,wsNs/1e6,freeMiB(before),freeMiB(after));
        try(PhoenixCudaF32Primitives.Buffer qAll=cuda.alias(resident.q);
            PhoenixCudaF32Primitives.Buffer kAll=cuda.alias(resident.k);
            PhoenixCudaF32Primitives.Buffer vAll=cuda.alias(resident.v)) {
            MROPE_PREFILL_BATCH_RESIDENT_CALLS.incrementAndGet();
            long executionStart=System.nanoTime();
            try { return executeMropePrefillBatchBuffersLocked(qAll,kAll,vAll,null,null,null,
                    attentionOut,startPosition,mropePositions,mropeSections,w,cpuCache,state,ws,true,false);
            } finally { recordPrefillExecution(w.layer(),batch,executionStart,trace); }
        }
    }

    private synchronized boolean executeMropePrefillBatchHostLocked(
            float[][] q, float[][] k, float[][] v, float[][] attentionOut,
            int startPosition, int[][] mropePositions, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache, boolean textMode) {
        if (closed || failed) return false;
        int batch=q.length,qHeads=w.headCount(),kvHeads=w.kvHeadCount(),dim=w.headDim();
        int qRows=Math.multiplyExact(qHeads,dim),kvRows=Math.multiplyExact(kvHeads,dim);
        validateMropeBatch(batch,qRows,kvRows,attentionOut,startPosition,mropePositions,mropeSections,qRows,kvRows,kvRows,cpuCache);
        if(k.length!=batch||v.length!=batch)throw new IllegalArgumentException("host IM-RoPE BatchN qkv batch mismatch");
        final boolean trace=Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.vram.trace","true"));
        final long[] before=trace?cuda.deviceMemoryBytes():null;
        long mark=System.nanoTime();
        State state=ensureState(cpuCache,Math.addExact(startPosition,batch-1),w,true);
        long stateNs=System.nanoTime()-mark;
        mark=System.nanoTime();
        prepareStateForPosition(state,cpuCache,startPosition);
        long restoreNs=System.nanoTime()-mark;
        mark=System.nanoTime();
        MropePrefillBatchWorkspace ws=ensureMropePrefillBatchWorkspace(batch,qRows,kvRows,qHeads,state.capacity,true,state.flashPrefill);
        long wsNs=System.nanoTime()-mark;
        PREFILL_STATE_NANOS.addAndGet(stateNs);
        PREFILL_RESTORE_NANOS.addAndGet(restoreNs);
        PREFILL_WORKSPACE_NANOS.addAndGet(wsNs);
        final long[] after=trace?cuda.deviceMemoryBytes():null;
        if(trace)System.out.printf(Locale.ROOT,
            "[KAI-CUDA-PREFILL-PREP] layer=%d batch=%d start=%d kvCapacity=%d kvMiB=%.2f workspaceMiB=%.2f hostUploads=%s stateMs=%.3f restoreMs=%.3f workspaceMs=%.3f vramFreeBeforeMiB=%.1f vramFreeAfterMiB=%.1f%n",
            w.layer(),batch,startPosition,state.capacity,state.kvBytes()/1048576.0,ws.deviceBytes()/1048576.0,true,
            stateNs/1e6,restoreNs/1e6,wsNs/1e6,freeMiB(before),freeMiB(after));
        for(int b=0;b<batch;b++){
            if(q[b]==null||q[b].length!=qRows||k[b]==null||k[b].length!=kvRows||v[b]==null||v[b].length!=kvRows)
                throw new IllegalArgumentException("host IM-RoPE BatchN qkv row mismatch");
            System.arraycopy(q[b],0,ws.hostRawQ,b*qRows,qRows);
            System.arraycopy(k[b],0,ws.hostRawK,b*kvRows,kvRows);
            System.arraycopy(v[b],0,ws.hostRawV,b*kvRows,kvRows);
        }
        float[] qRef=q[0].clone(),kRef=k[0].clone(),vRef=v[0].clone();
        long h2dStart=System.nanoTime();
        cuda.copyFrom(ws.hostRawQ,ws.qUpload);cuda.copyFrom(ws.hostRawK,ws.kUpload);cuda.copyFrom(ws.hostRawV,ws.vUpload);
        long h2d=System.nanoTime()-h2dStart;
        if(!textMode)MROPE_PREFILL_BATCH_HOST_H2D_NANOS.addAndGet(h2d);
        H2D_NANOS.addAndGet(h2d);
        INPUT_H2D_BYTES.addAndGet((long)batch*(qRows+2L*kvRows)*Float.BYTES);
        if(!textMode)MROPE_PREFILL_BATCH_HOST_CALLS.incrementAndGet();
        long executionStart=System.nanoTime();
        try { return executeMropePrefillBatchBuffersLocked(ws.qUpload,ws.kUpload,ws.vUpload,qRef,kRef,vRef,
                attentionOut,startPosition,mropePositions,mropeSections,w,cpuCache,state,ws,false,textMode);
        } finally { recordPrefillExecution(w.layer(),batch,executionStart,trace); }
    }

    private void validateMropeBatch(int batch,int qRows,int kvRows,float[][] attentionOut,int startPosition,
            int[][] mropePositions,int[] mropeSections,int actualQRows,int actualKRows,int actualVRows,KAILlamaBlockKVCache cpuCache){
        if(batch<=0||startPosition<0||actualQRows!=qRows||actualKRows!=kvRows||actualVRows!=kvRows
                ||attentionOut.length!=batch||mropePositions.length!=batch||mropeSections==null||mropeSections.length!=4
                ||cpuCache.usedPositions()!=startPosition)throw new IllegalArgumentException("IM-RoPE BatchN shape/cache mismatch");
        for(int i=0;i<batch;i++)if(attentionOut[i]==null||attentionOut[i].length!=qRows
                ||mropePositions[i]==null||mropePositions[i].length!=4)throw new IllegalArgumentException("IM-RoPE BatchN row mismatch");
    }

    private boolean executeMropePrefillBatchBuffersLocked(
            PhoenixCudaF32Primitives.Buffer qAll,PhoenixCudaF32Primitives.Buffer kAll,PhoenixCudaF32Primitives.Buffer vAll,
            float[] suppliedQRef,float[] suppliedKRef,float[] suppliedVRef,float[][] attentionOut,
            int startPosition,int[][] mropePositions,int[] mropeSections,KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cpuCache,State state,MropePrefillBatchWorkspace ws,
            boolean residentInput,boolean textMode){
        int batch=attentionOut.length,qHeads=w.headCount(),kvHeads=w.kvHeadCount(),dim=w.headDim();
        int qRows=qHeads*dim,kvRows=kvHeads*dim;
        int maxTables=Math.max(64,Integer.getInteger("kai.cuda.prefill.mropeGqa.maxCachedTables",2048));
        int requested=Math.max(1,Integer.getInteger("kai.cuda.prefill.mropeGqa.microBatch",128));
        int microBatch=Math.min(batch,Math.min(requested,maxTables));
        boolean needsBatchGate=!Boolean.getBoolean(textMode
                ? "kai.cuda.prefill.textGqa.batch.certified" : "kai.cuda.prefill.mropeGqa.batch.certified");
        float[] qRef=suppliedQRef,kRef=suppliedKRef,vRef=suppliedVRef;
        lastPrefillAttention=null;
        long started=System.nanoTime();
        if(needsBatchGate&&qRef==null){
            qRef=new float[qRows];kRef=new float[kvRows];vRef=new float[kvRows];
            try(PhoenixCudaF32Primitives.Buffer qs=cuda.slice(qAll,0,qRows);
                PhoenixCudaF32Primitives.Buffer ks=cuda.slice(kAll,0,kvRows);
                PhoenixCudaF32Primitives.Buffer vs=cuda.slice(vAll,0,kvRows)){
                cuda.downloadInto(qs,qRef,qRows);cuda.downloadInto(ks,kRef,kvRows);cuda.downloadInto(vs,vRef,kvRows);
            }
        }
        cuda.prepareQkvBatchInPlaceNoSync(qAll,kAll,vAll,state.qBias,state.kBias,state.vBias,state.qNorm,state.kNorm,
                batch,qHeads,kvHeads,dim,w.rmsEpsilon());
        long queueStart=System.nanoTime();
        boolean gridEnabled=textMode || (Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.grid.enabled","true"))
                &&!Boolean.getBoolean("kai.cuda.prefill.mropeGqa.grid.disabled"));
        try{
            for(int base=0;base<batch;base+=microBatch){
                int count=Math.min(microBatch,batch-base);
                if(gridEnabled){
                    // V6.32.0: one Q and one K IM-RoPE launch per microbatch.
                    // The complete prompt trig matrix is uploaded once per resident
                    // workspace and reused by all decoder layers.
                    ensureMropeBatchTables(ws,mropePositions,mropeSections,w.ropeDims(),w.ropeFreqBase());
                    int half=w.ropeDims()/2;
                    try(PhoenixCudaF32Primitives.Buffer qMb=cuda.slice(qAll,base*qRows,count*qRows);
                        PhoenixCudaF32Primitives.Buffer kMb=cuda.slice(kAll,base*kvRows,count*kvRows);
                        PhoenixCudaF32Primitives.Buffer cosMb=cuda.slice(ws.mropeCos,base*half,count*half);
                        PhoenixCudaF32Primitives.Buffer sinMb=cuda.slice(ws.mropeSin,base*half,count*half)){
                        cuda.mropeHeadsBatchInPlaceNoSync(qMb,cosMb,sinMb,count,qHeads,dim,w.ropeDims(),textMode ? w.ropeNeox() : true);
                        cuda.mropeHeadsBatchInPlaceNoSync(kMb,cosMb,sinMb,count,kvHeads,dim,w.ropeDims(),textMode ? w.ropeNeox() : true);
                    }
                    if(!textMode)MROPE_PREFILL_GRID_ROPE_BATCH_LAUNCHES.addAndGet(2L);
                    if(!textMode)MROPE_PREFILL_GRID_AVOIDED_TOKEN_ROPE_LAUNCHES.addAndGet(Math.max(0L,2L*count-2L));
                    try(PhoenixCudaF32Primitives.Buffer qMb=cuda.slice(qAll,base*qRows,count*qRows);
                        PhoenixCudaF32Primitives.Buffer kMb=cuda.slice(kAll,base*kvRows,count*kvRows);
                        PhoenixCudaF32Primitives.Buffer vMb=cuda.slice(vAll,base*kvRows,count*kvRows);
                        PhoenixCudaF32Primitives.Buffer scoreMb=state.flashPrefill?null:cuda.slice(ws.scores,0,count*qHeads*state.capacity);
                        PhoenixCudaF32Primitives.Buffer probMb=state.flashPrefill?null:cuda.slice(ws.probabilities,0,count*qHeads*state.capacity);
                        PhoenixCudaF32Primitives.Buffer outMb=cuda.slice(ws.attentionAll,base*qRows,count*qRows)){
                        if (state.fp16) {
                            fp16AttentionNoSync(qMb,kMb,vMb,null,null,state,scoreMb,probMb,outMb,
                                    startPosition+base,count,qHeads,kvHeads,dim,w.ropeDims(),textMode ? w.ropeNeox() : true,true,true);
                        } else {
                            cuda.causalGqaPrefillMicroBatchNoSync(qMb,kMb,vMb,state.kvK,state.kvV,scoreMb,probMb,outMb,
                                    startPosition+base,count,state.capacity,qHeads,kvHeads,dim);
                        }
                    }
                    if(!textMode)MROPE_PREFILL_GRID_MICROBATCHES.incrementAndGet();
                    if(!textMode)MROPE_PREFILL_GRID_TOKENS.addAndGet(count);
                    if(!textMode)MROPE_PREFILL_GRID_AVOIDED_TOKEN_GRAPHS.addAndGet(count);
                    ATTENTION_NOSYNC_DISPATCHES.addAndGet(count);
                }else{
                    for(int local=0;local<count;local++){
                        int b=base+local,position=startPosition+b;
                        MropeDeviceTable trig=ensureSharedMrope(mropePositions[b],mropeSections,w.ropeDims(),w.ropeFreqBase());
                        try(PhoenixCudaF32Primitives.Buffer qTok=cuda.slice(qAll,b*qRows,qRows);
                            PhoenixCudaF32Primitives.Buffer kTok=cuda.slice(kAll,b*kvRows,kvRows);
                            PhoenixCudaF32Primitives.Buffer vTok=cuda.slice(vAll,b*kvRows,kvRows);
                            PhoenixCudaF32Primitives.Buffer scoreTok=state.flashPrefill?null:cuda.slice(ws.scores,local*qHeads*state.capacity,qHeads*state.capacity);
                            PhoenixCudaF32Primitives.Buffer probTok=state.flashPrefill?null:cuda.slice(ws.probabilities,local*qHeads*state.capacity,qHeads*state.capacity);
                            PhoenixCudaF32Primitives.Buffer outTok=cuda.slice(ws.attentionAll,b*qRows,qRows)){
                            if (state.fp16) {
                                fp16AttentionNoSync(qTok,kTok,vTok,trig.cos,trig.sin,state,scoreTok,probTok,outTok,
                                        position,1,qHeads,kvHeads,dim,w.ropeDims(),textMode ? w.ropeNeox() : true,false,true);
                            } else {
                                cuda.attentionGqaPipelineNoSync(qTok,kTok,vTok,trig.cos,trig.sin,state.kvK,state.kvV,
                                        scoreTok,probTok,outTok,position,state.capacity,qHeads,kvHeads,dim,w.ropeDims(),textMode ? w.ropeNeox() : true);
                            }
                        }
                        ATTENTION_NOSYNC_DISPATCHES.incrementAndGet();
                    }
                }
                if(!textMode)MROPE_PREFILL_BATCH_MICROBATCHES.incrementAndGet();
            }
            if(gridEnabled&&!textMode)MROPE_PREFILL_GRID_CALLS.incrementAndGet();
        }catch(Throwable gridFailure){
            if(gridEnabled&&!textMode){
                MROPE_PREFILL_GRID_FALLBACKS.incrementAndGet();
                System.setProperty("kai.cuda.prefill.mropeGqa.grid.disabled","true");
                System.setProperty("kai.cuda.prefill.mropeGqa.grid.lastFailure",rootMessage(gridFailure));
            }
            throw gridFailure;
        }
        PIPELINE_NANOS.addAndGet(System.nanoTime()-queueStart);

        // V6.36.0: once the batch gate is certified, GPU-primary contexts keep
        // K/V exclusively on device.  The first numerical gate still downloads
        // K/V because it needs an exact CPU comparison.
        boolean keepHostKv = !cpuCache.gpuPrimary() || hostMirrorRequested() || needsBatchGate
                || (textMode && w.headCount()*w.headDim()!=w.embeddingSize());
        if (keepHostKv) {
            long kvD2hStart=System.nanoTime();
            cuda.downloadInto(kAll,ws.hostK,Math.multiplyExact(batch,kvRows));
            cuda.downloadInto(vAll,ws.hostV,Math.multiplyExact(batch,kvRows));
            long kvD2h=System.nanoTime()-kvD2hStart;
            if(!textMode)MROPE_PREFILL_BATCH_D2H_NANOS.addAndGet(kvD2h);D2H_NANOS.addAndGet(kvD2h);
            OUTPUT_D2H_BYTES.addAndGet((long)batch*2L*kvRows*Float.BYTES);
        } else {
            GPU_KV_HOST_MIRROR_SKIPS.addAndGet(batch);
        }

        if(needsBatchGate){
            float[] gotAttention=new float[qRows];
            try(PhoenixCudaF32Primitives.Buffer firstAttention=cuda.slice(ws.attentionAll,0,qRows)){
                long certD2hStart=System.nanoTime();
                cuda.downloadInto(firstAttention,gotAttention,qRows);
                long certD2h=System.nanoTime()-certD2hStart;
                if(!textMode)MROPE_PREFILL_BATCH_D2H_NANOS.addAndGet(certD2h);D2H_NANOS.addAndGet(certD2h);
                OUTPUT_D2H_BYTES.addAndGet((long)qRows*Float.BYTES);
            }
            cpuPrepare(qRef,kRef,vRef,w);
            if (textMode) {
                KAICudaTextBatchRopePlan.rotate(qRef,qHeads,dim,w.ropeDims(),startPosition,w.ropeFreqBase(),w.ropeNeox());
                KAICudaTextBatchRopePlan.rotate(kRef,kvHeads,dim,w.ropeDims(),startPosition,w.ropeFreqBase(),w.ropeNeox());
            } else {
                applyMropeHost(qRef,qHeads,dim,w.ropeDims(),mropePositions[0],mropeSections,w.ropeFreqBase());
                applyMropeHost(kRef,kvHeads,dim,w.ropeDims(),mropePositions[0],mropeSections,w.ropeFreqBase());
            }
            float[] expected=causalGqaHost(qRef,kRef,vRef,startPosition,w,cpuCache);
            float[] gotK=new float[kvRows];System.arraycopy(ws.hostK,0,gotK,0,kvRows);
            double maxAbs=Math.max(maxAbs(expected,gotAttention),maxAbs(kRef,gotK));
            double maxRel=Math.max(maxRel(expected,gotAttention),maxRel(kRef,gotK));
            if (textMode && batch > 1) {
                // Validate the LAST token too: this crosses every microbatch
                // boundary and detects causal layout/position errors which a
                // first-token-only check cannot see. No KV cache commit yet.
                int tail=batch-1;
                float[] tailQ=new float[qRows],tailK=new float[kvRows],tailV=new float[kvRows];
                System.arraycopy(ws.hostRawQ,tail*qRows,tailQ,0,qRows);
                System.arraycopy(ws.hostRawK,tail*kvRows,tailK,0,kvRows);
                System.arraycopy(ws.hostRawV,tail*kvRows,tailV,0,kvRows);
                cpuPrepare(tailQ,tailK,tailV,w);
                KAICudaTextBatchRopePlan.rotate(tailQ,qHeads,dim,w.ropeDims(),startPosition+tail,w.ropeFreqBase(),w.ropeNeox());
                KAICudaTextBatchRopePlan.rotate(tailK,kvHeads,dim,w.ropeDims(),startPosition+tail,w.ropeFreqBase(),w.ropeNeox());
                float[] tailExpected=causalGqaHostBatch(tailQ,startPosition+tail,startPosition,
                        w,cpuCache,ws.hostK,ws.hostV);
                float[] tailGot=new float[qRows];
                try(PhoenixCudaF32Primitives.Buffer last=cuda.slice(ws.attentionAll,tail*qRows,qRows)) {
                    cuda.downloadInto(last,tailGot,qRows);
                }
                float[] tailGotK=new float[kvRows];
                System.arraycopy(ws.hostK,tail*kvRows,tailGotK,0,kvRows);
                maxAbs=Math.max(maxAbs,Math.max(maxAbs(tailExpected,tailGot),maxAbs(tailK,tailGotK)));
                maxRel=Math.max(maxRel,Math.max(maxRel(tailExpected,tailGot),maxRel(tailK,tailGotK)));
            }
            double tolerance = state.fp16 ? 0.006 : 5e-4;
            boolean pass=Double.isFinite(maxAbs)&&Double.isFinite(maxRel)
                    &&(maxAbs<=tolerance || maxRel<=(state.fp16?0.01:5e-3));
            boolean selected=pass&&Boolean.parseBoolean(System.getProperty(
                    textMode ? "kai.cuda.prefill.textGqa.batch.promote"
                             : "kai.cuda.prefill.mropeGqa.batch.promote", "true"));
            if(!textMode){if(pass)MROPE_PREFILL_BATCH_CERTIFICATIONS.incrementAndGet();else MROPE_PREFILL_BATCH_REJECTIONS.incrementAndGet();}
            String gatePrefix=textMode ? "kai.cuda.prefill.textGqa.batch" : "kai.cuda.prefill.mropeGqa.batch";
            System.setProperty(gatePrefix+".certified",Boolean.toString(pass));
            System.setProperty(gatePrefix+".selected",Boolean.toString(selected));
            System.setProperty(gatePrefix+".maxAbs",String.format(Locale.ROOT,"%.9g",maxAbs));
            System.setProperty(gatePrefix+".maxRel",String.format(Locale.ROOT,"%.9g",maxRel));
            System.out.printf(Locale.ROOT,"[%s] layer=%d batch=%d microBatch=%d input=%s ropeNeox=%s maxAbs=%.9g maxRel=%.9g RESULT=%s selected=%s%n",
                    textMode ? "KAI-CUDA-TEXT-PREFILL-BATCH-CERT" : "KAI-CUDA-MROPE-PREFILL-BATCH-CERT",
                    w.layer(),batch,microBatch,residentInput?"RESIDENT_QKV":"HOST_BATCH",w.ropeNeox(),maxAbs,maxRel,pass?"PASS":"REJECT",selected);
            if(!selected){if(!pass)System.setProperty(gatePrefix+".disabled","true");publishMetrics();return false;}
        }
        if (keepHostKv) {
            float[] rowK=ws.rowK,rowV=ws.rowV;
            for(int b=0;b<batch;b++){
                System.arraycopy(ws.hostK,b*kvRows,rowK,0,kvRows);System.arraycopy(ws.hostV,b*kvRows,rowV,0,kvRows);
                cpuCache.append(startPosition+b,rowK,rowV);
            }
        } else {
            for (int b=0;b<batch;b++) {
                cpuCache.appendDeviceResident(startPosition+b);
                noteDeviceKvCommit();
            }
        }
        state.usedPositions=startPosition+batch;
        long elapsed=System.nanoTime()-started;
        if(!textMode){MROPE_PREFILL_BATCH_CALLS.incrementAndGet();MROPE_PREFILL_BATCH_TOKENS.addAndGet(batch);}
        if(!textMode){MROPE_PREFILL_BATCH_GPU_NANOS.addAndGet(elapsed);MROPE_PREFILL_EXECUTIONS.addAndGet(batch);MROPE_PREFILL_GPU_NANOS.addAndGet(elapsed);}
        EXECUTIONS.addAndGet(batch);
        if(residentInput){
            long avoidedH2d=(long)batch*(qRows+2L*kvRows)*Float.BYTES;
            if(!textMode)MROPE_PREFILL_BATCH_AVOIDED_H2D_BYTES.addAndGet(avoidedH2d);
        }
        long attentionBytes=(long)batch*qRows*Float.BYTES;
        if(!textMode)MROPE_PREFILL_BATCH_ATTN_AVOIDED_D2H_BYTES.addAndGet(attentionBytes);
        if(!textMode)MROPE_PREFILL_BATCH_ATTN_RESIDENT_HANDOFFS.incrementAndGet();
        long generation=++prefillAttentionGeneration;
        lastPrefillAttention=new ResidentPrefillAttention(ws.attentionAll.deviceAddress(),batch,qRows,generation);
        if(!textMode)MROPE_PREFILL_BATCH_AVOIDED_SYNC.addAndGet(Math.max(0L,(long)batch-((batch+microBatch-1L)/microBatch)));
        publishMetrics();return true;
    }

    private void ensureMropeBatchTables(MropePrefillBatchWorkspace ws,int[][] positions,int[] sections,int ropeDims,float freqBase){
        int half=ropeDims/2;long sig=1469598103934665603L;
        sig=(sig^ropeDims)*1099511628211L;sig=(sig^Float.floatToIntBits(freqBase))*1099511628211L;
        for(int x:sections)sig=(sig^x)*1099511628211L;
        // The workspace can be reused for a smaller follow-up prompt: hash
        // and upload only the active rows, never the previous max capacity.
        int activeBatch=positions.length;
        sig=(sig^activeBatch)*1099511628211L;
        for(int b=0;b<activeBatch;b++)for(int x:positions[b])sig=(sig^x)*1099511628211L;
        if(ws.mropeSignature==sig&&ws.mropeHalf==half)return;
        int n=Math.multiplyExact(activeBatch,half);
        for(int b=0;b<activeBatch;b++){float[][] t=mropeTable(positions[b],sections,ropeDims,freqBase);System.arraycopy(t[0],0,ws.hostMropeCos,b*half,half);System.arraycopy(t[1],0,ws.hostMropeSin,b*half,half);}
        cuda.copyFrom(java.util.Arrays.copyOf(ws.hostMropeCos,n),ws.mropeCos);
        cuda.copyFrom(java.util.Arrays.copyOf(ws.hostMropeSin,n),ws.mropeSin);
        ws.mropeSignature=sig;ws.mropeHalf=half;MROPE_PREFILL_GRID_ROPE_TABLE_UPLOADS.incrementAndGet();
    }

    private void recordPrefillExecution(int layer,int batch,long started,boolean trace){
        long nanos=System.nanoTime()-started;
        PREFILL_EXECUTION_NANOS.addAndGet(nanos);
        if(trace)System.out.printf(Locale.ROOT,
            "[KAI-CUDA-PREFILL-EXEC] layer=%d batch=%d scopeMs=%.3f vramFreeAfterMiB=%.1f%n",
            layer,batch,nanos/1e6,freeMiB(cuda.deviceMemoryBytes()));
    }

    private static double freeMiB(long[] memory){
        return memory==null || memory.length==0 || memory[0]<0?-1.0:memory[0]/1048576.0;
    }

    private MropePrefillBatchWorkspace ensureMropePrefillBatchWorkspace(int batch,int qRows,int kvRows,int qHeads,int capacity,boolean hostUploads,boolean flash){
        int maxTables=Math.max(64,Integer.getInteger("kai.cuda.prefill.mropeGqa.maxCachedTables",2048));
        int requested=Math.max(1,Integer.getInteger("kai.cuda.prefill.mropeGqa.microBatch",128));
        int microBatch=Math.min(batch,Math.min(requested,maxTables));
        MropePrefillBatchWorkspace ws=mropePrefillBatchWorkspace;
        if(ws!=null&&ws.batch>=batch&&ws.microBatch>=microBatch&&ws.qRows==qRows&&ws.kvRows==kvRows&&ws.qHeads==qHeads&&ws.capacity>=capacity&&ws.flash==flash&&(!hostUploads||ws.qUpload!=null))return ws;
        if(ws!=null)try{ws.close();}catch(Throwable ignored){}
        ws=new MropePrefillBatchWorkspace(cuda,batch,microBatch,qRows,kvRows,qHeads,capacity,hostUploads,flash);
        mropePrefillBatchWorkspace=ws;return ws;
    }

    private synchronized boolean executeResidentLocked(
            KAICudaQ4KRuntime.ResidentQkv resident,
            float[] qHost, float[] kHost, float[] vHost, float[] attentionOut, int position, int ropePosition,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cpuCache) {
        if (closed || failed) return false;
        int qHeads=w.headCount(),kvHeads=w.kvHeadCount(),dim=w.headDim();
        if(resident.qRows!=qHeads*dim||resident.kRows!=kvHeads*dim||resident.vRows!=kvHeads*dim
                ||qHost.length!=resident.qRows||kHost.length!=resident.kRows||vHost.length!=resident.vRows
                ||attentionOut.length!=resident.qRows||cpuCache.usedPositions()!=position)
            throw new IllegalArgumentException("resident QKV/attention shape mismatch");
        State state=ensureState(cpuCache,position,w);
        prepareStateForPosition(state,cpuCache,position);
        ensureSharedRope(ropePosition,w.ropeDims(),w.ropeFreqBase());
        long t;
        try(PhoenixCudaF32Primitives.Buffer q=cuda.alias(resident.q);
            PhoenixCudaF32Primitives.Buffer k=cuda.alias(resident.k);
            PhoenixCudaF32Primitives.Buffer v=cuda.alias(resident.v)) {
            boolean prepared=false;
            String prepKey=qHeads+"/"+kvHeads+"x"+dim+":qb="+(w.queryBiasInternal()!=null)+":kb="+(w.keyBiasInternal()!=null)+":vb="+(w.valueBiasInternal()!=null)+":qn="+(w.queryNormInternal()!=null)+":kn="+(w.keyNormInternal()!=null);
            if(!residentPrepCertifiedGeometries.contains(prepKey)){
                RESIDENT_VALIDATIONS.incrementAndGet();
                float[] rawQ=new float[qHost.length],rawK=new float[kHost.length],rawV=new float[vHost.length];
                cuda.downloadInto(q,rawQ,rawQ.length); cuda.downloadInto(k,rawK,rawK.length); cuda.downloadInto(v,rawV,rawV.length);
                float[] expectedQ=rawQ.clone(),expectedK=rawK.clone(),expectedV=rawV.clone();
                cpuPrepare(expectedQ,expectedK,expectedV,w);
                long prep=System.nanoTime();
                cuda.prepareQkvInPlace(q,k,v,state.qBias,state.kBias,state.vBias,state.qNorm,state.kNorm,
                        qHeads,kvHeads,dim,w.rmsEpsilon());
                RESIDENT_PREP_NANOS.addAndGet(System.nanoTime()-prep);
                float[] gotQ=new float[qHost.length],gotK=new float[kHost.length],gotV=new float[vHost.length];
                cuda.downloadInto(q,gotQ,gotQ.length); cuda.downloadInto(k,gotK,gotK.length); cuda.downloadInto(v,gotV,gotV.length);
                double maxAbs=Math.max(maxAbs(expectedQ,gotQ),Math.max(maxAbs(expectedK,gotK),maxAbs(expectedV,gotV)));
                double maxRel=Math.max(maxRel(expectedQ,gotQ),Math.max(maxRel(expectedK,gotK),maxRel(expectedV,gotV)));
                boolean ok=Double.isFinite(maxAbs)&&Double.isFinite(maxRel)&&(maxAbs<=5e-4||maxRel<=5e-3);
                if(!ok){
                    RESIDENT_VALIDATION_FAILURES.incrementAndGet();
                    System.setProperty("kai.cuda.qkvAttention.resident.disabled","true");
                    System.out.printf(Locale.ROOT,"[KAI-CUDA-QKV-ATTENTION-RESIDENT] validation=FAIL layer=%d maxAbs=%.9g maxRel=%.9g fallback=LEGACY_GPU_OR_CPU%n",w.layer(),maxAbs,maxRel);
                    publishMetrics();
                    return false;
                }
                residentPrepCertifiedGeometries.add(prepKey);
                System.out.printf(Locale.ROOT,"[KAI-CUDA-QKV-ATTENTION-RESIDENT] validation=PASS layer=%d geometry=%s maxAbs=%.9g maxRel=%.9g%n",w.layer(),prepKey,maxAbs,maxRel);
                prepared=true;
            }
            // V6.32.0 resident epoch/dirty state is instrumentation-first.
            // Lazy mirror/replay are deliberately not authoritative yet.
            long gpuEpoch = KAICudaExecutionPolicy.residentEpochsEnabled()
                    ? GPU_EPOCH_SEQUENCE.incrementAndGet() : 0L;
            state.pendingGpuEpoch = gpuEpoch;
            state.mirrorDirty = true;
            KV_MIRROR_DIRTY_MARKS.incrementAndGet();
            if (((position + 1) % KAICudaExecutionPolicy.kvCheckpointIntervalTokens()) == 0)
                KV_MIRROR_CHECKPOINT_CANDIDATES.incrementAndGet();

            t=System.nanoTime();
            if (state.fp16) {
                if (!prepared) cuda.prepareQkvBatchInPlaceNoSync(q,k,v,state.qBias,state.kBias,state.vBias,
                        state.qNorm,state.kNorm,1,qHeads,kvHeads,dim,w.rmsEpsilon());
                fp16AttentionNoSync(q,k,v,sharedRopeCos,sharedRopeSin,
                        state,state.scores,state.probabilities,state.attention,
                        position,1,qHeads,kvHeads,dim,w.ropeDims(),w.ropeNeox(),false,false);
            } else if(prepared){
                cuda.attentionGqaPipelineNoSync(q,k,v,sharedRopeCos,sharedRopeSin,state.kvK,state.kvV,state.scores,state.probabilities,state.attention,
                        position,state.capacity,qHeads,kvHeads,dim,w.ropeDims(),w.ropeNeox());
            } else {
                cuda.attentionGqaPipelineFromRawQkvNoSync(q,k,v,state.qBias,state.kBias,state.vBias,state.qNorm,state.kNorm,
                        sharedRopeCos,sharedRopeSin,state.kvK,state.kvV,state.scores,state.probabilities,state.attention,
                        position,state.capacity,qHeads,kvHeads,dim,w.ropeDims(),w.ropeNeox(),w.rmsEpsilon());
            }
            PIPELINE_NANOS.addAndGet(System.nanoTime()-t);
            ATTENTION_NOSYNC_DISPATCHES.incrementAndGet();

            if (cpuCache.gpuPrimary() && !hostMirrorRequested()) {
                // V6.36.0 production authority: K/V stays on device.  Do not
                // create the former exact host mirror or token-checkpoint D2H.
                GPU_KV_HOST_MIRROR_SKIPS.incrementAndGet();
                LAZY_ATTENTION_AVOIDED_D2H_BYTES.addAndGet((long)(attentionOut.length + kHost.length + vHost.length) * Float.BYTES);
            } else if (tokenCheckpointActiveLocked(cpuCache, position)) {
                stageTokenKvLocked(k, v, w.layer(), kHost.length, cpuCache, position);
                LAZY_ATTENTION_AVOIDED_D2H_BYTES.addAndGet((long)attentionOut.length*Float.BYTES);
            } else {
                t=System.nanoTime();
                cuda.downloadInto(k,kHost,kHost.length); cuda.downloadInto(v,vHost,vHost.length);
                long kvMirrorNanos=System.nanoTime()-t;
                long kvMirrorBytes=(long)(kHost.length+vHost.length)*Float.BYTES;
                D2H_NANOS.addAndGet(kvMirrorNanos);
                OUTPUT_D2H_BYTES.addAndGet(kvMirrorBytes);
                KV_MIRROR_D2H_CALLS.incrementAndGet();
                KV_MIRROR_D2H_NANOS.addAndGet(kvMirrorNanos);
                KV_MIRROR_D2H_BYTES.addAndGet(kvMirrorBytes);
                state.mirrorHostReadyThrough = position + 1;
                LAZY_ATTENTION_AVOIDED_D2H_BYTES.addAndGet((long)attentionOut.length*Float.BYTES);
            }
        }
        state.usedPositions=position+1;
        EXECUTIONS.incrementAndGet(); RESIDENT_EXECUTIONS.incrementAndGet();
        long avoidedH2d=(long)(resident.qRows+resident.kRows+resident.vRows)*Float.BYTES;
        RESIDENT_AVOIDED_H2D_BYTES.addAndGet(avoidedH2d);
        RESIDENT_AVOIDED_QKV_D2H_BYTES.addAndGet(avoidedH2d);
        publishMetrics();
        return true;
    }

    /** Compatibility commit for the non-batched V6.32.0 mirror path. */
    static void commitCpuKvMirror(KAILlamaBlockKVCache cpuCache, int position) {
        if (cpuCache == null) return;
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || r.closed || r.failed) return;
        synchronized (r) {
            if (r.tokenCheckpointActiveLocked(cpuCache, position)) return;
            State state = r.states.get(cpuCache);
            if (state == null || !state.mirrorDirty || state.mirrorHostReadyThrough < position + 1) return;
            r.commitStateMirrorLocked(state, position);
        }
    }

    /** Begin an exact one-token transaction. CPU mirrors remain at position until commit. */
    static boolean beginTokenCheckpoint(int position, KAILlamaDecoderWeights weights, KAILlamaDecoderKVCache cache) {
        if (cache != null && cache.gpuPrimary() && !hostMirrorRequested()) return false;
        if (!KAICudaExecutionPolicy.kvTokenCheckpointEnabled() || Boolean.TRUE.equals(RECOVERY_TOKEN.get())
                || weights == null || cache == null || position < 0 || !residentReady(position)
                || !KAICudaQ4KRuntime.layerHandoffReady()
                || weights.layerCount() != cache.layerCount() || cache.usedPositions() != position) return false;
        KAICudaAttentionGqaRuntime r = instance();
        synchronized (r) {
            if (r.tokenCheckpoint != null) return false;
            int layers = weights.layerCount();
            int kvSize = Math.multiplyExact(weights.kvHeadCount(), weights.headDim());
            r.ensureTokenCheckpointBuffersLocked(layers, kvSize);
            r.tokenCheckpoint = new TokenCheckpoint(position, cache, layers, kvSize,
                    GPU_EPOCH_SEQUENCE.get() + 1L, r.tokenCheckpointBuffers.nextHostIndex);
            if (KAICudaExecutionPolicy.vramPlannerEnabled()) {
                System.setProperty("kai.cuda.vramPlanner.tokenKvStagingBytes",
                        Long.toString(KAICudaVramPlanner.tokenKvStagingBytes(layers, weights.kvHeadCount(), weights.headDim())));
                System.setProperty("kai.cuda.vramPlanner.tokenKvHostDoubleBufferBytes",
                        Long.toString(KAICudaVramPlanner.tokenKvHostDoubleBufferBytes(layers, weights.kvHeadCount(), weights.headDim())));
                System.setProperty("kai.cuda.vramPlanner.kvContextPlan",
                        KAICudaVramPlanner.contextPlan(layers, weights.kvHeadCount(), weights.headDim()));
            }
            TOKEN_CHECKPOINT_BEGINS.incrementAndGet();
            if (KAICudaExecutionPolicy.recoveryJournalEnabled())
                r.recoveryJournal.begin(position, r.tokenCheckpoint.epochStart);
            publishMetrics();
            return true;
        }
    }

    static boolean tokenCheckpointActive(KAILlamaBlockKVCache cache, int position) {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null) return false;
        synchronized (r) { return r.tokenCheckpointActiveLocked(cache, position); }
    }

    static boolean recoveryTokenActive() { return Boolean.TRUE.equals(RECOVERY_TOKEN.get()); }

    /** True while a token-wide GPU KV transaction is live and still uncommitted. */
    static boolean tokenCheckpointInFlight() {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || r.closed) return false;
        synchronized (r) {
            return r.tokenCheckpoint != null && !r.tokenCheckpoint.aborted && !r.tokenCheckpoint.committed;
        }
    }

    /**
     * Convert a resident CUDA failure into exact token-level recovery. GPU
     * resources remain alive until the CPU replay has consumed the last exact
     * checkpoint; permanent shutdown is deferred to finishRecoveryToken().
     */
    static void abortTokenForCudaFailure(String reason, Throwable failure) {
        DEFERRED_PRODUCTION_FAILURE.set(failure == null
                ? new IllegalStateException(reason == null ? "resident CUDA token failure" : reason)
                : failure);
        abortTokenCheckpoint(reason == null ? "resident CUDA token failure" : reason);
        System.setProperty("kai.cuda.recovery.mode", "CPU_FULL_TOKEN_REPLAY_V6.32.0");
        System.setProperty("kai.cuda.recovery.pendingProductionDisable", "true");
    }

    /** Commit all 28 (or model layer count) K/V vectors with one physical D2H. */
    static boolean commitTokenCheckpoint(KAILlamaDecoderKVCache cache, int position) {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null) return false;
        synchronized (r) {
            TokenCheckpoint tx = r.tokenCheckpoint;
            if (tx == null || tx.decoderCache != cache || tx.position != position) return false;
            try {
                if (tx.stagedCount != tx.layerCount) throw new IllegalStateException(
                        "token checkpoint incomplete: staged=" + tx.stagedCount + "/" + tx.layerCount);
                for (int layer = 0; layer < tx.layerCount; layer++) {
                    if (!tx.staged[layer] || cache.layer(layer).usedPositions() != position)
                        throw new IllegalStateException("token checkpoint layer not ready: " + layer);
                }
                float[] host = r.tokenCheckpointBuffers.host[tx.hostBufferIndex];
                int elements = tx.layerCount * tx.kvSize * 2;
                // V6.32.0: make the inherited GPU wait explicit. This is the
                // same correctness barrier the synchronous D2H already imposed,
                // but now telemetry can distinguish device compute from PCIe copy.
                long waitStarted = System.nanoTime();
                r.cuda.synchronize();
                long waitNanos = System.nanoTime() - waitStarted;
                TOKEN_CHECKPOINT_WAIT_NANOS.addAndGet(waitNanos);
                long started = System.nanoTime();
                r.cuda.downloadInto(r.tokenCheckpointBuffers.device, host, elements);
                long nanos = System.nanoTime() - started;
                long bytes = (long)elements * Float.BYTES;
                D2H_NANOS.addAndGet(nanos);
                OUTPUT_D2H_BYTES.addAndGet(bytes);
                KV_MIRROR_D2H_CALLS.incrementAndGet();
                KV_MIRROR_D2H_NANOS.addAndGet(nanos);
                KV_MIRROR_D2H_BYTES.addAndGet(bytes);
                TOKEN_CHECKPOINT_D2H_CALLS.incrementAndGet();
                TOKEN_CHECKPOINT_D2H_NANOS.addAndGet(nanos);
                TOKEN_CHECKPOINT_D2H_BYTES.addAndGet(bytes);
                TOKEN_CHECKPOINT_AVOIDED_BARRIERS.addAndGet(Math.max(0, tx.layerCount - 1));

                int valueBase = tx.layerCount * tx.kvSize;
                for (int layer = 0; layer < tx.layerCount; layer++) {
                    KAILlamaBlockKVCache block = cache.layer(layer);
                    block.appendPacked(position, host, layer * tx.kvSize, valueBase + layer * tx.kvSize);
                    State state = r.states.get(block);
                    if (state != null) {
                        state.mirrorHostReadyThrough = position + 1;
                        r.commitStateMirrorLocked(state, position);
                    }
                }
                tx.committed = true;
                tx.epochEnd = GPU_EPOCH_SEQUENCE.get();
                TOKEN_CHECKPOINT_COMMITS.incrementAndGet();
                KV_MIRROR_CHECKPOINT_CANDIDATES.incrementAndGet();
                KAICudaTokenChainDescriptor.observeCheckpoint();
                r.checkpointRing.record(position, tx.epochEnd);
                r.tokenCheckpointBuffers.nextHostIndex ^= 1;
                if (KAICudaExecutionPolicy.recoveryJournalEnabled()) r.recoveryJournal.commit(tx.epochEnd);
                r.tokenCheckpoint = null;
                publishMetrics();
                return true;
            } catch (Throwable failure) {
                r.abortTokenCheckpointLocked("commit: " + rootMessage(failure));
                RECOVERY_TOKEN.set(Boolean.TRUE);
                throw new KAICudaTokenCheckpointAbortException("GPU token checkpoint commit failed", failure);
            }
        }
    }

    /** Abort leaves the CPU cache at the last committed token and forces one recovery token. */
    static void abortTokenCheckpoint(String reason) {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r != null) synchronized (r) { r.abortTokenCheckpointLocked(reason); }
        RECOVERY_TOKEN.set(Boolean.TRUE);
    }

    static void finishRecoveryToken() {
        boolean recovering = Boolean.TRUE.equals(RECOVERY_TOKEN.get());
        Throwable pending = DEFERRED_PRODUCTION_FAILURE.get();
        if (recovering) TOKEN_CHECKPOINT_RECOVERIES.incrementAndGet();
        RECOVERY_TOKEN.remove();
        DEFERRED_PRODUCTION_FAILURE.remove();
        System.setProperty("kai.cuda.recovery.pendingProductionDisable", "false");
        publishMetrics();
        // Only now is it safe to release the failed CUDA production context:
        // the replayed token has rebuilt CPU KV from the previous exact commit.
        if (pending != null) {
            KAICudaQ4KRuntime.disableSharedProductionAfterFailure(pending);
        }
    }

    private void abortTokenCheckpointLocked(String reason) {
        TokenCheckpoint tx = tokenCheckpoint;
        if (tx == null) return;
        for (int layer = 0; layer < tx.layerCount; layer++) {
            State state = states.get(tx.decoderCache.layer(layer));
            if (state != null && state.mirrorCleanThrough <= tx.position) {
                state.mirrorDirty = false;
                state.mirrorHostReadyThrough = tx.position;
                state.pendingGpuEpoch = 0L;
            }
        }
        tx.aborted = true;
        TOKEN_CHECKPOINT_ABORTS.incrementAndGet();
        if (KAICudaExecutionPolicy.recoveryJournalEnabled()) recoveryJournal.abort();
        tokenCheckpoint = null;
        System.out.println("[KAI-CUDA-KV-CHECKPOINT] ABORT position=" + tx.position + " reason=" + reason
                + " recovery=REPLAY_CURRENT_TOKEN_FROM_LAST_CPU_CHECKPOINT");
        publishMetrics();
    }

    private boolean tokenCheckpointActiveLocked(KAILlamaBlockKVCache cache, int position) {
        TokenCheckpoint tx = tokenCheckpoint;
        return tx != null && !tx.aborted && tx.position == position && tx.layerIndex.containsKey(cache);
    }

    private void stageTokenKvLocked(PhoenixCudaF32Primitives.Buffer k, PhoenixCudaF32Primitives.Buffer v,
            int layer, int kvSize, KAILlamaBlockKVCache cache, int position) {
        TokenCheckpoint tx = tokenCheckpoint;
        if (tx == null || tx.position != position || tx.decoderCache.layer(layer) != cache
                || tx.kvSize != kvSize || layer < 0 || layer >= tx.layerCount)
            throw new IllegalStateException("KV token staging transaction mismatch");
        if (tx.staged[layer]) throw new IllegalStateException("KV layer staged twice: " + layer);
        int keyOffset = layer * tx.kvSize;
        int valueOffset = tx.layerCount * tx.kvSize + layer * tx.kvSize;
        cuda.copyDeviceToDeviceAsync(k, 0, tokenCheckpointBuffers.device, keyOffset, tx.kvSize);
        cuda.copyDeviceToDeviceAsync(v, 0, tokenCheckpointBuffers.device, valueOffset, tx.kvSize);
        KV_STAGING_D2D_CALLS.addAndGet(2L);
        KV_STAGING_D2D_BYTES.addAndGet((long)tx.kvSize * Float.BYTES * 2L);
        KV_STAGING_LAYERS.incrementAndGet();
        tx.staged[layer] = true;
        tx.stagedCount++;
        DIRTY_BITMAP_PEAK.accumulateAndGet(tx.stagedCount, Math::max);
    }

    private void ensureTokenCheckpointBuffersLocked(int layers, int kvSize) {
        int elements = Math.multiplyExact(Math.multiplyExact(layers, kvSize), 2);
        if (tokenCheckpointBuffers != null && tokenCheckpointBuffers.elements == elements) return;
        if (tokenCheckpointBuffers != null) try { tokenCheckpointBuffers.close(); } catch (Throwable ignored) { }
        tokenCheckpointBuffers = new TokenCheckpointBuffers(cuda, elements);
    }

    private void commitStateMirrorLocked(State state, int position) {
        state.mirrorDirty = false;
        state.mirrorCleanThrough = position + 1;
        state.committedGpuEpoch = state.pendingGpuEpoch;
        KV_MIRROR_CLEAN_COMMITS.incrementAndGet();
        if (state.committedGpuEpoch != 0L) GPU_EPOCH_COMMITS.incrementAndGet();
    }

    /** Prepared V6.32.0 full-model reseed API; inactive in normal V6.32.0 decode. */
    static boolean reseedGpuKvFromCheckpoint(KAILlamaDecoderKVCache cache, int position, KAILlamaDecoderWeights weights) {
        if (!KAICudaExecutionPolicy.gpuKvSeedApiEnabled() || cache == null || weights == null
                || cache.layerCount() != weights.layerCount() || cache.usedPositions() < position) return false;
        boolean ok = true;
        for (int layer = 0; layer < weights.layerCount(); layer++)
            ok &= preseedGpuKvFromCpu(cache.layer(layer), position, weights.layer(layer));
        return ok;
    }

    static boolean hostMirrorRequested() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.kv.hostMirror", "false"));
    }

    static void noteDeviceKvCommit() { GPU_KV_PRIMARY_COMMITS.incrementAndGet(); }

    /** Current K+V device bytes owned by the attention states for one decoder cache. */
    static long deviceKvBytes(KAILlamaDecoderKVCache cache) {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || cache == null) return 0L;
        synchronized (r) {
            long total = 0L;
            for (int i=0;i<cache.layerCount();i++) {
                State st = r.states.get(cache.layer(i));
                if (st != null) total = Math.addExact(total, st.kvBytes());
            }
            return total;
        }
    }

    /** Release all per-layer CUDA KV state owned by a context. */
    static void releaseDecoderKv(KAILlamaDecoderKVCache cache) {
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || cache == null) return;
        synchronized (r) {
            long released = 0L;
            for (int i=0;i<cache.layerCount();i++) {
                State st = r.states.remove(cache.layer(i));
                if (st != null) { released = Math.addExact(released, st.kvBytes()); st.close(); }
            }
            GPU_KV_RELEASED_BYTES.addAndGet(released);
        }
    }

    private static void cpuPrepare(float[] q,float[] k,float[] v,KAILlamaTransformerBlockWeights w){
        addBias(q,w.queryBiasInternal()); addBias(k,w.keyBiasInternal()); addBias(v,w.valueBiasInternal());
        headRms(q,w.headCount(),w.headDim(),w.queryNormInternal(),w.rmsEpsilon());
        headRms(k,w.kvHeadCount(),w.headDim(),w.keyNormInternal(),w.rmsEpsilon());
    }
    private static void addBias(float[] x,float[] b){ if(b==null)return; for(int i=0;i<x.length;i++)x[i]+=b[i]; }
    private static void headRms(float[] x,int heads,int dim,float[] weight,float eps){
        if(weight==null)return; for(int h=0;h<heads;h++){int base=h*dim;double ss=0;for(int i=0;i<dim;i++){float z=x[base+i];ss+=(double)z*z;}double inv=1.0/Math.sqrt(ss/dim+eps);for(int i=0;i<dim;i++)x[base+i]=(float)(x[base+i]*inv)*weight[i];}
    }
    private static double maxAbs(float[] a,float[] b){double m=0;for(int i=0;i<a.length;i++)m=Math.max(m,Math.abs((double)a[i]-b[i]));return m;}
    private static double maxRel(float[] a,float[] b){double m=0;for(int i=0;i<a.length;i++){double d=Math.abs((double)a[i]-b[i]),den=Math.max(1e-6,Math.abs((double)a[i]));m=Math.max(m,d/den);}return m;}

    private State ensureState(KAILlamaBlockKVCache cache, int position,
            KAILlamaTransformerBlockWeights w) {
        return ensureState(cache,position,w,false);
    }

    private State ensureState(KAILlamaBlockKVCache cache, int position,
            KAILlamaTransformerBlockWeights w, boolean prefill) {
        int qHeads=w.headCount(), kvHeads=w.kvHeadCount(), dim=w.headDim(), ropeDims=w.ropeDims();
        int needed = position + 1;
        State state = states.get(cache);
        if (state != null && state.matches(qHeads, kvHeads, dim, ropeDims) && state.capacity >= needed) {
            STATE_REUSES.incrementAndGet();
            return state;
        }
        int capacity = KAICudaPrefillKvCapacity.choose(needed,
                state == null ? 0 : state.capacity,
                prefill && cache.gpuPrimary());
        State previous = state;
        if (previous != null) STATE_GROWS.incrementAndGet();
        else STATE_CREATES.incrementAndGet();
        boolean fp16Selected = fp16Eligible(cache, w, prefill, previous);
        boolean flashSelected = fp16Selected && flashEligible(fp16Selected, w,
                previous != null && previous.matches(qHeads, kvHeads, dim, ropeDims) ? previous : null);
        boolean flashPrefill = flashSelected && (previous!=null ? previous.flashPrefill : flashPrefillGatePassed);
        FlashDecodeMode decodeMode = flashSelected ? (previous!=null ? previous.flashDecodeMode : flashDecodeMode)
                : FlashDecodeMode.MATRIX;
        int decodeSplits = decodeMode==FlashDecodeMode.SPLIT_KV
                ? (previous!=null ? previous.flashDecodeSplits : flashDecodeSplits) : 0;
        state = new State(cuda, fp16Selected ? fp16 : null, capacity, w, flashPrefill, decodeMode, decodeSplits);
        if (fp16Selected && previous == null)
            System.out.printf(Locale.ROOT,"[KAI-CUDA-KV-FP16] stage=SELECTED layer=%d capacity=%d gpuKvMiB=%.2f f32EquivalentMiB=%.2f attention=%s%n",
                    w.layer(),capacity,state.kvBytes()/1048576.0,state.kvBytes()*2.0/1048576.0,
                    "PREFILL_"+(flashPrefill?"FLASH_WARP":"MATRIX")+"_DECODE_"+decodeMode);
        if (previous != null && previous.usedPositions > 0 && previous.matches(qHeads, kvHeads, dim, ropeDims)) {
            long copied = state.copyKvPrefixFrom(cuda, previous);
            GPU_KV_GROW_D2D_BYTES.addAndGet(copied);
            previous.close();
        } else if (previous != null) {
            previous.close();
        }
        states.put(cache, state);
        return state;
    }

    private void prepareStateForPosition(State state, KAILlamaBlockKVCache cpuCache, int position) {
        if (position == 0) {
            state.usedPositions = 0;
            return;
        }
        if (state.usedPositions == position) return;
        // First decode token after CPU prefill, or growth/recovery: rebuild the
        // GPU KV cache exactly from the CPU mirror using the GPU head-major
        // stride. This happens once per layer, not once per token.
        if (cpuCache.gpuPrimary() && position > cpuCache.hostValidPositions()) {
            throw new KAIKVHostMirrorUnavailableException(
                    "CUDA KV state cannot be rebuilt from host: position=" + position
                    + " hostValid=" + cpuCache.hostValidPositions()
                    + ". Device-resident context replay is required.");
        }
        int elements = Math.multiplyExact(Math.multiplyExact(state.kvHeads, state.capacity), state.dim);
        float[] kh = new float[elements];
        float[] vh = new float[elements];
        cpuCache.copyKeysHeadMajor(position, state.capacity, kh);
        cpuCache.copyValuesHeadMajor(position, state.capacity, vh);
        long t = System.nanoTime();
        if (state.fp16) {
            try (PhoenixCudaF32Primitives.Buffer kStaging = cuda.upload(kh);
                 PhoenixCudaF32Primitives.Buffer vStaging = cuda.upload(vh)) {
                fp16.packFloats(kStaging, state.kvK, elements);
                fp16.packFloats(vStaging, state.kvV, elements);
                cuda.synchronize();
            }
        } else {
            cuda.copyFrom(kh, state.kvK);
            cuda.copyFrom(vh, state.kvV);
        }
        long nanos = System.nanoTime() - t;
        BOOTSTRAP_NANOS.addAndGet(nanos);
        BOOTSTRAP_BYTES.addAndGet((long)elements * (state.fp16 ? Short.BYTES : Float.BYTES) * 2L);
        state.usedPositions = position;
    }

    /**
     * V6.32.0 uploads the RoPE table only once per token position/geometry and
     * shares the same immutable device buffers across all decoder layers.
     * cuMemcpyHtoD is synchronous, so eliminating 27/28 repeated uploads also
     * eliminates those repeated dependency barriers after resident QKV.
     */
    private void ensureSharedRope(int position, int ropeDims, float freqBase) {
        int half = ropeDims / 2;
        int freqBits = Float.floatToIntBits(freqBase);
        boolean geometryChanged = sharedRopeCos == null || sharedRopeSin == null || sharedRopeHalf != half;
        if (geometryChanged) {
            if (sharedRopeCos != null) try { sharedRopeCos.close(); } catch (Exception ignored) { }
            if (sharedRopeSin != null) try { sharedRopeSin.close(); } catch (Exception ignored) { }
            sharedRopeCos = cuda.allocateFloats(half);
            sharedRopeSin = cuda.allocateFloats(half);
            sharedRopeHalf = half;
            sharedRopePosition = Integer.MIN_VALUE;
            sharedRopeFreqBits = 0;
            ROPE_SHARED_REALLOCATIONS.incrementAndGet();
        }
        if (sharedRopePosition != position || sharedRopeFreqBits != freqBits) {
            float[][] trig = ropeTable(position, ropeDims, freqBase);
            long started = System.nanoTime();
            cuda.copyFrom(trig[0], sharedRopeCos);
            cuda.copyFrom(trig[1], sharedRopeSin);
            long nanos = System.nanoTime() - started;
            long bytes = (long)(trig[0].length + trig[1].length) * Float.BYTES;
            H2D_NANOS.addAndGet(nanos);
            INPUT_H2D_BYTES.addAndGet(bytes);
            ROPE_SHARED_UPLOADS.incrementAndGet();
            ROPE_SHARED_H2D_NANOS.addAndGet(nanos);
            ROPE_SHARED_H2D_BYTES.addAndGet(bytes);
            sharedRopePosition = position;
            sharedRopeFreqBits = freqBits;
        } else {
            ROPE_SHARED_REUSES.incrementAndGet();
            ROPE_SHARED_AVOIDED_H2D_BYTES.addAndGet((long) half * 2L * Float.BYTES);
        }
    }

    private MropeDeviceTable ensureSharedMrope(int[] position, int[] sections, int ropeDims, float freqBase) {
        if ((ropeDims & 1) != 0 || ropeDims <= 0)
            throw new IllegalArgumentException("invalid IM-RoPE dims");
        int sectDims = sections[0] + sections[1] + sections[2] + sections[3];
        if (sectDims != ropeDims / 2)
            throw new IllegalArgumentException("invalid IM-RoPE sections");
        MropeKey key = new MropeKey(position[0], position[1], position[2], position[3],
                sections[0], sections[1], sections[2], sections[3], ropeDims, Float.floatToIntBits(freqBase));
        MropeDeviceTable table = sharedMropeTables.get(key);
        if (table != null) {
            MROPE_PREFILL_TABLE_REUSES.incrementAndGet();
            return table;
        }
        int maxTables = Math.max(64, Integer.getInteger("kai.cuda.prefill.mropeGqa.maxCachedTables", 2048));
        if (sharedMropeTables.size() >= maxTables) {
            Map.Entry<MropeKey, MropeDeviceTable> eldest = sharedMropeTables.entrySet().iterator().next();
            sharedMropeTables.remove(eldest.getKey());
            try { eldest.getValue().close(); } catch (Throwable ignored) { }
            MROPE_PREFILL_TABLE_EVICTIONS.incrementAndGet();
        }
        float[][] host = mropeTable(position, sections, ropeDims, freqBase);
        PhoenixCudaF32Primitives.Buffer cos = null, sin = null;
        try {
            cos = cuda.upload(host[0]);
            sin = cuda.upload(host[1]);
            table = new MropeDeviceTable(cos, sin);
            sharedMropeTables.put(key, table);
            MROPE_PREFILL_TABLE_UPLOADS.incrementAndGet();
            return table;
        } catch (Throwable failure) {
            if (cos != null) try { cos.close(); } catch (Throwable ignored) { }
            if (sin != null) try { sin.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }

    private static float[][] mropeTable(int[] position, int[] sections, int ropeDims, float freqBase) {
        int half = ropeDims / 2;
        int sectDims = sections[0] + sections[1] + sections[2] + sections[3];
        float[] cos = new float[half], sin = new float[half];
        double thetaScale = Math.pow((double)freqBase, -2.0d / ropeDims);
        double theta = 1.0d;
        for (int pair = 0; pair < half; pair++) {
            int sector = pair % sectDims;
            int pos;
            if (sector % 3 == 1 && sector < 3 * sections[1]) pos = position[2];
            else if (sector % 3 == 2 && sector < 3 * sections[2]) pos = position[1];
            else if (sector % 3 == 0 && sector < 3 * sections[0]) pos = position[0];
            else pos = position[3];
            double angle = pos * theta;
            cos[pair] = (float)Math.cos(angle);
            sin[pair] = (float)Math.sin(angle);
            theta *= thetaScale;
        }
        return new float[][] { cos, sin };
    }

    private static float[][] ropeTable(int position, int ropeDims, float freqBase) {
        int half = ropeDims / 2;
        float[] cos = new float[half], sin = new float[half];
        for (int i = 0; i < half; i++) {
            double theta = position * Math.pow((double)freqBase, -2.0d * i / ropeDims);
            cos[i] = (float)Math.cos(theta);
            sin[i] = (float)Math.sin(theta);
        }
        return new float[][] { cos, sin };
    }


    /** V6.32.0 prepared API for V6.32.0 GPU-prefill KV seed. Not called by decode yet. */
    static boolean preseedGpuKvFromCpu(KAILlamaBlockKVCache cpuCache, int position, KAILlamaTransformerBlockWeights w) {
        if (!KAICudaExecutionPolicy.gpuKvSeedApiEnabled() || cpuCache == null || w == null || position < 0) return false;
        KAICudaAttentionGqaRuntime r = instance();
        synchronized (r) {
            State state = r.ensureState(cpuCache, Math.max(0, position), w);
            r.prepareStateForPosition(state, cpuCache, position);
            KV_SEED_API_CALLS.incrementAndGet();
            publishMetrics();
            return true;
        }
    }

    /** V6.32.0 verifies that every decoder layer already owns the exact GPU KV
     * produced by prefill, allowing multimodal decode handoff without CPU reseed. */
    static boolean prefillKvAlreadyResident(KAILlamaDecoderKVCache decoderCache,int position,KAILlamaDecoderWeights weights){
        if(decoderCache==null||weights==null||position<=0||decoderCache.layerCount()!=weights.layerCount())return false;
        KAICudaAttentionGqaRuntime r=INSTANCE;
        if(r==null||r.closed||r.failed)return false;
        synchronized(r){
            for(int i=0;i<weights.layerCount();i++){
                KAILlamaBlockKVCache block=decoderCache.layer(i);
                State state=r.states.get(block);
                if(state==null||state.usedPositions!=position||block.usedPositions()!=position)return false;
            }
            return true;
        }
    }

    /** V6.32.0 prepared API for preloading the shared RoPE position cache. */
    static boolean preloadSharedRope(int position, KAILlamaTransformerBlockWeights w) {
        if (w == null || position < 0) return false;
        KAICudaAttentionGqaRuntime r = instance();
        synchronized (r) {
            r.ensureSharedRope(position, w.ropeDims(), w.ropeFreqBase());
            ROPE_PRELOAD_API_CALLS.incrementAndGet();
            publishMetrics();
            return true;
        }
    }

    /**
     * V6.32.0 materializes the resident Attention vector only when a host
     * consumer genuinely needs it (one-time certification or downstream
     * failover). Returns false without inventing data when the CUDA state is no
     * longer readable; the caller must then recompute Attention on CPU.
     */
    static boolean materializeResidentAttention(KAILlamaBlockKVCache cpuCache, float[] attentionOut) {
        if (cpuCache == null || attentionOut == null || attentionOut.length == 0) return false;
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || r.closed || r.failed) return false;
        synchronized (r) {
            State state = r.states.get(cpuCache);
            if (state == null || state.attention == null
                    || attentionOut.length != state.qHeads * state.dim) return false;
            long started = System.nanoTime();
            try {
                r.cuda.downloadInto(state.attention, attentionOut, attentionOut.length);
                long nanos = System.nanoTime() - started;
                long bytes = (long) attentionOut.length * Float.BYTES;
                D2H_NANOS.addAndGet(nanos);
                OUTPUT_D2H_BYTES.addAndGet(bytes);
                LAZY_ATTENTION_MATERIALIZATIONS.incrementAndGet();
                LAZY_ATTENTION_MATERIALIZE_NANOS.addAndGet(nanos);
                LAZY_ATTENTION_MATERIALIZE_BYTES.addAndGet(bytes);
                publishMetrics();
                return true;
            } catch (Throwable failure) {
                LAZY_ATTENTION_MATERIALIZE_FAILURES.incrementAndGet();
                System.out.println("[KAI-CUDA-ATTENTION-LAZY-D2H] materialize=FAIL fallback=CPU_RECOMPUTE reason=" + rootMessage(failure));
                publishMetrics();
                return false;
            }
        }
    }

    /**
     * V6.32.0 exposes the already-resident attention vector as a borrowed
     * device pointer. Ownership remains with the Attention state; callers must
     * never free it. The production MatVec runtime shares this exact CUDA context.
     */
    static long residentAttentionDeviceAddress(KAILlamaBlockKVCache cpuCache, int elements) {
        if (cpuCache == null || elements <= 0) return 0L;
        KAICudaAttentionGqaRuntime r = INSTANCE;
        if (r == null || r.closed || r.failed) return 0L;
        synchronized (r) {
            State state = r.states.get(cpuCache);
            if (state == null || state.attention == null || elements != state.qHeads * state.dim) return 0L;
            return state.attention.deviceAddress();
        }
    }

    private static synchronized KAICudaAttentionGqaRuntime instance() {
        if (INSTANCE == null) {
            INSTANCE = new KAICudaAttentionGqaRuntime();
            if (!shutdownHookRegistered) {
                Runtime.getRuntime().addShutdownHook(new Thread(KAICudaAttentionGqaRuntime::closeInstance,
                        "KAI-CUDA-Attention-Shutdown"));
                shutdownHookRegistered = true;
            }
        }
        return INSTANCE;
    }

    public static synchronized void closeInstance() {
        if (INSTANCE != null) {
            try { INSTANCE.close(); } catch (Throwable ignored) { }
            INSTANCE = null;
        }
    }

    private void close() {
        if (closed) return;
        closed = true;
        for (State s : states.values()) try { s.close(); } catch (Throwable ignored) { }
        states.clear();
        residentPrepCertifiedGeometries.clear();
        if (sharedRopeCos != null) try { sharedRopeCos.close(); } catch (Throwable ignored) { }
        if (sharedRopeSin != null) try { sharedRopeSin.close(); } catch (Throwable ignored) { }
        sharedRopeCos = null;
        sharedRopeSin = null;
        sharedRopeHalf = -1;
        sharedRopePosition = Integer.MIN_VALUE;
        sharedRopeFreqBits = 0;
        for (MropeDeviceTable table : sharedMropeTables.values()) try { table.close(); } catch (Throwable ignored) { }
        sharedMropeTables.clear();
        if (mropePrefillBatchWorkspace != null) try { mropePrefillBatchWorkspace.close(); } catch (Throwable ignored) { }
        mropePrefillBatchWorkspace = null;
        lastPrefillAttention = null;
        if (tokenCheckpointBuffers != null) try { tokenCheckpointBuffers.close(); } catch (Throwable ignored) { }
        tokenCheckpointBuffers = null;
        tokenCheckpoint = null;
        if (flashSplitKv != null) try { flashSplitKv.close(); } catch (Throwable ignored) { }
        flashSplitKv = null;
        if (flashWarp != null) try { flashWarp.close(); } catch (Throwable ignored) { }
        flashWarp = null;
        if (fp16 != null) try { fp16.close(); } catch (Throwable ignored) { }
        fp16 = null;
        cuda.close();
    }

    public static void resetMetrics() {
        for (AtomicLong x : new AtomicLong[]{EXECUTIONS,PIPELINE_NANOS,H2D_NANOS,D2H_NANOS,BOOTSTRAP_NANOS,
                BOOTSTRAP_BYTES,INPUT_H2D_BYTES,OUTPUT_D2H_BYTES,STATE_CREATES,STATE_REUSES,STATE_GROWS,FAILOVERS,SHORT_CONTEXT_CPU_SKIPS,RESIDENCY_OVERRIDES,SPECIALIZED_CHAIN_OVERRIDES,ANYQ_CHAIN_OVERRIDES,
                RESIDENT_EXECUTIONS,RESIDENT_VALIDATIONS,RESIDENT_VALIDATION_FAILURES,RESIDENT_PREP_NANOS,RESIDENT_AVOIDED_H2D_BYTES,RESIDENT_AVOIDED_QKV_D2H_BYTES,
                LAZY_ATTENTION_MATERIALIZATIONS,LAZY_ATTENTION_MATERIALIZE_NANOS,LAZY_ATTENTION_MATERIALIZE_BYTES,LAZY_ATTENTION_MATERIALIZE_FAILURES,LAZY_ATTENTION_AVOIDED_D2H_BYTES,
                ROPE_SHARED_UPLOADS,ROPE_SHARED_REUSES,ROPE_SHARED_H2D_NANOS,ROPE_SHARED_H2D_BYTES,ROPE_SHARED_AVOIDED_H2D_BYTES,ROPE_SHARED_REALLOCATIONS,
                MROPE_PREFILL_EXECUTIONS,MROPE_PREFILL_FAILURES,MROPE_PREFILL_TABLE_UPLOADS,MROPE_PREFILL_TABLE_REUSES,MROPE_PREFILL_TABLE_EVICTIONS,MROPE_PREFILL_GPU_NANOS,MROPE_PREFILL_CERTIFICATIONS,MROPE_PREFILL_REJECTIONS ,MROPE_PREFILL_BATCH_CALLS,MROPE_PREFILL_BATCH_TOKENS,MROPE_PREFILL_BATCH_MICROBATCHES,MROPE_PREFILL_BATCH_FALLBACKS,MROPE_PREFILL_BATCH_CERTIFICATIONS,MROPE_PREFILL_BATCH_REJECTIONS,MROPE_PREFILL_BATCH_GPU_NANOS,MROPE_PREFILL_BATCH_D2H_NANOS,MROPE_PREFILL_BATCH_AVOIDED_H2D_BYTES,MROPE_PREFILL_BATCH_AVOIDED_SYNC,MROPE_PREFILL_BATCH_RESIDENT_CALLS,MROPE_PREFILL_BATCH_HOST_CALLS,MROPE_PREFILL_BATCH_HOST_H2D_NANOS,PREFILL_STATE_NANOS,PREFILL_RESTORE_NANOS,PREFILL_WORKSPACE_NANOS,PREFILL_EXECUTION_NANOS,MROPE_PREFILL_BATCH_ATTN_RESIDENT_HANDOFFS,MROPE_PREFILL_BATCH_ATTN_AVOIDED_D2H_BYTES,MROPE_PREFILL_BATCH_ATTN_MATERIALIZATIONS,MROPE_PREFILL_BATCH_ATTN_MATERIALIZE_NANOS,MROPE_PREFILL_GRID_CALLS,MROPE_PREFILL_GRID_TOKENS,MROPE_PREFILL_GRID_MICROBATCHES,MROPE_PREFILL_GRID_FALLBACKS,MROPE_PREFILL_GRID_AVOIDED_TOKEN_GRAPHS,
                ATTENTION_NOSYNC_DISPATCHES,ATTENTION_SYNC_DISPATCHES,ATTENTION_SYNC_NANOS,
                KV_MIRROR_D2H_CALLS,KV_MIRROR_D2H_NANOS,KV_MIRROR_D2H_BYTES,KV_MIRROR_DIRTY_MARKS,KV_MIRROR_CLEAN_COMMITS,KV_MIRROR_CHECKPOINT_CANDIDATES,
                GPU_KV_PRIMARY_COMMITS,GPU_KV_HOST_MIRROR_SKIPS,GPU_KV_GROW_D2D_BYTES,GPU_KV_RELEASED_BYTES,
                GPU_EPOCH_SEQUENCE,GPU_EPOCH_COMMITS,KV_SEED_API_CALLS,ROPE_PRELOAD_API_CALLS,
                TOKEN_CHECKPOINT_BEGINS,TOKEN_CHECKPOINT_COMMITS,TOKEN_CHECKPOINT_ABORTS,TOKEN_CHECKPOINT_RECOVERIES,
                TOKEN_CHECKPOINT_D2H_CALLS,TOKEN_CHECKPOINT_WAIT_NANOS,TOKEN_CHECKPOINT_D2H_NANOS,TOKEN_CHECKPOINT_D2H_BYTES,TOKEN_CHECKPOINT_AVOIDED_BARRIERS,
                KV_STAGING_D2D_CALLS,KV_STAGING_D2D_BYTES,KV_STAGING_LAYERS,DIRTY_BITMAP_PEAK}) x.set(0L);
        System.clearProperty("kai.cuda.prefill.mropeGqa.certified");
        System.clearProperty("kai.cuda.prefill.mropeGqa.selected");
        System.clearProperty("kai.cuda.prefill.mropeGqa.disabled");
        System.clearProperty("kai.cuda.prefill.mropeGqa.maxAbs");
        System.clearProperty("kai.cuda.prefill.mropeGqa.maxRel");
        System.clearProperty("kai.cuda.prefill.mropeGqa.batch.certified");
        System.clearProperty("kai.cuda.prefill.mropeGqa.batch.selected");
        System.clearProperty("kai.cuda.prefill.mropeGqa.batch.disabled");
        System.clearProperty("kai.cuda.prefill.mropeGqa.batch.maxAbs");
        System.clearProperty("kai.cuda.prefill.mropeGqa.batch.maxRel");
        System.clearProperty("kai.cuda.kv.fp16.certified");
        System.clearProperty("kai.cuda.flash.certified");
        System.clearProperty("kai.cuda.flash.selected");
        System.clearProperty("kai.cuda.flash.maxAbs");
        System.clearProperty("kai.cuda.flash.prefillRatio");
        System.clearProperty("kai.cuda.flash.decodeRatio");
        System.clearProperty("kai.cuda.flash.ratio");
        System.clearProperty("kai.cuda.flash.prefillSelected");
        System.clearProperty("kai.cuda.flash.decodeSelected");
        System.clearProperty("kai.cuda.flash.decodeMode");
        System.clearProperty("kai.cuda.flash.decodeSplits");
        FLASH_LAUNCHES.set(0);FLASH_REJECTIONS.set(0);
        publishMetrics();
    }

    public static void publishMetrics() {
        System.setProperty("kai.cuda.flash.launches", Long.toString(FLASH_LAUNCHES.get()));
        System.setProperty("kai.cuda.flash.rejections", Long.toString(FLASH_REJECTIONS.get()));
        System.setProperty("kai.cuda.mrope.decode.executions", Long.toString(MROPE_LOGICAL_EXECUTIONS.get()));
        System.setProperty("kai.cuda.mrope.decode.certifications", Long.toString(MROPE_LOGICAL_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.mrope.decode.rejections", Long.toString(MROPE_LOGICAL_REJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.executions", Long.toString(MROPE_PREFILL_EXECUTIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.failures", Long.toString(MROPE_PREFILL_FAILURES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.tableUploads", Long.toString(MROPE_PREFILL_TABLE_UPLOADS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.tableReuses", Long.toString(MROPE_PREFILL_TABLE_REUSES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.tableEvictions", Long.toString(MROPE_PREFILL_TABLE_EVICTIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.maxCachedTables", Integer.toString(Math.max(64, Integer.getInteger("kai.cuda.prefill.mropeGqa.maxCachedTables", 2048))));
        System.setProperty("kai.cuda.prefill.mropeGqa.gpu.ms", fmtMs(MROPE_PREFILL_GPU_NANOS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.certifications", Long.toString(MROPE_PREFILL_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.rejections", Long.toString(MROPE_PREFILL_REJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.cachedTables", Integer.toString(INSTANCE == null ? 0 : INSTANCE.sharedMropeTables.size()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.calls", Long.toString(MROPE_PREFILL_BATCH_CALLS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.tokens", Long.toString(MROPE_PREFILL_BATCH_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.microBatches", Long.toString(MROPE_PREFILL_BATCH_MICROBATCHES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.fallbacks", Long.toString(MROPE_PREFILL_BATCH_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.certifications", Long.toString(MROPE_PREFILL_BATCH_CERTIFICATIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.rejections", Long.toString(MROPE_PREFILL_BATCH_REJECTIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.gpu.ms", fmtMs(MROPE_PREFILL_BATCH_GPU_NANOS.get()));
        System.setProperty("kai.cuda.prefill.vram.state.ms", fmtMs(PREFILL_STATE_NANOS.get()));
        System.setProperty("kai.cuda.prefill.vram.restore.ms", fmtMs(PREFILL_RESTORE_NANOS.get()));
        System.setProperty("kai.cuda.prefill.vram.workspace.ms", fmtMs(PREFILL_WORKSPACE_NANOS.get()));
        System.setProperty("kai.cuda.prefill.vram.execution.ms", fmtMs(PREFILL_EXECUTION_NANOS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.d2h.ms", fmtMs(MROPE_PREFILL_BATCH_D2H_NANOS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.avoidedH2d.bytes", Long.toString(MROPE_PREFILL_BATCH_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.avoidedSync", Long.toString(MROPE_PREFILL_BATCH_AVOIDED_SYNC.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.microBatch", Integer.toString(Math.max(1,Integer.getInteger("kai.cuda.prefill.mropeGqa.microBatch",128))));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.residentCalls", Long.toString(MROPE_PREFILL_BATCH_RESIDENT_CALLS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.hostCalls", Long.toString(MROPE_PREFILL_BATCH_HOST_CALLS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.hostH2d.ms", fmtMs(MROPE_PREFILL_BATCH_HOST_H2D_NANOS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.attentionResidentHandoffs", Long.toString(MROPE_PREFILL_BATCH_ATTN_RESIDENT_HANDOFFS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.attentionAvoidedD2h.bytes", Long.toString(MROPE_PREFILL_BATCH_ATTN_AVOIDED_D2H_BYTES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.attentionMaterializations", Long.toString(MROPE_PREFILL_BATCH_ATTN_MATERIALIZATIONS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.batch.attentionMaterialize.ms", fmtMs(MROPE_PREFILL_BATCH_ATTN_MATERIALIZE_NANOS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.calls",Long.toString(MROPE_PREFILL_GRID_CALLS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.tokens",Long.toString(MROPE_PREFILL_GRID_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.microBatches",Long.toString(MROPE_PREFILL_GRID_MICROBATCHES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.fallbacks",Long.toString(MROPE_PREFILL_GRID_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.avoidedTokenGraphs",Long.toString(MROPE_PREFILL_GRID_AVOIDED_TOKEN_GRAPHS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.ropeBatchLaunches",Long.toString(MROPE_PREFILL_GRID_ROPE_BATCH_LAUNCHES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.avoidedTokenRopeLaunches",Long.toString(MROPE_PREFILL_GRID_AVOIDED_TOKEN_ROPE_LAUNCHES.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.grid.ropeTableUploads",Long.toString(MROPE_PREFILL_GRID_ROPE_TABLE_UPLOADS.get()));
        System.setProperty("kai.cuda.prefill.mropeGqa.authority", "GPU_IMROPE_CAUSAL_GQA_TRUE_GRID_PLUS_RESIDENT_LAYER_V6.32.0");
        System.setProperty("kai.cuda.attention.production.executions", Long.toString(EXECUTIONS.get()));
        System.setProperty("kai.cuda.attention.production.pipelineMs", fmtMs(PIPELINE_NANOS.get()));
        System.setProperty("kai.cuda.attention.production.h2dMs", fmtMs(H2D_NANOS.get()));
        System.setProperty("kai.cuda.attention.production.d2hMs", fmtMs(D2H_NANOS.get()));
        System.setProperty("kai.cuda.attention.production.bootstrapMs", fmtMs(BOOTSTRAP_NANOS.get()));
        System.setProperty("kai.cuda.attention.production.bootstrapBytes", Long.toString(BOOTSTRAP_BYTES.get()));
        System.setProperty("kai.cuda.attention.production.inputH2dBytes", Long.toString(INPUT_H2D_BYTES.get()));
        System.setProperty("kai.cuda.attention.rope.shared.uploads", Long.toString(ROPE_SHARED_UPLOADS.get()));
        System.setProperty("kai.cuda.attention.rope.shared.reuses", Long.toString(ROPE_SHARED_REUSES.get()));
        System.setProperty("kai.cuda.attention.rope.shared.h2dMs", fmtMs(ROPE_SHARED_H2D_NANOS.get()));
        System.setProperty("kai.cuda.attention.rope.shared.h2dBytes", Long.toString(ROPE_SHARED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.attention.rope.shared.avoidedH2dBytes", Long.toString(ROPE_SHARED_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.attention.rope.shared.avoidedSyncBarriers", Long.toString(ROPE_SHARED_REUSES.get()));
        System.setProperty("kai.cuda.attention.rope.shared.reallocations", Long.toString(ROPE_SHARED_REALLOCATIONS.get()));
        System.setProperty("kai.cuda.attention.noSync.dispatches", Long.toString(ATTENTION_NOSYNC_DISPATCHES.get()));
        System.setProperty("kai.cuda.attention.sync.calls", Long.toString(ATTENTION_SYNC_DISPATCHES.get()));
        System.setProperty("kai.cuda.attention.sync.ms", fmtMs(ATTENTION_SYNC_NANOS.get()));
        System.setProperty("kai.cuda.kvMirror.d2h.calls", Long.toString(KV_MIRROR_D2H_CALLS.get()));
        System.setProperty("kai.cuda.kvMirror.d2h.ms", fmtMs(KV_MIRROR_D2H_NANOS.get()));
        System.setProperty("kai.cuda.kvMirror.d2h.bytes", Long.toString(KV_MIRROR_D2H_BYTES.get()));
        System.setProperty("kai.cuda.kvMirror.dirtyMarks", Long.toString(KV_MIRROR_DIRTY_MARKS.get()));
        System.setProperty("kai.cuda.kvMirror.cleanCommits", Long.toString(KV_MIRROR_CLEAN_COMMITS.get()));
        System.setProperty("kai.cuda.kvMirror.checkpointCandidates", Long.toString(KV_MIRROR_CHECKPOINT_CANDIDATES.get()));
        System.setProperty("kai.cuda.kv.primary.enabled", System.getProperty("kai.cuda.kv.primary.enabled", "true"));
        System.setProperty("kai.cuda.kv.primary.hostMirror", Boolean.toString(hostMirrorRequested()));
        System.setProperty("kai.cuda.kv.primary.commits", Long.toString(GPU_KV_PRIMARY_COMMITS.get()));
        System.setProperty("kai.cuda.kv.primary.hostMirrorSkips", Long.toString(GPU_KV_HOST_MIRROR_SKIPS.get()));
        System.setProperty("kai.cuda.kv.primary.growD2dBytes", Long.toString(GPU_KV_GROW_D2D_BYTES.get()));
        System.setProperty("kai.cuda.kv.primary.releasedBytes", Long.toString(GPU_KV_RELEASED_BYTES.get()));
        System.setProperty("kai.cuda.kv.primary.authority", "CUDA_VRAM_KV_HOST_LAZY_FAIL_CLOSED_V6.36.0");
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.effective", Boolean.toString(KAICudaExecutionPolicy.kvTokenCheckpointEnabled()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.begins", Long.toString(TOKEN_CHECKPOINT_BEGINS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.commits", Long.toString(TOKEN_CHECKPOINT_COMMITS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.aborts", Long.toString(TOKEN_CHECKPOINT_ABORTS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.recoveries", Long.toString(TOKEN_CHECKPOINT_RECOVERIES.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.recoveryMode", "CPU_FULL_TOKEN_REPLAY_V6.32.0");
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.d2h.calls", Long.toString(TOKEN_CHECKPOINT_D2H_CALLS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.wait.ms", fmtMs(TOKEN_CHECKPOINT_WAIT_NANOS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.d2h.ms", fmtMs(TOKEN_CHECKPOINT_D2H_NANOS.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.d2h.bytes", Long.toString(TOKEN_CHECKPOINT_D2H_BYTES.get()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.avoidedBarriers", Long.toString(TOKEN_CHECKPOINT_AVOIDED_BARRIERS.get()));
        System.setProperty("kai.cuda.kvMirror.staging.d2d.calls", Long.toString(KV_STAGING_D2D_CALLS.get()));
        System.setProperty("kai.cuda.kvMirror.staging.d2d.bytes", Long.toString(KV_STAGING_D2D_BYTES.get()));
        System.setProperty("kai.cuda.kvMirror.staging.layers", Long.toString(KV_STAGING_LAYERS.get()));
        System.setProperty("kai.cuda.kvMirror.dirtyBitmap.peakLayers", Long.toString(DIRTY_BITMAP_PEAK.get()));
        System.setProperty("kai.cuda.recoveryJournal.state", INSTANCE == null ? "IDLE" : INSTANCE.recoveryJournal.state().name());
        System.setProperty("kai.cuda.recoveryJournal.commits", Long.toString(INSTANCE == null ? 0L : INSTANCE.recoveryJournal.commits()));
        System.setProperty("kai.cuda.recoveryJournal.aborts", Long.toString(INSTANCE == null ? 0L : INSTANCE.recoveryJournal.aborts()));
        System.setProperty("kai.cuda.recoveryJournal.samplerMode", INSTANCE == null ? "GREEDY" : INSTANCE.recoveryJournal.samplerMode());
        System.setProperty("kai.cuda.recoveryJournal.kvValidThrough", Integer.toString(INSTANCE == null ? -1 : INSTANCE.recoveryJournal.kvValidThrough()));
        System.setProperty("kai.cuda.recoveryJournal.ropePosition", Integer.toString(INSTANCE == null ? -1 : INSTANCE.recoveryJournal.ropePosition()));
        System.setProperty("kai.cuda.recoveryJournal.activationGeneration", Long.toString(INSTANCE == null ? 0L : INSTANCE.recoveryJournal.activationGeneration()));
        System.setProperty("kai.cuda.recoveryJournal.checkpointId", Long.toString(INSTANCE == null ? 0L : INSTANCE.recoveryJournal.checkpointId()));
        System.setProperty("kai.cuda.tokenChain.descriptor.authority", KAICudaTokenChainDescriptor.authority());
        System.setProperty("kai.cuda.tokenChain.layers", Long.toString(KAICudaTokenChainDescriptor.layers()));
        System.setProperty("kai.cuda.tokenChain.attnONoSyncLayers", Long.toString(KAICudaTokenChainDescriptor.attentionONoSyncLayers()));
        System.setProperty("kai.cuda.tokenChain.tokenCheckpoints", Long.toString(KAICudaTokenChainDescriptor.tokenCheckpoints()));
        System.setProperty("kai.cuda.kvMirror.checkpointRing.capacity", Integer.toString(INSTANCE == null ? KAICudaExecutionPolicy.checkpointRingCapacity() : INSTANCE.checkpointRing.capacity()));
        System.setProperty("kai.cuda.kvMirror.checkpointRing.nextIndex", Integer.toString(INSTANCE == null ? 0 : INSTANCE.checkpointRing.nextIndex()));
        System.setProperty("kai.cuda.kvMirror.multiTokenCheckpoint.effective", Boolean.toString(KAICudaExecutionPolicy.multiTokenCheckpointEffective()));
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.hostBuffers", "2");
        System.setProperty("kai.cuda.kvMirror.tokenCheckpoint.nextHostBuffer", Integer.toString(INSTANCE == null || INSTANCE.tokenCheckpointBuffers == null ? 0 : INSTANCE.tokenCheckpointBuffers.nextHostIndex));
        System.setProperty("kai.cuda.fence.autotuner.candidates", KAICudaFenceAutotuner.candidates());
        System.setProperty("kai.cuda.fence.autotuner.authority", KAICudaFenceAutotuner.authority());
        System.setProperty("kai.cuda.prefill.decodeHandoff.ready", Boolean.toString(KAICudaPrefillDecodeHandoff.ready()));
        System.setProperty("kai.cuda.prefill.decodeHandoff.authority", KAICudaPrefillDecodeHandoff.authority());
        System.setProperty("kai.cuda.kvMirror.lazy.requested", Boolean.toString(KAICudaExecutionPolicy.kvMirrorLazyEnabled()));
        System.setProperty("kai.cuda.kvMirror.lazy.effective", "false");
        System.setProperty("kai.cuda.kvMirror.checkpointIntervalTokens", Integer.toString(KAICudaExecutionPolicy.kvCheckpointIntervalTokens()));
        System.setProperty("kai.cuda.kvMirror.checkpointEffectiveIntervalTokens", Integer.toString(KAICudaExecutionPolicy.kvCheckpointEffectiveIntervalTokens()));
        System.setProperty("kai.cuda.kvMirror.replay.requested", Boolean.toString(KAICudaExecutionPolicy.kvReplayEnabled()));
        System.setProperty("kai.cuda.kvMirror.replay.effective", "false");
        System.setProperty("kai.cuda.residentEpoch.sequence", Long.toString(GPU_EPOCH_SEQUENCE.get()));
        System.setProperty("kai.cuda.residentEpoch.commits", Long.toString(GPU_EPOCH_COMMITS.get()));
        System.setProperty("kai.cuda.prefill.kvSeed.api.ready", Boolean.toString(KAICudaExecutionPolicy.gpuKvSeedApiEnabled()));
        System.setProperty("kai.cuda.prefill.kvSeed.api.calls", Long.toString(KV_SEED_API_CALLS.get()));
        System.setProperty("kai.cuda.attention.rope.preloadApi.calls", Long.toString(ROPE_PRELOAD_API_CALLS.get()));
        System.setProperty("kai.cuda.attention.production.outputD2hBytes", Long.toString(OUTPUT_D2H_BYTES.get()));
        System.setProperty("kai.cuda.attention.production.stateCreates", Long.toString(STATE_CREATES.get()));
        System.setProperty("kai.cuda.attention.production.stateReuses", Long.toString(STATE_REUSES.get()));
        System.setProperty("kai.cuda.attention.production.stateGrows", Long.toString(STATE_GROWS.get()));
        System.setProperty("kai.cuda.attention.production.failovers", Long.toString(FAILOVERS.get()));
        System.setProperty("kai.cuda.attention.production.shortContextCpuSkips", Long.toString(SHORT_CONTEXT_CPU_SKIPS.get()));
        System.setProperty("kai.cuda.attention.production.residencyOverrides", Long.toString(RESIDENCY_OVERRIDES.get()));
        System.setProperty("kai.cuda.attention.production.specializedChainOverrides", Long.toString(SPECIALIZED_CHAIN_OVERRIDES.get()));
        System.setProperty("kai.cuda.attention.production.anyQChainOverrides", Long.toString(ANYQ_CHAIN_OVERRIDES.get()));
        System.setProperty("kai.cuda.attention.production.specializedChainBypass", Boolean.toString(specializedChainBypassReady()));
        System.setProperty("kai.cuda.attention.production.anyQChainBypass", Boolean.toString(anyQChainBypassReady()));
        System.setProperty("kai.cuda.attention.production.localMinGpuTokens", Integer.toString(localMinGpuTokens()));
        System.setProperty("kai.cuda.attention.production.residentMinGpuTokens", Integer.toString(residentMinGpuTokens()));
        System.setProperty("kai.cuda.attention.production.minGpuTokens", Integer.toString(minGpuTokens()));
        System.setProperty("kai.cuda.attention.production.residencyChainActive", Boolean.toString(residencyChainActive()));
        System.setProperty("kai.cuda.qkvAttention.resident.executions", Long.toString(RESIDENT_EXECUTIONS.get()));
        System.setProperty("kai.cuda.qkvAttention.resident.validations", Long.toString(RESIDENT_VALIDATIONS.get()));
        System.setProperty("kai.cuda.qkvAttention.resident.validationFailures", Long.toString(RESIDENT_VALIDATION_FAILURES.get()));
        System.setProperty("kai.cuda.qkvAttention.resident.prepMs", fmtMs(RESIDENT_PREP_NANOS.get()));
        System.setProperty("kai.cuda.qkvAttention.resident.avoidedH2dBytes", Long.toString(RESIDENT_AVOIDED_H2D_BYTES.get()));
        System.setProperty("kai.cuda.qkvAttention.resident.avoidedQkvD2hBytes", Long.toString(RESIDENT_AVOIDED_QKV_D2H_BYTES.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.materializations", Long.toString(LAZY_ATTENTION_MATERIALIZATIONS.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.materializeMs", fmtMs(LAZY_ATTENTION_MATERIALIZE_NANOS.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.materializeBytes", Long.toString(LAZY_ATTENTION_MATERIALIZE_BYTES.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.materializeFailures", Long.toString(LAZY_ATTENTION_MATERIALIZE_FAILURES.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.avoidedBytes", Long.toString(LAZY_ATTENTION_AVOIDED_D2H_BYTES.get()));
        System.setProperty("kai.cuda.attention.lazyD2h.netAvoidedBytes", Long.toString(Math.max(0L, LAZY_ATTENTION_AVOIDED_D2H_BYTES.get() - LAZY_ATTENTION_MATERIALIZE_BYTES.get())));
        System.setProperty("kai.cuda.attention.production.authority", productionReady()
                ? (anyQChainBypassReady()
                    ? (specializedChainBypassReady()
                        ? "SPECIALIZED_Q4Q6_RESIDENT_CHAIN_FROM_FIRST_DECODE_TOKEN_LOCAL_CROSSOVER_"+localMinGpuTokens()
                        : "MIXED_ANYQ_RESIDENT_CHAIN_FROM_FIRST_DECODE_TOKEN_LOCAL_CROSSOVER_"+localMinGpuTokens())
                    : (residencyChainActive()
                        ? "RESIDENCY_AWARE_GPU_GE_"+minGpuTokens()+"_LOCAL_CROSSOVER_"+localMinGpuTokens()
                        : "HYBRID_CPU_LT_"+localMinGpuTokens()+"_GPU_KV_GQA"))
                : "CPU");
    }


    /** V6.32.0 decode-window wall accounted inside the CUDA attention runtime. */
    public static double productionGpuMillis() {
        return (H2D_NANOS.get() + PIPELINE_NANOS.get() + D2H_NANOS.get()
                + BOOTSTRAP_NANOS.get() + RESIDENT_PREP_NANOS.get()) / 1_000_000.0;
    }

    public static double productionH2dMillis() { return H2D_NANOS.get() / 1_000_000.0; }
    public static double productionPipelineMillis() { return PIPELINE_NANOS.get() / 1_000_000.0; }
    public static double productionD2hMillis() { return D2H_NANOS.get() / 1_000_000.0; }
    public static double productionBootstrapMillis() { return BOOTSTRAP_NANOS.get() / 1_000_000.0; }

    private static int localMinGpuTokens() {
        return Integer.getInteger("kai.cuda.attention.gqa.localMinGpuTokens",
                Integer.getInteger("kai.cuda.attention.gqa.minGpuTokens", Integer.MAX_VALUE));
    }

    private static int residentMinGpuTokens() {
        return Integer.getInteger("kai.cuda.attention.gqa.residentMinGpuTokens", localMinGpuTokens());
    }

    private static boolean residencyChainActive() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.attention.gqa.residencyAware", "true"))
                && Boolean.parseBoolean(System.getProperty("kai.cuda.qkvAttention.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.qkvAttention.resident.disabled")
                && Boolean.parseBoolean(System.getProperty("kai.cuda.attentionOutput.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.attentionOutput.resident.disabled")
                && Boolean.parseBoolean(System.getProperty("kai.cuda.postAttentionFfn.resident.enabled", "true"))
                && !Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.disabled")
                && (Boolean.getBoolean("kai.cuda.ffn.resident.certified")
                    || Boolean.getBoolean("kai.cuda.ffn.resident.mixedEligible"));
    }

    private static boolean specializedChainBypassReady() {
        return Boolean.getBoolean("kai.cuda.production.specializedFastPath")
                && Boolean.getBoolean("kai.cuda.attention.specializedChainBypass")
                && residencyChainActive()
                && Boolean.getBoolean("kai.cuda.qkv.group3.residencyCertified")
                && (Boolean.getBoolean("kai.cuda.ffn.resident.mixedEligible")
                    || Boolean.getBoolean("kai.cuda.ffn.resident.certified"));
    }

    private static boolean anyQChainBypassReady() {
        return Boolean.getBoolean("kai.cuda.production.enabled")
                && Boolean.getBoolean("kai.cuda.production.mixedPlanCertified")
                && Boolean.parseBoolean(System.getProperty("kai.cuda.attention.anyQChainBypass", "true"))
                && residencyChainActive()
                && (Boolean.getBoolean("kai.cuda.qkv.group3.mixedEligible")
                    || Boolean.getBoolean("kai.cuda.qkv.group3.residencyCertified"))
                && (Boolean.getBoolean("kai.cuda.ffn.resident.mixedEligible")
                    || Boolean.getBoolean("kai.cuda.ffn.resident.certified"))
                && Integer.getInteger("kai.cuda.quantPlan.failedTypes", 0) == 0;
    }

    private static int minGpuTokens() {
        return residencyChainActive() ? residentMinGpuTokens() : localMinGpuTokens();
    }

    private static void noteResidencyOverride(int position) {
        int tokens=position+1;
        if (residencyChainActive() && tokens>=residentMinGpuTokens() && tokens<localMinGpuTokens()) {
            RESIDENCY_OVERRIDES.incrementAndGet();
        }
    }

    private static String fmtMs(long nanos) { return String.format(Locale.ROOT, "%.6f", nanos / 1_000_000.0); }
    private static String rootMessage(Throwable failure) { Throwable r=failure; while(r.getCause()!=null)r=r.getCause(); return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage()); }

    private record MropeKey(int t, int x, int y, int z, int s0, int s1, int s2, int s3, int ropeDims, int freqBits) { }

    private static final class MropeDeviceTable implements AutoCloseable {
        final PhoenixCudaF32Primitives.Buffer cos, sin;
        MropeDeviceTable(PhoenixCudaF32Primitives.Buffer cos, PhoenixCudaF32Primitives.Buffer sin) {
            this.cos = cos; this.sin = sin;
        }
        @Override public void close() {
            try { cos.close(); } catch (Throwable ignored) { }
            try { sin.close(); } catch (Throwable ignored) { }
        }
    }

    private static final class TokenCheckpointBuffers implements AutoCloseable {
        final PhoenixCudaF32Primitives.Buffer device;
        final float[][] host = new float[2][];
        final int elements;
        int nextHostIndex;
        TokenCheckpointBuffers(PhoenixCudaF32Primitives cuda, int elements) {
            this.elements = elements;
            this.device = cuda.allocateFloats(elements);
            this.host[0] = new float[elements];
            this.host[1] = new float[elements];
        }
        @Override public void close() { try { device.close(); } catch (Exception ignored) { } }
    }

    private static final class TokenCheckpoint {
        final int position, layerCount, kvSize, hostBufferIndex;
        final KAILlamaDecoderKVCache decoderCache;
        final IdentityHashMap<KAILlamaBlockKVCache,Integer> layerIndex = new IdentityHashMap<>();
        final boolean[] staged;
        final long epochStart;
        long epochEnd;
        int stagedCount;
        boolean committed, aborted;
        TokenCheckpoint(int position, KAILlamaDecoderKVCache cache, int layerCount, int kvSize,
                long epochStart, int hostBufferIndex) {
            this.position=position; this.decoderCache=cache; this.layerCount=layerCount; this.kvSize=kvSize;
            this.epochStart=epochStart; this.hostBufferIndex=hostBufferIndex; this.staged=new boolean[layerCount];
            for (int i=0;i<layerCount;i++) layerIndex.put(cache.layer(i), i);
        }
    }

    /** V6.32.0 borrowed full-batch attention buffer. Ownership remains in this runtime. */
    static final class ResidentPrefillAttention {
        final long deviceAddress;
        final int batch, rows;
        final long generation;
        ResidentPrefillAttention(long deviceAddress,int batch,int rows,long generation){
            this.deviceAddress=deviceAddress;this.batch=batch;this.rows=rows;this.generation=generation;
        }
    }

    static ResidentPrefillAttention residentPrefillAttention(int batch,int rows){
        KAICudaAttentionGqaRuntime r=INSTANCE;
        if(r==null||r.closed||r.failed)return null;
        synchronized(r){
            ResidentPrefillAttention h=r.lastPrefillAttention;
            return h!=null&&h.batch==batch&&h.rows==rows?h:null;
        }
    }

    static boolean materializeResidentPrefillAttention(ResidentPrefillAttention handle,float[][] out){
        if(handle==null||out==null||out.length!=handle.batch)return false;
        KAICudaAttentionGqaRuntime r=INSTANCE;
        if(r==null||r.closed||r.failed)return false;
        synchronized(r){
            if(r.lastPrefillAttention!=handle||r.mropePrefillBatchWorkspace==null)return false;
            for(float[] row:out)if(row==null||row.length!=handle.rows)return false;
            long started=System.nanoTime();
            float[] flat=new float[Math.multiplyExact(handle.batch,handle.rows)];
            r.cuda.downloadInto(r.mropePrefillBatchWorkspace.attentionAll,flat,flat.length);
            for(int b=0;b<handle.batch;b++)System.arraycopy(flat,b*handle.rows,out[b],0,handle.rows);
            long ns=System.nanoTime()-started;
            MROPE_PREFILL_BATCH_ATTN_MATERIALIZATIONS.incrementAndGet();
            MROPE_PREFILL_BATCH_ATTN_MATERIALIZE_NANOS.addAndGet(ns);
            D2H_NANOS.addAndGet(ns);OUTPUT_D2H_BYTES.addAndGet((long)flat.length*Float.BYTES);
            publishMetrics();return true;
        }
    }

    static float[] materializeResidentPrefillAttentionRow(ResidentPrefillAttention handle,int row){
        if(handle==null||row<0||row>=handle.batch)return null;
        KAICudaAttentionGqaRuntime r=INSTANCE;
        if(r==null||r.closed||r.failed)return null;
        synchronized(r){
            if(r.lastPrefillAttention!=handle||r.mropePrefillBatchWorkspace==null)return null;
            float[] out=new float[handle.rows];
            try(PhoenixCudaF32Primitives.Buffer slice=r.cuda.slice(r.mropePrefillBatchWorkspace.attentionAll,row*handle.rows,handle.rows)){
                r.cuda.downloadInto(slice,out,handle.rows);
            }
            return out;
        }
    }

    private static final class MropePrefillBatchWorkspace implements AutoCloseable {
        final int batch,microBatch,qRows,kvRows,qHeads,capacity;
        final boolean flash;
        final PhoenixCudaF32Primitives.Buffer qUpload,kUpload,vUpload,scores,probabilities,attentionAll,mropeCos,mropeSin;
        final float[] hostRawQ,hostRawK,hostRawV,hostK,hostV,rowK,rowV,hostMropeCos,hostMropeSin;
        long mropeSignature=Long.MIN_VALUE;int mropeHalf=-1;
        MropePrefillBatchWorkspace(PhoenixCudaF32Primitives cuda,int batch,int microBatch,int qRows,int kvRows,int qHeads,int capacity,boolean hostUploads,boolean flash){
            this.batch=batch;this.microBatch=microBatch;this.qRows=qRows;this.kvRows=kvRows;this.qHeads=qHeads;this.capacity=capacity;this.flash=flash;
            // Resident QKV is already allocated in the shared MatVec context;
            // allocating duplicate upload buffers costs VRAM without use.
            qUpload=hostUploads?cuda.allocateFloats(Math.multiplyExact(batch,qRows)):null;
            kUpload=hostUploads?cuda.allocateFloats(Math.multiplyExact(batch,kvRows)):null;
            vUpload=hostUploads?cuda.allocateFloats(Math.multiplyExact(batch,kvRows)):null;
            scores=flash?null:cuda.allocateFloats(Math.multiplyExact(Math.multiplyExact(microBatch,qHeads),capacity));
            probabilities=flash?null:cuda.allocateFloats(Math.multiplyExact(Math.multiplyExact(microBatch,qHeads),capacity));
            attentionAll=cuda.allocateFloats(Math.multiplyExact(batch,qRows));
            int headDim=qRows/qHeads;int maxHalf=Math.max(1,headDim/2);mropeCos=cuda.allocateFloats(Math.multiplyExact(batch,maxHalf));mropeSin=cuda.allocateFloats(Math.multiplyExact(batch,maxHalf));
            hostMropeCos=new float[Math.multiplyExact(batch,maxHalf)];hostMropeSin=new float[Math.multiplyExact(batch,maxHalf)];
            hostRawQ=hostUploads?new float[Math.multiplyExact(batch,qRows)]:null;
            hostRawK=hostUploads?new float[Math.multiplyExact(batch,kvRows)]:null;
            hostRawV=hostUploads?new float[Math.multiplyExact(batch,kvRows)]:null;
            hostK=new float[Math.multiplyExact(batch,kvRows)];hostV=new float[Math.multiplyExact(batch,kvRows)];
            rowK=new float[kvRows];rowV=new float[kvRows];
        }
        long deviceBytes(){long bytes=0L;for(PhoenixCudaF32Primitives.Buffer b:new PhoenixCudaF32Primitives.Buffer[]{qUpload,kUpload,vUpload,scores,probabilities,attentionAll,mropeCos,mropeSin})if(b!=null)bytes+=b.byteSize();return bytes;}
        @Override public void close(){for(PhoenixCudaF32Primitives.Buffer b:new PhoenixCudaF32Primitives.Buffer[]{mropeSin,mropeCos,attentionAll,probabilities,scores,vUpload,kUpload,qUpload})if(b!=null)try{b.close();}catch(Throwable ignored){}}
    }

    private static final class State implements AutoCloseable {
        final int capacity,qHeads,kvHeads,dim,ropeDims;
        final boolean fp16,flash,flashPrefill;
        final FlashDecodeMode flashDecodeMode;
        final int flashDecodeSplits;
        final PhoenixCudaF32Primitives.Buffer q,k,v,kvK,kvV,scores,probabilities,attention,flashScratch;
        final PhoenixCudaF32Primitives.Buffer qBias,kBias,vBias,qNorm,kNorm;
        int usedPositions;
        boolean mirrorDirty;
        int mirrorHostReadyThrough;
        int mirrorCleanThrough;
        long pendingGpuEpoch;
        long committedGpuEpoch;
        State(PhoenixCudaF32Primitives cuda,PhoenixCudaFp16KvExperimental half,int capacity,
                KAILlamaTransformerBlockWeights w,boolean flashPrefill,FlashDecodeMode decodeMode,int splitParts){
            this.capacity=capacity;this.qHeads=w.headCount();this.kvHeads=w.kvHeadCount();this.dim=w.headDim();this.ropeDims=w.ropeDims();
            this.fp16=half!=null;
            this.flashPrefill=this.fp16 && flashPrefill;
            this.flashDecodeMode=this.fp16 ? decodeMode : FlashDecodeMode.MATRIX;
            this.flashDecodeSplits=this.flashDecodeMode==FlashDecodeMode.SPLIT_KV?splitParts:0;
            this.flash=this.flashPrefill || this.flashDecodeMode!=FlashDecodeMode.MATRIX;
            q=cuda.allocateFloats(qHeads*dim);k=cuda.allocateFloats(kvHeads*dim);v=cuda.allocateFloats(kvHeads*dim);
            kvK=fp16?half.allocateKvHalf(kvHeads,capacity,dim):cuda.allocateFloats(kvHeads*capacity*dim);
            kvV=fp16?half.allocateKvHalf(kvHeads,capacity,dim):cuda.allocateFloats(kvHeads*capacity*dim);
            // Decode Matrix is needed for a rejected decode gate or short
            // Split-KV prefixes. Prefill Flash retains its no-score workspace.
            boolean matrixDecode=this.flashDecodeMode!=FlashDecodeMode.WARP;
            scores=matrixDecode?cuda.allocateFloats(qHeads*capacity):null;
            probabilities=matrixDecode?cuda.allocateFloats(qHeads*capacity):null;
            flashScratch=this.flashDecodeMode==FlashDecodeMode.SPLIT_KV
                    ?cuda.allocateFloats(PhoenixCudaFlashSplitKv.scratchFloats(qHeads,this.flashDecodeSplits)):null;
            attention=cuda.allocateFloats(qHeads*dim);
            qBias=uploadOptional(cuda,w.queryBiasInternal());kBias=uploadOptional(cuda,w.keyBiasInternal());vBias=uploadOptional(cuda,w.valueBiasInternal());
            qNorm=uploadOptional(cuda,w.queryNormInternal());kNorm=uploadOptional(cuda,w.keyNormInternal());
        }
        private static PhoenixCudaF32Primitives.Buffer uploadOptional(PhoenixCudaF32Primitives cuda,float[] a){return a==null?null:cuda.upload(a);}
        long kvBytes(){ return (long)kvHeads * capacity * dim * (fp16 ? Short.BYTES : Float.BYTES) * 2L; }
        long copyKvPrefixFrom(PhoenixCudaF32Primitives cuda, State previous) {
            if (previous == null || previous.usedPositions <= 0) return 0L;
            if (!matches(previous.qHeads, previous.kvHeads, previous.dim, previous.ropeDims)
                    || fp16 != previous.fp16 || flash != previous.flash
                    || flashPrefill != previous.flashPrefill || flashDecodeMode != previous.flashDecodeMode
                    || flashDecodeSplits != previous.flashDecodeSplits)
                throw new IllegalArgumentException("CUDA KV growth geometry/format mismatch");
            int perHead = Math.multiplyExact(previous.usedPositions, dim);
            int elementBytes = fp16 ? Short.BYTES : Float.BYTES;
            for (int h=0; h<kvHeads; h++) {
                long src = (long)h * previous.capacity * dim * elementBytes;
                long dst = (long)h * capacity * dim * elementBytes;
                long count = (long)perHead * elementBytes;
                cuda.copyDeviceToDeviceAsyncBytes(previous.kvK, src, kvK, dst, count);
                cuda.copyDeviceToDeviceAsyncBytes(previous.kvV, src, kvV, dst, count);
            }
            cuda.synchronize();
            usedPositions = previous.usedPositions;
            mirrorDirty = previous.mirrorDirty;
            mirrorHostReadyThrough = previous.mirrorHostReadyThrough;
            mirrorCleanThrough = previous.mirrorCleanThrough;
            pendingGpuEpoch = previous.pendingGpuEpoch;
            committedGpuEpoch = previous.committedGpuEpoch;
            return (long)perHead * kvHeads * (fp16 ? Short.BYTES : Float.BYTES) * 2L;
        }
        boolean matches(int qh,int kvh,int d,int rd){return qHeads==qh&&kvHeads==kvh&&dim==d&&ropeDims==rd;}
        @Override public void close(){
            for(AutoCloseable b:new AutoCloseable[]{q,k,v,kvK,kvV,scores,probabilities,attention,flashScratch,qBias,kBias,vBias,qNorm,kNorm})
                if(b!=null)try{b.close();}catch(Exception ignored){}
        }
    }
}
