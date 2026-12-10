package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 adapter between the public llama.cpp-like lifecycle and the
 * V6.18/V6.20 forward engine.
 *
 * It deliberately keeps all tensor execution behind KAITensorExecutionRouter.
 * When Phoenix/AWT does not expose general compute, the router selects the
 * already-certified CPU fallback. No direct OpenGL path is introduced.
 */
public final class KAIBasicForwardInferenceEngine implements KAILlamaInferenceEngine {

    private static volatile KAIPrefillMetrics LAST_PREFILL_METRICS = KAIPrefillMetrics.zero();
    private static volatile KAIPrefillWorkspace.Snapshot LAST_PREFILL_WORKSPACE =
            KAIPrefillWorkspace.Snapshot.zero();
    private static volatile KAIDecodeWorkspace.Snapshot LAST_DECODE_WORKSPACE =
            KAIDecodeWorkspace.Snapshot.zero();

    /* V6.32.0: immutable model weights belong to the model, not each context. */
    private static final WeakHashMap<KAILlamaModel, KAILlamaForwardWeights> WEIGHT_CACHE =
            new WeakHashMap<>();
    private static final AtomicLong WEIGHT_CACHE_HITS = new AtomicLong();
    private static final AtomicLong WEIGHT_CACHE_MISSES = new AtomicLong();

    private volatile boolean gpuCapable;

    /** V6.32.0 diagnostics from the last real multi-token decode. */
    public static KAIPrefillMetrics lastPrefillMetrics() {
        return LAST_PREFILL_METRICS;
    }

    public static KAIPrefillWorkspace.Snapshot lastPrefillWorkspaceSnapshot() {
        return LAST_PREFILL_WORKSPACE;
    }

    public static KAIDecodeWorkspace.Snapshot lastDecodeWorkspaceSnapshot() {
        return LAST_DECODE_WORKSPACE;
    }

    public static long weightCacheHits() { return WEIGHT_CACHE_HITS.get(); }
    public static long weightCacheMisses() { return WEIGHT_CACHE_MISSES.get(); }

    /**
     * V6.32.0 stage-1 resident prefill/decode handoff. CPU causal prefill remains
     * authoritative, but its exact KV cache is reseeded into the existing CUDA
     * attention states before token 0 and the next RoPE table is preloaded. This
     * is the first production step toward Q/K/V->RoPE->Attention->O prefill
     * residency without changing prompt semantics.
     */
    public static PrefillDecodeHandoffResult activatePrefillDecodeHandoff(KAILlamaContext context) {
        Objects.requireNonNull(context, "context");
        if(!Boolean.getBoolean("kai.cuda.production.enabled")
                ||!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.decodeHandoff.activate","true"))) {
            System.setProperty("kai.cuda.prefill.decodeHandoff.active","false");
            return new PrefillDecodeHandoffResult(false,false,false,0.0);
        }
        ForwardKVCache kv=requireKv(context);
        ForwardContextState state=requireState(context);
        int position=kv.delegate.usedPositions();
        if (state.mropeActive) {
            // V6.32.0: IM-RoPE prefill is GPU-authoritative after the fresh
            // V6.24.x numerical gates. Reuse those exact per-layer GPU KV states
            // directly when all layers report the physical prompt position; only
            // reseed from the CPU mirror when residency is incomplete.
            long started = System.nanoTime();
            boolean seeded = false, rope = false;
            int logicalPosition = state.ropePositionForPhysical(position);
            boolean stage2KvAlreadyResident = KAICudaAttentionGqaRuntime.prefillKvAlreadyResident(
                    kv.delegate, position, state.weights.decoder());
            String authority = stage2KvAlreadyResident
                    ? "QWEN3VL_GPU_PREFILL_KV_REUSE_PLUS_LOGICAL_ROPE_V6.32.0"
                    : "QWEN3VL_CPU_EXACT_KV_RESEED_PLUS_LOGICAL_ROPE_V6.32.0";
            try {
                seeded = stage2KvAlreadyResident || KAICudaAttentionGqaRuntime.reseedGpuKvFromCheckpoint(
                        kv.delegate, position, state.weights.decoder());
                if (seeded) rope = KAICudaAttentionGqaRuntime.preloadSharedRope(
                        logicalPosition, state.weights.decoder().layer(0));
            } catch (Throwable failure) {
                System.out.println("[KAI-CUDA-PREFILL-DECODE-HANDOFF] mrope=true fallback=LAZY_CPU_TENSOR reason="
                        + failure.getClass().getSimpleName() + ":" + failure.getMessage());
            }
            double ms = (System.nanoTime() - started) / 1_000_000.0;
            boolean active = seeded && rope;
            System.setProperty("kai.cuda.prefill.decodeHandoff.active", Boolean.toString(active));
            System.setProperty("kai.cuda.prefill.decodeHandoff.seeded", Boolean.toString(seeded));
            System.setProperty("kai.cuda.prefill.decodeHandoff.ropePreloaded", Boolean.toString(rope));
            System.setProperty("kai.cuda.prefill.decodeHandoff.stage2Reuse", Boolean.toString(stage2KvAlreadyResident));
            System.setProperty("kai.cuda.prefill.decodeHandoff.seed.ms", String.format(java.util.Locale.ROOT, "%.6f", ms));
            System.setProperty("kai.cuda.prefill.decodeHandoff.authority", authority);
            System.out.printf(java.util.Locale.ROOT,
                    "[KAI-CUDA-PREFILL-DECODE-HANDOFF] active=%s seeded=%s ropePreloaded=%s stage2Reuse=%s position=%d logicalPosition=%d ms=%.3f authority=%s%n",
                    active, seeded, rope, stage2KvAlreadyResident, position, logicalPosition, ms, authority);
            return new PrefillDecodeHandoffResult(active,seeded,rope,ms);
        }
        if(position<=0||state.weights.decoder().layerCount()==0) return new PrefillDecodeHandoffResult(false,false,false,0.0);
        long started=System.nanoTime();
        boolean seeded=false,rope=false;
        long stage2Gpu=parseLongProperty("kai.cuda.prefill.attentionStage2.gpuTokens");
        long stage2Fallback=parseLongProperty("kai.cuda.prefill.attentionStage2.cpuFallbackTokens");
        boolean stage2KvAlreadyResident=stage2Gpu>0L&&stage2Fallback==0L;
        String authority=stage2KvAlreadyResident
                ? "GPU_PREFILL_STAGE2_KV_ALREADY_RESIDENT_PLUS_NEXT_ROPE_V6.32.0"
                : "CPU_PREFILL_EXACT_KV_TO_GPU_RESEED_PLUS_NEXT_ROPE_V6.32.0";
        try {
            if(stage2KvAlreadyResident) seeded=true;
            else seeded=KAICudaAttentionGqaRuntime.reseedGpuKvFromCheckpoint(kv.delegate,position,state.weights.decoder());
            if(seeded) rope=KAICudaAttentionGqaRuntime.preloadSharedRope(position,state.weights.decoder().layer(0));
        } catch(Throwable failure) {
            System.out.println("[KAI-CUDA-PREFILL-DECODE-HANDOFF] active=false fallback=LAZY_TOKEN0_BOOTSTRAP reason="+failure.getClass().getSimpleName()+":"+failure.getMessage());
        }
        double ms=(System.nanoTime()-started)/1_000_000.0;
        boolean active=seeded&&rope;
        System.setProperty("kai.cuda.prefill.decodeHandoff.active",Boolean.toString(active));
        System.setProperty("kai.cuda.prefill.decodeHandoff.seeded",Boolean.toString(seeded));
        System.setProperty("kai.cuda.prefill.decodeHandoff.ropePreloaded",Boolean.toString(rope));
        System.setProperty("kai.cuda.prefill.decodeHandoff.seed.ms",String.format(java.util.Locale.ROOT,"%.6f",ms));
        System.setProperty("kai.cuda.prefill.decodeHandoff.stage2Reuse",Boolean.toString(stage2KvAlreadyResident));
        System.setProperty("kai.cuda.prefill.decodeHandoff.authority",authority);
        System.out.printf(java.util.Locale.ROOT,"[KAI-CUDA-PREFILL-DECODE-HANDOFF] active=%s seeded=%s ropePreloaded=%s stage2Reuse=%s position=%d layers=%d ms=%.3f authority=%s%n",
                active,seeded,rope,stage2KvAlreadyResident,position,state.weights.decoder().layerCount(),ms,authority);
        return new PrefillDecodeHandoffResult(active,seeded,rope,ms);
    }

    public record PrefillDecodeHandoffResult(boolean active, boolean seeded, boolean ropePreloaded, double millis) { }

    private static long parseLongProperty(String key) {
        try { return Long.parseLong(System.getProperty(key,"0")); }
        catch (NumberFormatException ex) { return 0L; }
    }

    private static synchronized KAILlamaForwardWeights sharedWeights(KAILlamaModel model) {
        KAILlamaForwardWeights cached = WEIGHT_CACHE.get(model);
        if (cached != null) {
            WEIGHT_CACHE_HITS.incrementAndGet();
            return cached;
        }
        KAILlamaForwardWeights loaded = KAILlamaForwardWeights.fromModel(model);
        WEIGHT_CACHE.put(model, loaded);
        WEIGHT_CACHE_MISSES.incrementAndGet();
        return loaded;
    }

    /** V6.32.0 retains exact immutable matrix identities for CUDA preload/dispatch. */
    public static KAILlamaForwardWeights sharedWeightsForCudaPreload(KAILlamaModel model) {
        return sharedWeights(Objects.requireNonNull(model, "model"));
    }

    @Override
    public KAIKVCache createKVCache(
            KAILlamaModel model,
            KAILlamaContextParams params,
            PhoenixGpuCompute compute) {

        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(params, "params");
        Objects.requireNonNull(compute, "compute");

        KAILlamaArchitectureConfig config = KAILlamaArchitectureConfig.fromModel(model);
        int capacity = Math.max(1, Math.min(params.contextSize, config.contextTrain()));
        KAIKVCacheProvider.KAIKVCacheEstimate estimate = KAIKVCacheProvider.estimateF32(
                config.layerCount(), capacity, config.kvHeadCount(), config.headDim());

        boolean gpuPrimary = model.gpuBacked()
                && params.kvCacheOnGpu
                && Boolean.parseBoolean(System.getProperty("kai.cuda.kv.primary.enabled", "true"));
        KAIKVCacheProvider provider = gpuPrimary
                ? KAIKVCacheProvider.growableOffHeapF32()
                : KAIKVCacheProvider.systemDefault();

        long maxConfigured = Long.getLong("kai.llama.kv.maxBytes", 0L);
        if (maxConfigured > 0L && estimate.totalBytes() > maxConfigured) {
            provider.close();
            throw new IllegalStateException(
                    "KV cache preflight rejected: required=" + estimate.totalBytes()
                    + " configuredMax=" + maxConfigured
                    + " context=" + capacity
                    + " provider=" + provider.name());
        }

        System.out.println(KAIEngineServiceTrace.stamped("[KAI-KV-CACHE]") + " stage=PREFLIGHT provider=" + provider.name()
                + " authority=" + (gpuPrimary ? "CUDA_VRAM_PRIMARY" : "HOST_PRIMARY")
                + " context=" + capacity
                + " layers=" + config.layerCount()
                + " kvHeads=" + config.kvHeadCount()
                + " headDim=" + config.headDim()
                + " keyBytes=" + estimate.keyBytes()
                + " valueBytes=" + estimate.valueBytes()
                + " totalBytes=" + estimate.totalBytes()
                + " plannedVramBytes=" + (gpuPrimary ? estimate.totalBytes() : 0L)
                + " javaHeapBytes=0"
                + " nativeHostBytesInitial=" + provider.nativeBytesAllocated());

        KAILlamaDecoderKVCache delegate;
        try {
            delegate = new KAILlamaDecoderKVCache(
                    config.layerCount(), capacity, config.kvHeadCount(), config.headDim(),
                    provider, gpuPrimary);
        } catch (Throwable failure) {
            try { provider.close(); } catch (Throwable ignored) { }
            throw failure;
        }

        System.out.println(KAIEngineServiceTrace.stamped("[KAI-KV-CACHE]") + " stage=READY provider=" + delegate.storageProvider()
                + " authority=" + (gpuPrimary ? "CUDA_VRAM_PRIMARY" : "HOST_PRIMARY")
                + " context=" + capacity
                + " hostNativeBytes=" + delegate.nativeBytesAllocated()
                + " heapBytes=" + delegate.heapBytesAllocated()
                + " hostMirror=" + (gpuPrimary ? "LAZY" : "FULL"));

        // PhoenixGpuCompute is only a compatibility surface. Direct CUDA is
        // selected by the certified KAICuda* runtimes and model backend.
        gpuCapable = model.gpuBacked();
        return new ForwardKVCache(delegate);
    }

    @Override
    public KAIContextState createContextState(
            KAILlamaModel model,
            KAILlamaContextParams params,
            PhoenixGpuCompute compute) {

        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(params, "params");
        Objects.requireNonNull(compute, "compute");

        // The GGUF's real attention width may exceed embedding/head_count
        // (Qwen3 dense with Q/K head_dim=128 and embedding/head_count=80).
        // Keep this stage visible: it precedes the potentially lengthy CPU
        // autotune and previously produced no logs after KV-CACHE READY.
        final long contextLoadStarted = System.nanoTime();
        System.out.printf(java.util.Locale.ROOT,
                "[KAI-CONTEXT-INIT] stage=WEIGHTS_BEGIN architecture=%s gpuBacked=%s%n",
                model.architecture(), model.gpuBacked());
        KAILlamaForwardWeights weights = sharedWeights(model);
        System.out.printf(java.util.Locale.ROOT,
                "[KAI-CONTEXT-INIT] stage=WEIGHTS_READY architecture=%s layers=%d headDim=%d embedding=%d ms=%.3f%n",
                model.architecture(), weights.config().layerCount(),
                weights.config().headDim(), weights.config().embeddingSize(),
                (System.nanoTime() - contextLoadStarted) / 1_000_000.0);
        if (weights.config().usesInputMrope()) {
            System.setProperty("kai.cuda.mrope.decode.certified", "false");
            System.setProperty("kai.cuda.mrope.decode.selected", "false");
            System.setProperty("kai.cuda.mrope.decode.runtimeFallback", "false");
        }
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        // CPU autotuning measures full model projections and can take a long
        // time on the first load of a new GGUF. For GPU-resident dense Qwen3
        // with independent (wide) attention heads, prefer the already working
        // baseline CPU fallback rather than blocking GPU-first startup on
        // CPU benchmarks. This is narrowly scoped: existing conventional
        // models and explicit CPU placements keep their original behavior.
        boolean wideQwen3OnGpu = model.gpuBacked()
                && "qwen3".equalsIgnoreCase(model.architecture())
                && (long) weights.config().headCount() * weights.config().headDim()
                        != weights.config().embeddingSize();
        boolean skipWideGpuCpuAutotune = wideQwen3OnGpu
                && Boolean.parseBoolean(System.getProperty(
                        "kai.qwen3.wideGpu.skipCpuAutotune", "true"));
        // v6.54.37: the vision-language GGUF on a GPU placement does not need
        // a fresh full-model CPU benchmark before the first visual inference.
        // Keep the established CPU kernels as fallback and preserve explicit
        // CPU placement / opt-out behavior. No CUDA feature is certified here.
        boolean skipVlGpuCpuAutotune = model.gpuBacked()
                && "qwen3vl".equalsIgnoreCase(model.architecture())
                && Boolean.parseBoolean(System.getProperty(
                        "kai.qwen3vl.gpu.skipCpuAutotune", "true"));
        if (!(compute.supportsCompute() && compute.supportsStorageBuffers())) {
            if (skipVlGpuCpuAutotune) {
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-CONTEXT-INIT] stage=CPU_AUTOTUNE_SKIP reason=QWEN3VL_GPU_FIRST "
                        + "headDim=%d embedding=%d cpuFallback=BASELINE property=kai.qwen3vl.gpu.skipCpuAutotune%n",
                        weights.config().headDim(), weights.config().embeddingSize());
            } else if (skipWideGpuCpuAutotune) {
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-CONTEXT-INIT] stage=CPU_AUTOTUNE_SKIP reason=WIDE_QWEN3_GPU_FIRST "
                        + "headDim=%d embedding=%d cpuFallback=BASELINE property=kai.qwen3.wideGpu.skipCpuAutotune%n",
                        weights.config().headDim(), weights.config().embeddingSize());
            } else {
                System.out.println("[KAI-CONTEXT-INIT] stage=CPU_AUTOTUNE_BEGIN");
                KAICpuThreadAutotuner.tuneOnce(model, weights, router);
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-CONTEXT-INIT] stage=CPU_AUTOTUNE_READY elapsedMs=%.3f%n",
                        (System.nanoTime() - contextLoadStarted) / 1_000_000.0);
            }
            // Keep the same prefill phase selection even for the baseline
            // fallback. The pre-existing CPU and CUDA paths remain available.
            KAICpuThreadAutotuner.selectPrefillPhase();
        }
        System.out.printf(java.util.Locale.ROOT,
                "[KAI-CONTEXT-INIT] stage=CONTEXT_READY architecture=%s elapsedMs=%.3f%n",
                model.architecture(), (System.nanoTime() - contextLoadStarted) / 1_000_000.0);
        KAIPrefillWorkspace prefillWorkspace = new KAIPrefillWorkspace();
        KAIDecodeWorkspace decodeWorkspace = new KAIDecodeWorkspace();
        gpuCapable = model.gpuBacked();
        return new ForwardContextState(
                weights,
                new KAILlamaForwardEngine(router, prefillWorkspace, decodeWorkspace),
                prefillWorkspace,
                decodeWorkspace);
    }

    @Override
    public int encode(
            KAILlamaContext context,
            KAILlamaBatch batch,
            PhoenixGpuCompute compute) {
        return -1; // decoder-only models
    }

    @Override
    public int decode(
            KAILlamaContext context,
            KAILlamaBatch batch,
            PhoenixGpuCompute compute) {

        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(batch, "batch");
        Objects.requireNonNull(compute, "compute");

        if (!batch.usesTokens() && !batch.usesEmbeddings()) {
            throw new IllegalArgumentException("decode batch has neither tokens nor embeddings");
        }

        ForwardKVCache kv = requireKv(context);
        ForwardContextState state = requireState(context);
        state.beginBatch();
        state.markPending();

        try {
            for (int i = 0; i < batch.tokenCount(); i++) {
                if (batch.sequenceCount(i) != 1 || batch.sequenceId(i, 0) != 0) {
                    throw new UnsupportedOperationException(
                            "V6.32.0 interactive forward supports one sequence (id=0)");
                }
            }

            if (batch.tokenCount() > 1) {
                if (!(compute.supportsCompute() && compute.supportsStorageBuffers())) {
                    KAICpuThreadAutotuner.selectPrefillPhase();
                }
                // V6.32.0: causal prompt prefill is layer-major and every
                // projection returns measured physical-batch diagnostics.
                LAST_PREFILL_METRICS = KAIPrefillMetrics.zero();
                LAST_PREFILL_WORKSPACE = KAIPrefillWorkspace.Snapshot.zero();
                // V6.32.0: causal prompt prefill is layer-major and uses
                // batched weight projections. Positions remain contiguous and
                // the same physical KV cache is committed exactly once.
                int startPosition = kv.delegate.usedPositions();
                boolean[] logitsMask = new boolean[batch.tokenCount()];
                for (int i = 0; i < batch.tokenCount(); i++) {
                    int expected = startPosition + i;
                    if (batch.position(i) != expected) {
                        throw new IllegalArgumentException(
                                "Non-contiguous prefill position: expected "
                                + expected + ", got " + batch.position(i));
                    }
                    logitsMask[i] = batch.outputLogits(i);
                }

                KAILlamaForwardEngine.BatchResult result;
                if (batch.usesTokens()) {
                    int[] tokens = new int[batch.tokenCount()];
                    for (int i = 0; i < tokens.length; i++) tokens[i] = batch.token(i);
                    result = state.forward.forwardBatch(
                            tokens, startPosition, logitsMask, state.weights, kv.delegate);
                    state.clearMrope();
                } else {
                    int expectedEmbedding = state.weights.config().embeddingSize();
                    int expectedMultimodal = state.weights.config().multimodalInputWidth();
                    if (batch.embeddingSize() != expectedEmbedding
                            && batch.embeddingSize() != expectedMultimodal) {
                        throw new IllegalArgumentException(
                                "multimodal embedding width=" + batch.embeddingSize()
                                + " expectedBase=" + expectedEmbedding
                                + " expectedDeepstack=" + expectedMultimodal);
                    }
                    float[][] embeddings = new float[batch.tokenCount()][batch.embeddingSize()];
                    for (int i = 0; i < embeddings.length; i++) batch.copyEmbedding(i, embeddings[i]);
                    int[][] mropePositions = batch.hasCustomRopePositions()
                            ? batch.ropePositionsCopy() : null;
                    result = state.forward.forwardBatchEmbeddings(
                            embeddings, startPosition, logitsMask, state.weights, kv.delegate, mropePositions);
                    if (mropePositions != null) {
                        int physicalNext = kv.delegate.usedPositions();
                        int logicalNext = batch.nextLogicalRopePosition();
                        state.setMrope(logicalNext - physicalNext);
                        String mropeAuthority = Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.selected")
                                && Long.parseLong(System.getProperty("kai.cuda.prefill.mropeGqa.batch.tokens", "0")) > 0
                                ? "QWEN3VL_CUDA_IMROPE_GQA_RESIDENT_BATCH_ATTNO_DEVICE_V6.32.0"
                                : (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.selected")
                                    ? "QWEN3VL_CUDA_IMROPE_GQA_TOKEN_V6.32.0"
                                    : "QWEN3VL_MTMD_CPU_TENSOR_GQA_V6.32.0");
                        System.out.printf(java.util.Locale.ROOT,
                                "[KAI-MROPE-PREFILL] active=true physicalNext=%d logicalNext=%d offset=%d sections=%s authority=%s%n",
                                physicalNext, logicalNext, state.ropePositionOffset,
                                java.util.Arrays.toString(state.weights.config().ropeDimensionSections()), mropeAuthority);
                    } else {
                        state.clearMrope();
                    }
                }
                LAST_PREFILL_METRICS = result.prefillMetrics();
                long expectedProjections = (long) state.weights.decoder().layerCount() * 7L;
                long expectedVectors = expectedProjections * batch.tokenCount();
                if (LAST_PREFILL_METRICS.projections() != expectedProjections
                        || LAST_PREFILL_METRICS.vectors() != expectedVectors) {
                    throw new IllegalStateException(
                            "V6.32.0 measured prefill count mismatch: expected projections="
                            + expectedProjections + ", vectors=" + expectedVectors
                            + ", actual=" + LAST_PREFILL_METRICS);
                }
                if (!LAST_PREFILL_METRICS.usedPhysicalBatch()) {
                    System.out.println(
                            "[KAI-PREFILL] physicalBatchProjections=0 fallbackProjections="
                            + LAST_PREFILL_METRICS.fallbackProjections()
                            + " countsValidated=true mode=CPU_FAILOVER_VALID");
                }
                if (result.gpuLogitsHandle() != null) {
                    state.addGpuLogits(result.gpuLogitsHandle(), result.gpuGreedyToken());
                } else {
                    for (float[] row : result.logitsInternal()) {
                        state.addLogits(row);
                    }
                }
                state.prefillWorkspace.clearTransientReferences();
                LAST_PREFILL_WORKSPACE = state.prefillWorkspace.snapshot();
            } else {
                if (!(compute.supportsCompute() && compute.supportsStorageBuffers())) {
                    KAICpuThreadAutotuner.selectDecodePhase();
                }
                int position = batch.position(0);
                if (position != kv.delegate.usedPositions()) {
                    throw new IllegalArgumentException(
                            "Non-contiguous decode position: expected "
                            + kv.delegate.usedPositions() + ", got " + position);
                }
                int ropePosition = state.ropePositionForPhysical(position);
                boolean mropeSafeDecode = state.mropeActive;
                KAILlamaForwardEngine.ReusableResult result;
                if (batch.usesEmbeddings()) {
                    int expectedEmbedding = state.weights.config().embeddingSize();
                    if (batch.embeddingSize() != expectedEmbedding) {
                        throw new IllegalArgumentException(
                                "multimodal embedding width=" + batch.embeddingSize()
                                + " expected=" + expectedEmbedding);
                    }
                    float[] inputEmbedding = new float[expectedEmbedding];
                    batch.copyEmbedding(0, inputEmbedding);
                    result = state.forward.forwardEmbeddingReusable(
                            inputEmbedding, position, ropePosition, state.weights, kv.delegate, mropeSafeDecode);
                    LAST_DECODE_WORKSPACE = result.workspaceSnapshot();
                    if (batch.outputLogits(0)) {
                        if (result.gpuLogitsHandle() != null) {
                            state.addGpuLogits(result.gpuLogitsHandle(), result.gpuGreedyToken());
                        } else {
                            state.addLogitsOwned(result.logitsInternal());
                        }
                    }
                } else if (mropeSafeDecode || !(compute.supportsCompute() && compute.supportsStorageBuffers())) {
                    result = state.forward.forwardTokenReusable(
                            batch.token(0), position, ropePosition, state.weights, kv.delegate, mropeSafeDecode);
                    LAST_DECODE_WORKSPACE = result.workspaceSnapshot();
                    if (batch.outputLogits(0)) {
                        if (result.gpuLogitsHandle() != null) {
                            state.addGpuLogits(result.gpuLogitsHandle(), result.gpuGreedyToken());
                        } else {
                            state.addLogitsOwned(result.logitsInternal());
                        }
                    }
                } else {
                    // Future GPU-general route retains the legacy routed path.
                    KAILlamaForwardEngine.Result legacy = state.forward.forwardToken(
                            batch.token(0), position, state.weights, kv.delegate);
                    if (batch.outputLogits(0)) {
                        state.addLogits(legacy.logitsInternal());
                    }
                }
            }

            if (state.logitsCount() == 0) {
                throw new IllegalArgumentException(
                        "decode batch did not request any logits output");
            }

            return 0;
        } finally {
            state.markCompleted();
        }
    }

    @Override
    public float[] getLogits(KAILlamaContext context) {
        return requireState(context).lastLogits();
    }

    @Override
    public float[] getLogits(KAILlamaContext context, int index) {
        ForwardContextState state = requireState(context);
        return index < 0 ? state.lastLogits() : state.logits(index);
    }

    @Override
    public boolean hasGpuGreedyToken(KAILlamaContext context) {
        return requireState(context).hasGpuGreedyToken();
    }

    @Override
    public int getGpuGreedyToken(KAILlamaContext context) {
        return requireState(context).gpuGreedyToken();
    }

    @Override
    public boolean supportsEncode() {
        return false;
    }

    @Override
    public boolean supportsDecode() {
        return true;
    }

    @Override
    public boolean usesGpu() {
        return gpuCapable;
    }

    private static ForwardKVCache requireKv(KAILlamaContext context) {
        KAIKVCache cache = context.kvCache();
        if (!(cache instanceof ForwardKVCache result)) {
            throw new IllegalStateException("Unexpected KAI KV cache implementation");
        }
        return result;
    }

    private static ForwardContextState requireState(KAILlamaContext context) {
        KAIContextState state = context.state();
        if (!(state instanceof ForwardContextState result)) {
            throw new IllegalStateException("Unexpected KAI context state implementation");
        }
        return result;
    }

    private static final class ForwardKVCache implements KAIKVCache {
        private final KAILlamaDecoderKVCache delegate;
        private volatile boolean closed;

        ForwardKVCache(KAILlamaDecoderKVCache delegate) {
            this.delegate = Objects.requireNonNull(delegate, "delegate");
        }

        @Override public KAIKVType keyType() { return KAIKVType.F32; }
        @Override public KAIKVType valueType() { return KAIKVType.F32; }
        @Override public long capacity() { return delegate.capacity(); }
        @Override public int maxSequences() { return 1; }
        @Override public long usedPositions() { ensureOpen(); return delegate.usedPositions(); }
        @Override public long usedPositions(int sequenceId) {
            if (sequenceId != 0) return 0;
            return usedPositions();
        }
        @Override public KAITensorLocation location() {
            return delegate.gpuPrimary() ? KAITensorLocation.VRAM : KAITensorLocation.RAM;
        }
        @Override public long keyBytes() {
            if (!delegate.gpuPrimary()) return bytesPerSide();
            return KAICudaAttentionGqaRuntime.deviceKvBytes(delegate) / 2L;
        }
        @Override public long valueBytes() {
            if (!delegate.gpuPrimary()) return bytesPerSide();
            return KAICudaAttentionGqaRuntime.deviceKvBytes(delegate) / 2L;
        }

        private long bytesPerSide() {
            return Math.multiplyExact(
                    Math.multiplyExact(
                            Math.multiplyExact((long) delegate.layerCount(), delegate.capacity()),
                            delegate.kvHeadCount()),
                    Math.multiplyExact((long) delegate.headDim(), Float.BYTES));
        }

        @Override
        public void reserve(int sequenceId, long position, int count) {
            ensureOpen();
            if (sequenceId != 0 || count < 0 || position != delegate.usedPositions()
                    || position + count > delegate.capacity()) {
                throw new IllegalArgumentException("Invalid forward KV reservation");
            }
        }

        @Override
        public void commit(int sequenceId, long position, int count) {
            ensureOpen();
            if (sequenceId != 0 || count < 0
                    || delegate.usedPositions() != position + count) {
                throw new IllegalArgumentException("Forward KV commit does not match physical cache");
            }
        }

        @Override public void clearSequence(int sequenceId) {
            ensureOpen();
            if (sequenceId == 0) {
                KAICudaAttentionGqaRuntime.releaseDecoderKv(delegate);
                delegate.clear();
            }
        }

        @Override
        public void remove(int sequenceId, long fromPosition, long toPosition) {
            ensureOpen();
            if (sequenceId != 0) return;
            if (fromPosition == 0 && toPosition >= delegate.usedPositions()) {
                KAICudaAttentionGqaRuntime.releaseDecoderKv(delegate);
                delegate.clear();
                return;
            }
            throw new UnsupportedOperationException(
                    "Partial KV removal is not yet supported by the contiguous forward cache");
        }

        @Override
        public void copySequence(int sourceSequenceId, int targetSequenceId,
                                 long fromPosition, long toPosition) {
            throw new UnsupportedOperationException("Single-sequence forward cache");
        }

        @Override public void clear() {
            ensureOpen();
            KAICudaAttentionGqaRuntime.releaseDecoderKv(delegate);
            delegate.clear();
        }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() {
            if (!closed) {
                closed = true;
                KAICudaAttentionGqaRuntime.releaseDecoderKv(delegate);
                delegate.close();
            }
        }

        private void ensureOpen() {
            if (closed) throw new IllegalStateException("KV cache is closed");
        }
    }

    private static final class ForwardContextState implements KAIContextState {
        private final KAILlamaForwardWeights weights;
        private final KAILlamaForwardEngine forward;
        private final KAIPrefillWorkspace prefillWorkspace;
        private final KAIDecodeWorkspace decodeWorkspace;
        private final List<float[]> logits = new ArrayList<>();
        private KAICudaQ4KRuntime.GpuLogitsHandle gpuLogitsHandle;
        private int gpuGreedyToken = KAILlama.TOKEN_NULL;
        private boolean mropeActive;
        private int ropePositionOffset;
        private volatile boolean pending;
        private volatile boolean closed;

        ForwardContextState(
                KAILlamaForwardWeights weights,
                KAILlamaForwardEngine forward,
                KAIPrefillWorkspace prefillWorkspace,
                KAIDecodeWorkspace decodeWorkspace) {
            this.weights = Objects.requireNonNull(weights, "weights");
            this.forward = Objects.requireNonNull(forward, "forward");
            this.prefillWorkspace = Objects.requireNonNull(prefillWorkspace, "prefillWorkspace");
            this.decodeWorkspace = Objects.requireNonNull(decodeWorkspace, "decodeWorkspace");
        }

        void beginBatch() {
            ensureOpen();
            logits.clear();
            gpuLogitsHandle = null;
            gpuGreedyToken = KAILlama.TOKEN_NULL;
        }
        void addLogits(float[] row) { ensureOpen(); logits.add(row.clone()); }
        void addLogitsOwned(float[] row) {
            ensureOpen();
            logits.add(Objects.requireNonNull(row, "row"));
        }
        void addGpuLogits(KAICudaQ4KRuntime.GpuLogitsHandle handle, int token) {
            ensureOpen();
            gpuLogitsHandle = Objects.requireNonNull(handle, "handle");
            gpuGreedyToken = token;
        }
        boolean hasGpuGreedyToken() {
            ensureOpen();
            return gpuLogitsHandle != null && gpuGreedyToken != KAILlama.TOKEN_NULL;
        }
        int gpuGreedyToken() {
            ensureOpen();
            if (!hasGpuGreedyToken()) throw new IllegalStateException("GPU greedy token unavailable");
            return gpuGreedyToken;
        }

        void setMrope(int offset) {
            mropeActive = true;
            ropePositionOffset = offset;
        }
        void clearMrope() {
            mropeActive = false;
            ropePositionOffset = 0;
        }
        int ropePositionForPhysical(int physicalPosition) {
            return mropeActive ? Math.addExact(physicalPosition, ropePositionOffset) : physicalPosition;
        }

        @Override public long usedBytes() {
            long bytes = 0;
            for (float[] row : logits) bytes += (long) row.length * Float.BYTES;
            return bytes;
        }
        @Override public long capacityBytes() { return usedBytes(); }
        @Override public int logitsCount() {
            ensureOpen();
            return logits.isEmpty() && gpuLogitsHandle != null ? 1 : logits.size();
        }
        @Override public int logitsSize() {
            ensureOpen();
            if (!logits.isEmpty()) return logits.get(0).length;
            return gpuLogitsHandle != null ? gpuLogitsHandle.size() : weights.config().vocabSize();
        }
        @Override public float[] logits(int index) {
            ensureOpen();
            if (logits.isEmpty() && gpuLogitsHandle != null) {
                if (index != 0) throw new IndexOutOfBoundsException("logits index=" + index);
                float[] materialized = KAICudaQ4KRuntime.materializeGpuLogits(gpuLogitsHandle);
                logits.add(materialized);
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-CUDA-LOGITS] materialize=FULL_D2H floats=%d bytes=%d reason=getLogits%n",
                        materialized.length, (long)materialized.length * Float.BYTES);
            }
            if (index < 0 || index >= logits.size()) {
                throw new IndexOutOfBoundsException("logits index=" + index);
            }
            return logits.get(index).clone();
        }
        @Override public boolean hasPendingWork() { ensureOpen(); return pending; }
        @Override public void markPending() { ensureOpen(); pending = true; }
        @Override public void markCompleted() { ensureOpen(); pending = false; }
        @Override public void reset() {
            ensureOpen(); logits.clear(); gpuLogitsHandle = null;
            gpuGreedyToken = KAILlama.TOKEN_NULL; pending = false; clearMrope();
        }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() {
            if (!closed) {
                logits.clear();
                gpuLogitsHandle = null;
                gpuGreedyToken = KAILlama.TOKEN_NULL;
                pending = false;
                clearMrope();
                prefillWorkspace.close();
                decodeWorkspace.close();
                closed = true;
            }
        }

        private void ensureOpen() {
            if (closed) throw new IllegalStateException("Context state is closed");
        }
    }
}
