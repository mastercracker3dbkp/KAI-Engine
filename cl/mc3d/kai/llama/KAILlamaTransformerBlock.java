package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Primer bloque Transformer decoder Llama ejecutable de KAI.
 *
 * V6.32.0 ejecuta un token por llamada y preserva la semántica base de Llama:
 *
 * input -> RMSNorm*weight -> Q/K/V -> RoPE -> causal attention/GQA
 *       -> O projection -> residual
 *       -> RMSNorm*weight -> gate/up -> SiLU(gate)*up -> down -> residual.
 *
 * Las operaciones tensoriales certificadas se delegan a
 * KAITensorExecutionRouter. La composición de atención permanece Java/CPU
 * mientras Phoenix general compute esté gated; no existe binding OpenGL
 * alternativo.
 */
public final class KAILlamaTransformerBlock {

    // v6.54.35: per-weight first-use A/B gate. Weak keys do not retain unloaded models.
    private static final java.util.Map<KAILlamaTransformerBlockWeights, Boolean> WIDE_CUDA_CERTIFIED =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    // v6.54.58: a numerical rejection is scoped to its weight/layer instead of
    // globally disabling unrelated certified Wide CUDA attention layers.
    private static final java.util.Map<KAILlamaTransformerBlockWeights, Boolean> WIDE_CUDA_REJECTED =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    private final KAITensorExecutionRouter router;
    private final KAIPrefillWorkspace prefillWorkspace;

    public KAILlamaTransformerBlock(KAITensorExecutionRouter router) {
        this(router, new KAIPrefillWorkspace());
    }

    KAILlamaTransformerBlock(
            KAITensorExecutionRouter router,
            KAIPrefillWorkspace prefillWorkspace) {
        this.router = Objects.requireNonNull(router, "router");
        this.prefillWorkspace = Objects.requireNonNull(prefillWorkspace, "prefillWorkspace");
    }

    public Result forward(
            float[] input,
            int position,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache) {

        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(w, "weights");
        Objects.requireNonNull(cache, "cache");
        if (position < 0) {
            throw new IllegalArgumentException("position < 0");
        }
        if (input.length != w.embeddingSize()) {
            throw new IllegalArgumentException("input embedding size mismatch");
        }
        if (cache.kvHeadCount() != w.kvHeadCount()
                || cache.headDim() != w.headDim()) {
            throw new IllegalArgumentException("KV cache/head configuration mismatch");
        }
        if (cache.usedPositions() != position) {
            throw new IllegalArgumentException(
                    "KV cache position mismatch: used=" + cache.usedPositions()
                    + " position=" + position);
        }

        long start = System.nanoTime();

        // Attention pre-norm: rms_norm(x) * attn_norm.weight
        float[] attnNorm = router.executeF32RmsNorm(
                input, w.rmsEpsilon()).output();
        multiplyInPlace(attnNorm, w.attentionNorm());

        float[] q = w.query().matVec(router, attnNorm);
        float[] k = w.key().matVec(router, attnNorm);
        float[] v = w.value().matVec(router, attnNorm);

        addBiasInPlace(q, w.queryBias());
        addBiasInPlace(k, w.keyBias());
        addBiasInPlace(v, w.valueBias());
        applyPerHeadRmsNormWeightedInPlace(
                q, w.headCount(), w.headDim(), w.queryNormInternal(), w.rmsEpsilon());
        applyPerHeadRmsNormWeightedInPlace(
                k, w.kvHeadCount(), w.headDim(), w.keyNormInternal(), w.rmsEpsilon());

        applyRopeByHead(q, w.headCount(), w.headDim(), w.ropeDims(),
                position, w.ropeFreqBase(), w.ropeNeox());
        applyRopeByHead(k, w.kvHeadCount(), w.headDim(), w.ropeDims(),
                position, w.ropeFreqBase(), w.ropeNeox());

        cache.append(position, k, v);

        int headDim = w.headDim();
        int qHeads = w.headCount();
        int kvHeads = w.kvHeadCount();
        int queriesPerKvHead = qHeads / kvHeads;
        int attentionPositions = position + 1;
        float invSqrtHeadDim = (float) (1.0 / Math.sqrt(headDim));
        float[] attention = new float[Math.multiplyExact(qHeads, headDim)];
        double maxProbabilitySumError = 0.0;

        for (int qHead = 0; qHead < qHeads; qHead++) {
            int kvHead = qHead / queriesPerKvHead;
            int qBase = qHead * headDim;
            float[] scores = new float[attentionPositions];

            // Causalidad V6.32.0: sólo existen/consumen posiciones <= current.
            for (int t = 0; t < attentionPositions; t++) {
                double dot = 0.0;
                for (int d = 0; d < headDim; d++) {
                    dot += (double) q[qBase + d] * cache.key(t, kvHead, d);
                }
                scores[t] = (float) (dot * invSqrtHeadDim);
            }

            float[] probabilities = router.executeF32Softmax(scores).output();
            double probabilitySum = 0.0;
            for (float probability : probabilities) {
                probabilitySum += probability;
            }
            maxProbabilitySumError = Math.max(
                    maxProbabilitySumError,
                    Math.abs(probabilitySum - 1.0));

            for (int d = 0; d < headDim; d++) {
                double sum = 0.0;
                for (int t = 0; t < attentionPositions; t++) {
                    sum += (double) probabilities[t] * cache.value(t, kvHead, d);
                }
                attention[qBase + d] = (float) sum;
            }
        }

        float[] attentionProjection = w.attentionOutput().matVec(router, attention);
        float[] residualAfterAttention = router.executeF32VectorAdd(
                input, attentionProjection).output();

        // FFN pre-norm + SwiGLU.
        float[] ffnNorm = router.executeF32RmsNorm(
                residualAfterAttention, w.rmsEpsilon()).output();
        multiplyInPlace(ffnNorm, w.ffnNorm());

        float[] down;
        if (w.isMoE()) {
            down = KAIMoEExecutor.execute(router, w.moeWeights(), ffnNorm);
        } else {
            float[] gate = w.ffnGate().matVec(router, ffnNorm);
            float[] up = w.ffnUp().matVec(router, ffnNorm);
            float[] swiglu = router.executeF32SiluMul(gate, up).output();
            down = w.ffnDown().matVec(router, swiglu);
        }
        float[] output = router.executeF32VectorAdd(
                residualAfterAttention, down).output();

        long elapsed = System.nanoTime() - start;
        KAITensorExecutionMode mode = router.decideF32MatVec(
                w.embeddingSize(), w.embeddingSize()).mode();

        return new Result(
                output,
                position,
                attentionPositions,
                qHeads,
                kvHeads,
                w.ffnSize(),
                mode,
                maxProbabilitySumError,
                elapsed);
    }


    /**
     * V6.32.0 allocation-free CPU decode path. The caller owns input/output
     * hidden buffers and alternates them between layers. All temporary
     * activations are overwritten in the context-level KAIDecodeWorkspace.
     *
     * This path is intentionally CPU-only; KAILlamaForwardEngine falls back to
     * the legacy routed path if Phoenix general compute ever becomes active.
     */
    DecodeStats forwardReusable(
            float[] input,
            float[] output,
            int position,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache,
            KAIDecodeWorkspace workspace) {
        return forwardReusableResident(
                input, output, position, position, w, cache, workspace, null, true, false, false).stats();
    }

    /** V6.32.0 decode block with token-end exact KV checkpoint staging. */
    ResidentDecodeResult forwardReusableResident(
            float[] input,
            float[] output,
            int position,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache,
            KAIDecodeWorkspace workspace,
            KAICudaQ4KRuntime.ResidentBlockActivation residentInput,
            boolean materializeOutput,
            boolean fenceAfterBlock) {
        return forwardReusableResident(input, output, position, position, w, cache, workspace,
                residentInput, materializeOutput, fenceAfterBlock, false);
    }

    /**
     * V6.32.0 physical KV slot + logical RoPE position. forceCpuAttention
     * marks Qwen3-VL continuation semantics; its CPU path is tensorized and the
     * CUDA path may be promoted only after a fresh CPU numerical gate.
     */
    ResidentDecodeResult forwardReusableResident(
            float[] input,
            float[] output,
            int position,
            int ropePosition,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache,
            KAIDecodeWorkspace workspace,
            KAICudaQ4KRuntime.ResidentBlockActivation residentInput,
            boolean materializeOutput,
            boolean fenceAfterBlock,
            boolean forceCpuAttention) {

        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(w, "weights");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(workspace, "workspace");
        if (position < 0 || ropePosition < 0 || input.length != w.embeddingSize()
                || output.length != w.embeddingSize() || input == output) {
            throw new IllegalArgumentException("invalid reusable Transformer decode buffers");
        }
        if (cache.kvHeadCount() != w.kvHeadCount()
                || cache.headDim() != w.headDim()
                || cache.usedPositions() != position) {
            throw new IllegalArgumentException("reusable Transformer KV mismatch");
        }

        long start = System.nanoTime();
        long cpuOtherStarted = 0L;
        float[] attnNorm = workspace.attnNorm();
        boolean hostInputValid = residentInput == null;
        boolean hostAttnNormValid = false;
        if (residentInput == null) {
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            KAIDecodeWorkspace.rmsNormWeightedInto(
                    input, w.attentionNormInternal(), w.rmsEpsilon(), attnNorm);
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RMSNORM, cpuOtherStarted);
            hostAttnNormValid = true;
        }

        float[] q = workspace.query();
        float[] k = workspace.key();
        float[] v = workspace.value();

        int headDim = w.headDim();
        int qHeads = w.headCount();
        int kvHeads = w.kvHeadCount();
        int queriesPerKvHead = qHeads / kvHeads;
        int attentionPositions = position + 1;
        float invSqrtHeadDim = (float) (1.0 / Math.sqrt(headDim));
        float[] attention = workspace.attention();
        double maxProbabilitySumError = 0.0d;

        // V6.32.0: when the shared-context resident bridge is available, Q/K/V
        // never return to the host between grouped projection and attention.
        // GPU bias + per-head Q/K RMSNorm execute in the same CUDA context and
        // the first use of each layer is numerically checked against the exact
        // CPU formulation. Any resident-path rejection falls through to the
        // established host-QKV path; a CUDA context fault disables production
        // CUDA and that same fallback then runs on CPU.
        boolean gpuAttention = false;
        boolean residentGpuAttention = false;
        final boolean tokenCheckpointActive = KAICudaAttentionGqaRuntime.tokenCheckpointActive(cache, position);
        boolean residentAttempted = false;
        KAICudaQ4KRuntime.ResidentQkv residentQkv = null;
        final boolean mropeDeviceContinuation = forceCpuAttention
                && KAICudaAttentionGqaRuntime.mropeDeviceContinuationReady(cache, position);
        final boolean mropeResidentChain = forceCpuAttention
                && ((tokenCheckpointActive && KAICudaAttentionGqaRuntime.mropeLogicalResidentReady())
                    || mropeDeviceContinuation);
        // v6.54.35: the resident CUDA chain remains disabled for wide-head
        // geometry until it has independent end-to-end/rollback certification.
        // The host-QKV CUDA GQA path below can be A/B certified independently.
        boolean moeWideQ = w.headCount() * w.headDim() != w.embeddingSize();
        if (!moeWideQ && (!forceCpuAttention || mropeResidentChain)
                && KAICudaAttentionGqaRuntime.residentReady(position)) {
            residentAttempted = true;
            long boundaryStarted = KAIDecodeBoundaryMetrics.start();
            if (residentInput != null && KAICudaQ4KRuntime.layerHandoffReady()) {
                residentQkv = KAICudaQ4KRuntime.executeQkvGroup3ResidentFromActivation(
                        w.query(), w.key(), w.value(), residentInput,
                        w.attentionNormInternal(), w.rmsEpsilon(), input);
            } else {
                residentQkv = KAICudaQ4KRuntime.executeQkvGroup3Resident(
                        w.query(), w.key(), w.value(), attnNorm);
            }
            KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.QKV, boundaryStarted);
            if (residentQkv != null) {
                boundaryStarted = KAIDecodeBoundaryMetrics.start();
                gpuAttention = forceCpuAttention
                        ? KAICudaAttentionGqaRuntime.executeResidentLogicalRope(
                                residentQkv, q, k, v, attention, position, ropePosition, w, cache)
                        : KAICudaAttentionGqaRuntime.executeResident(
                                residentQkv, q, k, v, attention, position, w, cache);
                residentGpuAttention = gpuAttention;
                KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.ATTENTION, boundaryStarted);
            }
        }

        boolean cpuKvCommitted = false;
        boolean cpuTensorAttentionReady = false;
        float[] wideTraceRawK = null;
        if (!gpuAttention) {
            if (mropeDeviceContinuation && cache.hostValidPositions() < position) {
                throw new KAIKVHostMirrorUnavailableException(
                        "GPU-primary M-RoPE continuation lost the resident decode path at position " + position
                        + "; host mirror is valid only through " + cache.hostValidPositions()
                        + ". Restore/replay the host mirror before CPU fallback.");
            }
            if (tokenCheckpointActive && residentAttempted) {
                KAICudaAttentionGqaRuntime.abortTokenCheckpoint(
                        "resident path unavailable layer=" + w.layer());
                throw new KAICudaTokenCheckpointAbortException(
                        "resident token checkpoint aborted at layer " + w.layer());
            }
            if (residentInput != null && !hostInputValid) {
                hostInputValid = KAICudaQ4KRuntime.consumeLayerHandoffFallbackHostValid();
                if (!hostInputValid) {
                    hostInputValid = KAICudaQ4KRuntime.materializeResidentBlockActivation(residentInput, input);
                }
                if (!hostInputValid) {
                    throw new IllegalStateException("resident layer activation unavailable for CPU/GPU fallback");
                }
                residentInput = null;
            }
            if (!hostAttnNormValid) {
                cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
                KAIDecodeWorkspace.rmsNormWeightedInto(
                        input, w.attentionNormInternal(), w.rmsEpsilon(), attnNorm);
                KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RMSNORM, cpuOtherStarted);
                hostAttnNormValid = true;
            }

            long boundaryStarted = KAIDecodeBoundaryMetrics.start();
            KAILlamaWeightMatrix.matVecIntoGroup3(
                    router, attnNorm,
                    w.query(), q,
                    w.key(), k,
                    w.value(), v,
                    workspace.kernelProfile());
            KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.QKV, boundaryStarted);

            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            addBiasInPlace(q, w.queryBiasInternal());
            addBiasInPlace(k, w.keyBiasInternal());
            addBiasInPlace(v, w.valueBiasInternal());
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.BIAS, cpuOtherStarted);

            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            applyPerHeadRmsNormWeightedInPlace(
                    q, w.headCount(), w.headDim(), w.queryNormInternal(), w.rmsEpsilon());
            applyPerHeadRmsNormWeightedInPlace(
                    k, w.kvHeadCount(), w.headDim(), w.keyNormInternal(), w.rmsEpsilon());
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RMSNORM, cpuOtherStarted);

            boundaryStarted = KAIDecodeBoundaryMetrics.start();
            // v6.54.56 diagnostic only: retain the unrotated K for comparing
            // GPU RoPE and the host mirror at the first wide CUDA gate.
            wideTraceRawK = (!forceCpuAttention && moeWideQ && !w.isMoE()
                    && KAIQwen3WideCudaTrace.enabledFor(w.layer())
                    && !WIDE_CUDA_CERTIFIED.containsKey(w)) ? k.clone() : null;
            if (!forceCpuAttention) {
                // Stable TTT path unchanged.
                // Wide Qwen3: only permit host-QKV GPU attention with a complete
                // host KV mirror and first-use CPU numerical certification.
                boolean wideGpuAllowed = !moeWideQ || (!w.isMoE()
                        && !WIDE_CUDA_REJECTED.containsKey(w)
                        && !Boolean.getBoolean("kai.qwen3.wide.cudaAttention.disabled")
                        && Boolean.parseBoolean(System.getProperty(
                                "kai.qwen3.wide.cudaAttention.enabled", "true")));
                gpuAttention = wideGpuAllowed && KAICudaAttentionGqaRuntime.execute(
                        q, k, v, attention, position, w, cache);
            } else {
                // V6.32.0 Qwen3-VL text continuation. After a visual span,
                // physical KV and logical RoPE positions diverge. Generated text
                // has IM-RoPE tuple [p,p,p,p], which is exactly standard NeoX
                // RoPE at logical p. First use is A/B certified against the CPU
                // tensor authority before promotion.
                boolean certified = Boolean.getBoolean("kai.cuda.mrope.decode.certified");
                boolean selected = Boolean.getBoolean("kai.cuda.mrope.decode.selected");
                boolean probe = !certified && w.layer() == 0;
                if ((selected || probe) && Boolean.parseBoolean(System.getProperty(
                        "kai.cuda.mrope.decode.enabled", "true"))) {
                    float[] cpuKey = workspace.keyReference();
                    System.arraycopy(k, 0, cpuKey, 0, k.length);
                    long gpuStarted = System.nanoTime();
                    boolean logicalGpu = KAICudaAttentionGqaRuntime.executeLogicalRope(
                            q, k, v, attention, position, ropePosition, w, cache);
                    double gpuMs = (System.nanoTime() - gpuStarted) / 1_000_000.0;
                    if (logicalGpu) {
                        // Permanent failover authority keeps a CPU-computed K.
                        cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
                        KAIDecodeWorkspace.ropeByHeadInPlace(
                                cpuKey, w.kvHeadCount(), w.headDim(), w.ropeDims(), ropePosition,
                                w.ropeFreqBase(), w.ropeNeox());
                        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.ROPE, cpuOtherStarted);
                        cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
                        cache.append(position, cpuKey, v);
                        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.KV_WRITE, cpuOtherStarted);
                        cpuKvCommitted = true;

                        if (probe) {
                            KAIDecodeWorkspace.ropeByHeadInPlace(
                                    q, w.headCount(), w.headDim(), w.ropeDims(), ropePosition,
                                    w.ropeFreqBase(), w.ropeNeox());
                            float[] reference = workspace.attentionProjection();
                            KAILlamaCausalGqaCpuTensorEngine.SingleResult ref =
                                    KAILlamaCausalGqaCpuTensorEngine.executeSingleInto(
                                            q, position, cache, qHeads, kvHeads, headDim, reference);
                            double maxAbs = Math.max(maxAbsDiff(attention, reference), maxAbsDiff(k, cpuKey));
                            double maxRel = Math.max(maxRelDiff(attention, reference), maxRelDiff(k, cpuKey));
                            boolean pass = Double.isFinite(maxAbs) && Double.isFinite(maxRel)
                                    && (maxAbs <= 5.0e-4 || maxRel <= 5.0e-3);
                            KAICudaAttentionGqaRuntime.noteMropeLogicalCertification(
                                    pass, maxAbs, maxRel, gpuMs, ref.elapsedNanos() / 1_000_000.0);
                            maxProbabilitySumError = Math.max(maxProbabilitySumError,
                                    ref.maxProbabilitySumError());
                            KAIDecodeCpuOtherMetrics.recordNanos(
                                    KAIDecodeCpuOtherMetrics.Op.ATTN_QK, ref.qkNanos());
                            KAIDecodeCpuOtherMetrics.recordNanos(
                                    KAIDecodeCpuOtherMetrics.Op.SOFTMAX, ref.softmaxNanos());
                            KAIDecodeCpuOtherMetrics.recordNanos(
                                    KAIDecodeCpuOtherMetrics.Op.ATTN_V, ref.valueNanos());
                            if (!pass) {
                                System.arraycopy(reference, 0, attention, 0, attention.length);
                                logicalGpu = false;
                                cpuTensorAttentionReady = true;
                            }
                        }
                        System.arraycopy(cpuKey, 0, k, 0, k.length);
                        gpuAttention = logicalGpu;
                    }
                }
            }
            KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.ATTENTION, boundaryStarted);
        }

        // v6.54.35: prove the first wide-head CUDA attention result for each
        // layer/weight set against the established CPU tensor implementation.
        // Commit the exact GPU-rotated K to the host mirror for every wide token
        // so a later CUDA failure can fall back without replaying the prompt.
        if (gpuAttention && moeWideQ && !forceCpuAttention && !w.isMoE()) {
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            cache.append(position, k, v);
            cpuKvCommitted = true;
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.KV_WRITE, cpuOtherStarted);
            if (!WIDE_CUDA_CERTIFIED.containsKey(w)) {
                float[] qReference = q.clone();
                KAIDecodeWorkspace.ropeByHeadInPlace(
                        qReference, w.headCount(), w.headDim(), w.ropeDims(), ropePosition,
                        w.ropeFreqBase(), w.ropeNeox());
                float[] cpuReference = new float[attention.length];
                KAILlamaCausalGqaCpuTensorEngine.SingleResult reference =
                        KAILlamaCausalGqaCpuTensorEngine.executeSingleInto(
                                qReference, position, cache, qHeads, kvHeads, headDim, cpuReference);
                double maxAbs = maxAbsDiff(attention, cpuReference);
                double maxRel = maxRelDiff(attention, cpuReference);
                boolean pass = KAIWideAttentionPrecisionGate.withinAttentionTolerance(maxAbs, maxRel);
                // v6.54.58: FP32 and GPU FP16 are different numerical references.
                // Keep the FP32 result visible, but when it rejects, certify the
                // already-committed *actual* GPU FP16 KV against CUDA Matrix and
                // a CPU FP16 oracle before permitting the Flash result.
                KAICudaAttentionGqaRuntime.WideFp16Gate fp16Gate = null;
                if (!pass) {
                    fp16Gate = KAICudaAttentionGqaRuntime.validateWideFp16FirstUse(
                            attention, position, w, cache);
                    pass = fp16Gate.passed();
                }
                // The trace is independent of the pre-existing gate decision.
                // Keep full values off the console: report only error location,
                // distribution, KV authority and RoPE geometry.
                if (KAIQwen3WideCudaTrace.enabledFor(w.layer())) {
                    KAIQwen3WideCudaTrace.log("FIRST_USE_GATE", w.layer(), position,
                            "GPU_ATTENTION_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                    attention, cpuReference, headDim),
                            "qHeads=" + qHeads + " kvHeads=" + kvHeads
                            + " ropePosition=" + ropePosition + " ropeNeox=" + w.ropeNeox()
                            + " hostValid=" + cache.hostValidPositions()
                            + " kvUsed=" + cache.usedPositions()
                            + " gate=" + (pass ? "PASS" : "FAIL"));
                    if (wideTraceRawK != null) {
                        float[] kCpuRope = wideTraceRawK.clone();
                        KAIDecodeWorkspace.ropeByHeadInPlace(kCpuRope, kvHeads,
                                headDim, w.ropeDims(), ropePosition,
                                w.ropeFreqBase(), w.ropeNeox());
                        KAIQwen3WideCudaTrace.log("DECODE_ROPE", w.layer(), position,
                                "ROTATED_K_GPU_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                        k, kCpuRope, headDim), "ropeDims=" + w.ropeDims());
                        if (cache.hostValidPositions() > position) {
                            float[] hostK = new float[k.length];
                            for (int h = 0; h < kvHeads; h++)
                                for (int d = 0; d < headDim; d++)
                                    hostK[h * headDim + d] = cache.key(position, h, d);
                            KAIQwen3WideCudaTrace.log("DECODE_HOST_KV", w.layer(), position,
                                    "CURRENT_K_HOST_VS_GPU", KAIQwen3WideCudaTrace.compare(
                                            hostK, k, headDim), "hostMirror=true");
                        }
                    }
                }
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-QWEN3-WIDE-CUDA] stage=FIRST_USE_GATE layer=%d headDim=%d "
                        + "maxAbs=%.9g maxRel=%.9g result=%s%n",
                        w.layer(), headDim, maxAbs, maxRel,
                        pass ? (fp16Gate == null ? "PASS" : "PASS_FP16_DEVICE_CERTIFIED")
                                : "FAIL_CPU_FALLBACK_LAYER");
                if (fp16Gate != null) System.out.printf(java.util.Locale.ROOT,
                        "[KAI-QWEN3-WIDE-FP16-GATE] layer=%d position=%d "
                        + "matrixMaxAbs=%.9g matrixMaxRel=%.9g "
                        + "oracleMaxAbs=%.9g oracleMaxRel=%.9g "
                        + "kvMaxAbs=%.9g result=%s reason=%s%n",
                        w.layer(), position, fp16Gate.matrixMaxAbs(), fp16Gate.matrixMaxRel(),
                        fp16Gate.oracleMaxAbs(), fp16Gate.oracleMaxRel(), fp16Gate.kvMaxAbs(),
                        fp16Gate.passed() ? "PASS" : "REJECT", fp16Gate.reason());
                if (pass) {
                    WIDE_CUDA_CERTIFIED.put(w, Boolean.TRUE);
                } else {
                    System.arraycopy(cpuReference, 0, attention, 0, attention.length);
                    gpuAttention = false;
                    cpuTensorAttentionReady = true;
                    WIDE_CUDA_REJECTED.put(w, Boolean.TRUE);
                }
                maxProbabilitySumError = Math.max(maxProbabilitySumError,
                        reference.maxProbabilitySumError());
            }
        }

        if (gpuAttention) {
            if (!cpuKvCommitted
                    && !(residentGpuAttention && KAICudaAttentionGqaRuntime.tokenCheckpointActive(cache, position))) {
                cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
                if (cache.gpuPrimary() && !KAICudaAttentionGqaRuntime.hostMirrorRequested()) {
                    cache.appendDeviceResident(position);
                    KAICudaAttentionGqaRuntime.noteDeviceKvCommit();
                } else {
                    cache.append(position, k, v);
                    if (residentGpuAttention) KAICudaAttentionGqaRuntime.commitCpuKvMirror(cache, position);
                }
                KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.KV_WRITE, cpuOtherStarted);
            }
        } else if (!cpuTensorAttentionReady) {
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            KAIDecodeWorkspace.ropeByHeadInPlace(
                    q, w.headCount(), w.headDim(), w.ropeDims(), ropePosition,
                    w.ropeFreqBase(), w.ropeNeox());
            KAIDecodeWorkspace.ropeByHeadInPlace(
                    k, w.kvHeadCount(), w.headDim(), w.ropeDims(), ropePosition,
                    w.ropeFreqBase(), w.ropeNeox());
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.ROPE, cpuOtherStarted);

            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            cache.append(position, k, v);
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.KV_WRITE, cpuOtherStarted);

            if (forceCpuAttention) {
                KAILlamaCausalGqaCpuTensorEngine.SingleResult tensor =
                        KAILlamaCausalGqaCpuTensorEngine.executeSingleInto(
                                q, position, cache, qHeads, kvHeads, headDim, attention);
                maxProbabilitySumError = Math.max(maxProbabilitySumError,
                        tensor.maxProbabilitySumError());
                KAIDecodeCpuOtherMetrics.recordNanos(
                        KAIDecodeCpuOtherMetrics.Op.ATTN_QK, tensor.qkNanos());
                KAIDecodeCpuOtherMetrics.recordNanos(
                        KAIDecodeCpuOtherMetrics.Op.SOFTMAX, tensor.softmaxNanos());
                KAIDecodeCpuOtherMetrics.recordNanos(
                        KAIDecodeCpuOtherMetrics.Op.ATTN_V, tensor.valueNanos());
                System.setProperty("kai.llm.mrope.decode.cpuTensor", "true");
            } else {
                // Stable TTT CPU fallback remains unchanged.
                cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
                java.util.Arrays.fill(attention, 0.0f);
                KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.OTHER, cpuOtherStarted);
                float[] scores = workspace.scores();
                float[] probabilities = workspace.probabilities();
                double[] expValues = workspace.expValues();
                long attentionQkNanos = 0L;
                long softmaxNanos = 0L;
                long attentionVNanos = 0L;

                for (int qHead = 0; qHead < qHeads; qHead++) {
                    int kvHead = qHead / queriesPerKvHead;
                    int qBase = qHead * headDim;
                    long phaseStarted = System.nanoTime();
                    for (int t = 0; t < attentionPositions; t++) {
                        double dot = 0.0d;
                        for (int d = 0; d < headDim; d++) {
                            dot += (double) q[qBase + d] * cache.key(t, kvHead, d);
                        }
                        scores[t] = (float) (dot * invSqrtHeadDim);
                    }
                    attentionQkNanos += System.nanoTime() - phaseStarted;

                    phaseStarted = System.nanoTime();
                    double probabilitySum = KAIDecodeWorkspace.softmaxInto(
                            scores, attentionPositions, probabilities, expValues);
                    softmaxNanos += System.nanoTime() - phaseStarted;
                    maxProbabilitySumError = Math.max(
                            maxProbabilitySumError, Math.abs(probabilitySum - 1.0d));

                    phaseStarted = System.nanoTime();
                    for (int d = 0; d < headDim; d++) {
                        double sum = 0.0d;
                        for (int t = 0; t < attentionPositions; t++) {
                            sum += (double) probabilities[t] * cache.value(t, kvHead, d);
                        }
                        attention[qBase + d] = (float) sum;
                    }
                    attentionVNanos += System.nanoTime() - phaseStarted;
                }
                KAIDecodeCpuOtherMetrics.recordNanos(KAIDecodeCpuOtherMetrics.Op.ATTN_QK, attentionQkNanos);
                KAIDecodeCpuOtherMetrics.recordNanos(KAIDecodeCpuOtherMetrics.Op.SOFTMAX, softmaxNanos);
                KAIDecodeCpuOtherMetrics.recordNanos(KAIDecodeCpuOtherMetrics.Op.ATTN_V, attentionVNanos);
            }
        }

        // V6.32.0/76: keep O -> residual -> FFN RMSNorm -> resident FFN -> final
        // residual on the same CUDA context. The host sees only the final block
        // output. If any gate/reliability check rejects this path, fall through
        // to the exact V6.32.0 host-boundary implementation below.
        KAICudaQ4KRuntime.ResidentAttentionOutput residentO = null;
        long boundaryStarted = KAIDecodeBoundaryMetrics.start();
        if (!w.isMoE() && gpuAttention && KAICudaQ4KRuntime.postAttentionFfnReady(
                w.ffnGate(), w.ffnUp(), w.ffnDown())) {
            residentO = KAICudaQ4KRuntime.executeAttentionOutputResidentDevice(
                    w.attentionOutput(), cache, attention);
        }
        KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.ATTN_OUTPUT, boundaryStarted);

        // V6.32.0 test-only recovery harness. Disabled by default and only
        // eligible while an exact token checkpoint transaction is active, so
        // the recovery re-run cannot recursively inject the same failure.
        if (residentO != null
                && KAICudaAttentionGqaRuntime.tokenCheckpointActive(cache, position)
                && KAICudaReplayFaultInjection.shouldFail(w.layer(), "POST_ATTN_O")) {
            KAICudaAttentionGqaRuntime.abortTokenCheckpoint(
                    "fault-injection layer=" + w.layer() + " phase=POST_ATTN_O");
            throw new KAICudaTokenCheckpointAbortException(
                    "V6.32.0 test-only injected CUDA-chain abort");
        }

        if (residentO != null) {
            boundaryStarted = KAIDecodeBoundaryMetrics.start();
            KAICudaQ4KRuntime.ResidentBlockActivation residentOutput =
                    KAICudaQ4KRuntime.executePostAttentionFfnResidentDevice(
                            residentO, residentInput, input, w.ffnNormInternal(), w.rmsEpsilon(),
                            w.ffnGate(), w.ffnUp(), w.ffnDown(), output, materializeOutput, fenceAfterBlock);
            KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.FFN, boundaryStarted);
            if (residentOutput != null) {
                return new ResidentDecodeResult(
                        new DecodeStats(position, attentionPositions, maxProbabilitySumError,
                                System.nanoTime() - start),
                        residentOutput);
            }
        }

        // Any host-boundary fallback needs the exact current layer input.
        if (residentInput != null && !hostInputValid) {
            hostInputValid = KAICudaQ4KRuntime.consumeLayerHandoffFallbackHostValid();
            if (!hostInputValid) {
                hostInputValid = KAICudaQ4KRuntime.materializeResidentBlockActivation(residentInput, input);
            }
            if (!hostInputValid) {
                throw new IllegalStateException("resident layer activation unavailable for host-boundary fallback");
            }
            residentInput = null;
        }
        if (!hostAttnNormValid) {
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            KAIDecodeWorkspace.rmsNormWeightedInto(
                    input, w.attentionNormInternal(), w.rmsEpsilon(), attnNorm);
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RMSNORM, cpuOtherStarted);
            hostAttnNormValid = true;
        }

        // Safety path retained byte-for-byte in behavior from V6.32.0.
        float[] attentionProjection = workspace.attentionProjection();
        boundaryStarted = KAIDecodeBoundaryMetrics.start();
        boolean residentAttentionOutput = gpuAttention && KAICudaQ4KRuntime.executeAttentionOutputResident(
                w.attentionOutput(), cache, attention, attentionProjection);
        if (!residentAttentionOutput) {
            if (residentGpuAttention && !KAICudaAttentionGqaRuntime.materializeResidentAttention(cache, attention)) {
                KAICudaQ4KRuntime.disableSharedProductionAfterFailure(
                        new IllegalStateException("resident Attention lazy D2H unavailable"));
                recomputeAttentionHostForFailover(
                        attnNorm, q, attention, position, w, cache, workspace);
            }
            w.attentionOutput().matVecInto(
                    router, attention, attentionProjection, workspace.kernelProfile());
        }
        KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.ATTN_OUTPUT, boundaryStarted);

        float[] residual = workspace.residual();
        cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
        KAIDecodeWorkspace.addInto(input, attentionProjection, residual);
        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RESIDUAL, cpuOtherStarted);

        float[] ffnNorm = workspace.ffnNorm();
        cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
        KAIDecodeWorkspace.rmsNormWeightedInto(
                residual, w.ffnNormInternal(), w.rmsEpsilon(), ffnNorm);
        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RMSNORM, cpuOtherStarted);

        float[] down = workspace.down();
        boundaryStarted = KAIDecodeBoundaryMetrics.start();
        boolean ffnResident = !w.isMoE() && KAICudaQ4KRuntime.executeFfnResident(
                w.ffnGate(), w.ffnUp(), w.ffnDown(), ffnNorm, down);
        KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.FFN, boundaryStarted);
        if (w.isMoE()) {
            KAIMoEExecutor.executeInto(router, w.moeWeights(), ffnNorm, down, workspace.moeScratch());
        } else if (!ffnResident) {
            float[] gate = workspace.gate();
            float[] up = workspace.up();
            KAILlamaWeightMatrix.matVecIntoGroup2(
                    router, ffnNorm,
                    w.ffnGate(), gate,
                    w.ffnUp(), up,
                    workspace.kernelProfile());
            float[] swiglu = workspace.swiglu();
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            KAIDecodeWorkspace.siluMulInto(gate, up, swiglu);
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.SILU_MUL, cpuOtherStarted);
            w.ffnDown().matVecInto(router, swiglu, down, workspace.kernelProfile());
        }
        cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
        KAIDecodeWorkspace.addInto(residual, down, output);
        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.RESIDUAL, cpuOtherStarted);

        return new ResidentDecodeResult(
                new DecodeStats(position, attentionPositions, maxProbabilitySumError,
                        System.nanoTime() - start),
                null);
    }

    record ResidentDecodeResult(
            DecodeStats stats,
            KAICudaQ4KRuntime.ResidentBlockActivation residentOutput) { }

    record DecodeStats(
            int position,
            int attentionPositions,
            double maxProbabilitySumError,
            long elapsedNanos) { }


    /**
     * V6.32.0 causal prompt-prefill for N contiguous positions. Projection
     * outputs and packed-dot scratch are leased from the context workspace and
     * released as soon as each Transformer stage has consumed them.
     */
    public BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache) {
        return forwardBatch(inputs, startPosition, w, cache, null, null, true);
    }

    /**
     * V6.32.0 decoder-prefill path with optional Qwen3-VL IM-RoPE positions.
     * mropePositions are [t,x,y,z] per physical KV entry; physical positions
     * stay contiguous and are still used for cache indexing/causal masking.
     */
    public BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache,
            int[][] mropePositions,
            int[] mropeSections) {
        return forwardBatch(inputs,startPosition,w,cache,mropePositions,mropeSections,true);
    }

    BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache,
            int[][] mropePositions,
            int[] mropeSections,
            boolean materializeOutput) {

        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(w, "weights");
        Objects.requireNonNull(cache, "cache");
        if (inputs.length == 0 || startPosition < 0) {
            throw new IllegalArgumentException("invalid prefill batch");
        }
        if (cache.usedPositions() != startPosition) {
            throw new IllegalArgumentException(
                    "KV cache prefill position mismatch: used="
                    + cache.usedPositions() + " start=" + startPosition);
        }
        for (int i = 0; i < inputs.length; i++) {
            if (inputs[i] == null || inputs[i].length != w.embeddingSize()) {
                throw new IllegalArgumentException("prefill input embedding mismatch at " + i);
            }
        }
        final boolean inputMrope = mropePositions != null;
        if (inputMrope) {
            if (mropePositions.length != inputs.length || mropeSections == null || mropeSections.length != 4) {
                throw new IllegalArgumentException("invalid Qwen3-VL M-RoPE prefill metadata");
            }
            int sectionSum = 0;
            for (int section : mropeSections) sectionSum = Math.addExact(sectionSum, section);
            if (sectionSum != w.ropeDims() / 2) {
                throw new IllegalArgumentException("M-RoPE section sum=" + sectionSum
                        + " expected=" + (w.ropeDims() / 2));
            }
            for (int t = 0; t < mropePositions.length; t++) {
                if (mropePositions[t] == null || mropePositions[t].length != 4) {
                    throw new IllegalArgumentException("invalid M-RoPE position at " + t);
                }
            }
        }

        long start = System.nanoTime();
        int batch = inputs.length;
        KAIPrefillMetrics prefillMetrics = KAIPrefillMetrics.zero();
        float[][] attnNorm = null;
        float[] attnNormWeight = w.attentionNorm();

        float[][] q = new float[batch][w.query().rows()];
        float[][] k = new float[batch][w.key().rows()];
        float[][] v = new float[batch][w.value().rows()];
        KAILlamaWeightMatrix.BatchProjectionResult qProjection = null;
        KAILlamaWeightMatrix.BatchProjectionResult kProjection = null;
        KAILlamaWeightMatrix.BatchProjectionResult vProjection = null;
        KAIPrefillMetrics groupedQkvMetrics = null;

        // V6.32.0: once the V6.23 Q4 grouped projection gate has passed, keep
        // BatchN Q/K/V resident and hand the exact device buffers directly to
        // IM-RoPE/GQA. The first uncertified geometry still uses the established
        // host-visible grouped path, which remains the numerical bootstrap.
        KAICudaQ4KRuntime.ResidentPrefillQkv residentPrefillQkv =
                inputMrope && KAICudaPrefillAttentionStage2.mropeBatchEnabled()
                ? KAICudaQ4KRuntime.executePrefillQkvBatchNResidentLayerInput(w, inputs)
                : null;
        if (residentPrefillQkv == null) {
            // If the previous layer was device-resident but this layer cannot
            // continue the chain, recover the exact host activation once.
            if (KAICudaQ4KRuntime.currentPrefillLayerActivation(batch,w.embeddingSize()) != null) {
                if (!KAICudaQ4KRuntime.materializeCurrentPrefillLayer(inputs))
                    throw new IllegalStateException("Unable to materialize resident prefill layer for fallback; recovery="
                            + System.getProperty("kai.cuda.prefill.layerResident.materialize.lastFailure", "UNKNOWN"));
                KAICudaQ4KRuntime.clearCurrentPrefillLayerActivation();
            }
            attnNorm = new float[batch][];
            for (int t = 0; t < batch; t++) {
                attnNorm[t] = router.executeF32RmsNorm(inputs[t], w.rmsEpsilon()).output();
                multiplyInPlace(attnNorm[t], attnNormWeight);
            }
            groupedQkvMetrics = KAICudaQ4KRuntime.executePrefillQ4QkvBatchN(
                    w.query(), w.key(), w.value(), attnNorm, q, k, v);
            if (groupedQkvMetrics != null) {
                prefillMetrics = prefillMetrics.plus(groupedQkvMetrics);
            } else {
                qProjection = w.query().matBatchMeasured(router, attnNorm, prefillWorkspace);
                kProjection = w.key().matBatchMeasured(router, attnNorm, prefillWorkspace);
                vProjection = w.value().matBatchMeasured(router, attnNorm, prefillWorkspace);
                q = qProjection.output();
                k = kProjection.output();
                v = vProjection.output();
                prefillMetrics = prefillMetrics.plus(qProjection.metrics())
                        .plus(kProjection.metrics()).plus(vProjection.metrics());
            }
        }

        float[] qBias = w.queryBias();
        float[] kBias = w.keyBias();
        float[] vBias = w.valueBias();

        int headDim = w.headDim();
        int qHeads = w.headCount();
        int kvHeads = w.kvHeadCount();
        int queriesPerKvHead = qHeads / kvHeads;
        float invSqrtHeadDim = (float) (1.0 / Math.sqrt(headDim));
        float[][] attention = new float[batch][Math.multiplyExact(qHeads, headDim)];
        double maxProbabilitySumError = 0.0;

        // V6.32.0 Stage-2 is deliberately isolated to mixed-Q plans.  Q4/Q6
        // pure models retain the exact V6.32.0 prefill ordering as a control.
        // V6.32.0: IM-RoPE prompt attention is now eligible for the same
        // decode-certified CUDA GQA runtime. CPU remains exact token fallback.
        // V6.32.0: IM-RoPE Q4/Q6 has its own production gate.  The legacy
        // text Stage-2 remains tied to KAICudaMixedPrefillPlan; Qwen3-VL must
        // not inherit that Q2/Q3-only condition.
        // v6.54.34: decode for non-conventional Qwen3 head widths deliberately
        // remains CPU-attention authoritative (see moeWideQ below). Keep the
        // prefill KV host-contiguous for precisely the same geometry: otherwise
        // Stage-2 may commit a GPU-only prefix, then CPU decode cannot append
        // the next token. CUDA Q/K/V/FFN projections and logits remain enabled.
        // Conventional-head models retain their previous prefill GPU routing.
        final boolean wideHeadCpuDecode = w.headCount() * w.headDim() != w.embeddingSize();
        // v6.54.57: standard-text Qwen3 Wide Stage-2 eligibility is based on
        // model geometry and the existing certified CUDA gates, not the caller.
        // The v6.54.36 planner-only check excluded direct LLM/Multimodal even
        // with the same weights and prompt. Keep dense/standard-RoPE guards,
        // the legacy opt-out property, fail-closed CUDA disable and exact host
        // KV mirror for wide-head CPU rollback. Planner cancellation is separate.
        final boolean wideTextCudaPrefill = wideHeadCpuDecode && !w.isMoE()
                && !inputMrope && KAIWideTextPrefillPolicy.enabled()
                && KAICudaPrefillAttentionStage2.textEnabled();
        boolean useGpuPrefillAttention = (wideTextCudaPrefill || !wideHeadCpuDecode)
                && (inputMrope ? KAICudaPrefillAttentionStage2.mropeEnabled()
                        : KAICudaPrefillAttentionStage2.textEnabled());
        boolean mropeBatchDone = false;
        if (inputMrope && useGpuPrefillAttention && residentPrefillQkv != null) {
            mropeBatchDone = KAICudaPrefillAttentionStage2.executeMropeBatchResident(
                    residentPrefillQkv, attention, startPosition, mropePositions, mropeSections, w, cache);
            if (mropeBatchDone) {
                prefillMetrics = prefillMetrics.plus(residentPrefillQkv.metrics);
            } else {
                // The resident batch route is independently fail-closed. Re-run
                // the proven host-visible projections before entering token GPU
                // or CPU fallback; never reuse Q/K/V already modified in-place.
                if (attnNorm == null) {
                    if (KAICudaQ4KRuntime.currentPrefillLayerActivation(batch,w.embeddingSize()) != null) {
                        if (!KAICudaQ4KRuntime.materializeCurrentPrefillLayer(inputs))
                            throw new IllegalStateException("Unable to materialize resident prefill input after Stage2 rejection; recovery="
                            + System.getProperty("kai.cuda.prefill.layerResident.materialize.lastFailure", "UNKNOWN"));
                        KAICudaQ4KRuntime.clearCurrentPrefillLayerActivation();
                    }
                    attnNorm = new float[batch][];
                    for (int tt=0;tt<batch;tt++) { attnNorm[tt]=router.executeF32RmsNorm(inputs[tt],w.rmsEpsilon()).output(); multiplyInPlace(attnNorm[tt],attnNormWeight); }
                }
                groupedQkvMetrics = KAICudaQ4KRuntime.executePrefillQ4QkvBatchN(
                        w.query(), w.key(), w.value(), attnNorm, q, k, v);
                if (groupedQkvMetrics != null) {
                    prefillMetrics = prefillMetrics.plus(groupedQkvMetrics);
                } else {
                    qProjection = w.query().matBatchMeasured(router, attnNorm, prefillWorkspace);
                    kProjection = w.key().matBatchMeasured(router, attnNorm, prefillWorkspace);
                    vProjection = w.value().matBatchMeasured(router, attnNorm, prefillWorkspace);
                    q = qProjection.output(); k = kProjection.output(); v = vProjection.output();
                    prefillMetrics = prefillMetrics.plus(qProjection.metrics()).plus(kProjection.metrics()).plus(vProjection.metrics());
                }
            }
        }
        if (inputMrope && useGpuPrefillAttention && !mropeBatchDone
                && KAICudaPrefillAttentionStage2.mropeBatchEnabled()) {
            mropeBatchDone = KAICudaPrefillAttentionStage2.executeMropeBatchHost(
                    q, k, v, attention, startPosition, mropePositions, mropeSections, w, cache);
        }
        // v6.54.55: standard-RoPE text has its own numerically gated BatchN
        // CUDA path. It reuses the resident attention handoff, but never
        // interprets text RoPE as Qwen3-VL IM-RoPE. On rejection Q/K/V host
        // arrays are unchanged and the certified token path continues below.
        if (!inputMrope && useGpuPrefillAttention && !mropeBatchDone
                && KAICudaPrefillAttentionStage2.textBatchEnabled()) {
            mropeBatchDone = KAICudaPrefillAttentionStage2.executeTextBatchHost(
                    q, k, v, attention, startPosition, w, cache);
            if (mropeBatchDone && KAIQwen3WideCudaTrace.enabledFor(w.layer())) {
                // Check representative first/middle/last KV rows against an
                // independent host bias + RMSNorm + standard-RoPE reference.
                // This is read-only and does not change the prefill's GPU data.
                for (int local : KAIQwen3WideCudaTrace.samplePositions(batch)) {
                    int p = startPosition + local;
                    if (cache.hostValidPositions() <= p) {
                        KAIQwen3WideCudaTrace.event("PREFILL_HOST_KV", w.layer(), p,
                                "result=NO_HOST_MIRROR hostValid=" + cache.hostValidPositions());
                        continue;
                    }
                    float[] cpuK = k[local].clone(), cpuV = v[local].clone();
                    addBiasInPlace(cpuK, kBias);
                    addBiasInPlace(cpuV, vBias);
                    applyPerHeadRmsNormWeightedInPlace(cpuK, w.kvHeadCount(), w.headDim(),
                            w.keyNormInternal(), w.rmsEpsilon());
                    applyRopeByHead(cpuK, w.kvHeadCount(), w.headDim(), w.ropeDims(),
                            p, w.ropeFreqBase(), w.ropeNeox());
                    float[] hostK = new float[cpuK.length], hostV = new float[cpuV.length];
                    for (int h = 0; h < w.kvHeadCount(); h++)
                        for (int d = 0; d < w.headDim(); d++) {
                            int i = h * w.headDim() + d;
                            hostK[i] = cache.key(p, h, d);
                            hostV[i] = cache.value(p, h, d);
                        }
                    KAIQwen3WideCudaTrace.log("PREFILL_HOST_KV", w.layer(), p,
                            "K_ROTATED_HOST_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                    hostK, cpuK, w.headDim()), "ropeNeox=" + w.ropeNeox());
                    KAIQwen3WideCudaTrace.log("PREFILL_HOST_KV", w.layer(), p,
                            "V_HOST_VS_CPU", KAIQwen3WideCudaTrace.compare(
                                    hostV, cpuV, w.headDim()), "kvFp16Possible=true");
                }
            }
            if (mropeBatchDone && Boolean.parseBoolean(
                    System.getProperty("kai.llama.prefill.progress.enabled", "true"))) {
                System.out.println("[KAI-PREFILL] ts=" + KAIEngineServiceTrace.timestamp()
                        + " stage=ATTENTION_PATH layer=" + w.layer()
                        + " mode=CUDA_TEXT_BATCHN batch=" + batch
                        + " start=" + startPosition + " ropeNeox=" + w.ropeNeox());
            }
        }
        if (!mropeBatchDone && useGpuPrefillAttention) {
            // V6.39.0: DeepSeek SPECIALIZED_Q4Q6_FAST_PATH is now eligible for
            // the already-certified standard-RoPE CUDA attention path.  This
            // avoids the O(n^2) scalar CPU attention loop that previously made
            // ~2K-token text prefill look hung after KV READY.
            final boolean tracePrefill = Boolean.parseBoolean(
                    System.getProperty("kai.llama.prefill.progress.enabled", "true"));
            final int progressInterval = Math.max(1,
                    Integer.getInteger("kai.llama.prefill.progress.tokenInterval", 512));
            final long attentionStarted = System.nanoTime();
            int gpuAttentionTokens = 0;
            int cpuFallbackTokens = 0;
            if (tracePrefill) {
                System.out.println("[KAI-PREFILL] ts=" + KAIEngineServiceTrace.timestamp()
                        + " stage=ATTENTION_PATH layer=" + w.layer()
                        + " mode=CUDA_TOKEN_STAGE2 batch=" + batch
                        + " start=" + startPosition
                        + " specializedQ4Q6=" + KAICudaPrefillAttentionStage2.specializedQ4Q6TextEnabled());
            }
            // V6.32.0 batch path is the production preference. This token path
            // remains the exact GPU fallback if batch residency is unavailable.
            // Bias and Q/K head RMSNorm remain CPU-authoritative; CUDA performs
            // RoPE + causal GQA. A token-level rejection/failure falls back
            // immediately to the established CPU causal path.
            for (int t = 0; t < batch; t++) {
                if ((t & 63) == 0) KAIPlannerPrefillCancel.check();
                int position = startPosition + t;
                addBiasInPlace(q[t], qBias);
                addBiasInPlace(k[t], kBias);
                addBiasInPlace(v[t], vBias);
                applyPerHeadRmsNormWeightedInPlace(
                        q[t], w.headCount(), w.headDim(), w.queryNormInternal(), w.rmsEpsilon());
                applyPerHeadRmsNormWeightedInPlace(
                        k[t], w.kvHeadCount(), w.headDim(), w.keyNormInternal(), w.rmsEpsilon());

                boolean gpuAttention = (wideTextCudaPrefill
                        && Boolean.getBoolean("kai.qwen3.wide.cudaAttention.disabled")) ? false : inputMrope
                        ? KAICudaPrefillAttentionStage2.executeMropeToken(
                                q[t], k[t], v[t], attention[t], position,
                                mropePositions[t], mropeSections, w, cache)
                        : KAICudaPrefillAttentionStage2.executeToken(
                                q[t], k[t], v[t], attention[t], position, w, cache);
                if (gpuAttention) {
                    gpuAttentionTokens++;
                    // Wide-head text Stage-2 always commits the exact CUDA-
                    // rotated K to host regardless of caller: never reintroduce the
                    // v6.54.33 GPU-only-prefix / CPU-decode KV mismatch.
                    if (!wideTextCudaPrefill && cache.gpuPrimary()
                            && !KAICudaAttentionGqaRuntime.hostMirrorRequested()) {
                        cache.appendDeviceResident(position);
                        KAICudaAttentionGqaRuntime.noteDeviceKvCommit();
                    } else {
                        cache.append(position, k[t], v[t]);
                    }
                    if (tracePrefill && ((t + 1) % progressInterval == 0 || t + 1 == batch)) {
                        System.setProperty("kai.llama.prefill.live.attentionProgress",
                                (t + 1) + "/" + batch);
                        System.setProperty("kai.llama.prefill.live.updated",
                                Long.toString(System.currentTimeMillis()));
                        System.out.printf(java.util.Locale.ROOT,
                                "[KAI-PREFILL] ts=%s stage=ATTENTION_PROGRESS layer=%d completed=%d total=%d gpuTokens=%d cpuFallbackTokens=%d elapsedMs=%.3f%n",
                                KAIEngineServiceTrace.timestamp(), w.layer(), t + 1, batch,
                                gpuAttentionTokens, cpuFallbackTokens,
                                (System.nanoTime() - attentionStarted) / 1_000_000.0);
                    }
                    continue;
                }
                cpuFallbackTokens++;

                if (inputMrope) {
                    applyInputMropeByHead(q[t], w.headCount(), w.headDim(), w.ropeDims(),
                            mropePositions[t], mropeSections, w.ropeFreqBase());
                    applyInputMropeByHead(k[t], w.kvHeadCount(), w.headDim(), w.ropeDims(),
                            mropePositions[t], mropeSections, w.ropeFreqBase());
                } else {
                    applyRopeByHead(q[t], w.headCount(), w.headDim(), w.ropeDims(),
                            position, w.ropeFreqBase(), w.ropeNeox());
                    applyRopeByHead(k[t], w.kvHeadCount(), w.headDim(), w.ropeDims(),
                            position, w.ropeFreqBase(), w.ropeNeox());
                }
                cache.append(position, k[t], v[t]);
                int attentionPositions = position + 1;
                for (int qHead = 0; qHead < qHeads; qHead++) {
                    int kvHead = qHead / queriesPerKvHead;
                    int qBase = qHead * headDim;
                    float[] scores = new float[attentionPositions];
                    for (int p = 0; p < attentionPositions; p++) {
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) {
                            dot += (double) q[t][qBase + d] * cache.key(p, kvHead, d);
                        }
                        scores[p] = (float) (dot * invSqrtHeadDim);
                    }
                    float[] probabilities = router.executeF32Softmax(scores).output();
                    double probabilitySum = 0.0;
                    for (float probability : probabilities) probabilitySum += probability;
                    maxProbabilitySumError = Math.max(
                            maxProbabilitySumError, Math.abs(probabilitySum - 1.0));
                    for (int d = 0; d < headDim; d++) {
                        double sum = 0.0;
                        for (int p = 0; p < attentionPositions; p++) {
                            sum += (double) probabilities[p] * cache.value(p, kvHead, d);
                        }
                        attention[t][qBase + d] = (float) sum;
                    }
                }
                if (tracePrefill && ((t + 1) % progressInterval == 0 || t + 1 == batch)) {
                        System.setProperty("kai.llama.prefill.live.attentionProgress",
                                (t + 1) + "/" + batch);
                        System.setProperty("kai.llama.prefill.live.updated",
                                Long.toString(System.currentTimeMillis()));
                    System.out.printf(java.util.Locale.ROOT,
                            "[KAI-PREFILL] ts=%s stage=ATTENTION_PROGRESS layer=%d completed=%d total=%d gpuTokens=%d cpuFallbackTokens=%d elapsedMs=%.3f%n",
                            KAIEngineServiceTrace.timestamp(), w.layer(), t + 1, batch,
                            gpuAttentionTokens, cpuFallbackTokens,
                            (System.nanoTime() - attentionStarted) / 1_000_000.0);
                }
            }
            if (tracePrefill) {
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-PREFILL] ts=%s stage=ATTENTION_END layer=%d total=%d gpuTokens=%d cpuFallbackTokens=%d elapsedMs=%.3f%n",
                        KAIEngineServiceTrace.timestamp(), w.layer(), batch,
                        gpuAttentionTokens, cpuFallbackTokens,
                        (System.nanoTime() - attentionStarted) / 1_000_000.0);
            }
        } else if (!mropeBatchDone) {
            if (Boolean.parseBoolean(System.getProperty("kai.llama.prefill.progress.enabled", "true"))) {
                System.out.println("[KAI-PREFILL] ts=" + KAIEngineServiceTrace.timestamp()
                        + " stage=ATTENTION_PATH layer=" + w.layer()
                        + " mode=CPU_CONTROL batch=" + batch
                        + " start=" + startPosition
                        + " textCudaStage2=" + KAICudaPrefillAttentionStage2.textEnabled());
            }
            // V6.32.0 stable control: materialize all K/V first, then causal
            // attention. This keeps Q4/Q6 control runs byte-for-byte on the
            // previously validated ordering.
            for (int t = 0; t < batch; t++) {
                if ((t & 63) == 0) KAIPlannerPrefillCancel.check();
                int position = startPosition + t;
                addBiasInPlace(q[t], qBias);
                addBiasInPlace(k[t], kBias);
                addBiasInPlace(v[t], vBias);
                applyPerHeadRmsNormWeightedInPlace(
                        q[t], w.headCount(), w.headDim(), w.queryNormInternal(), w.rmsEpsilon());
                applyPerHeadRmsNormWeightedInPlace(
                        k[t], w.kvHeadCount(), w.headDim(), w.keyNormInternal(), w.rmsEpsilon());
                if (inputMrope) {
                    applyInputMropeByHead(q[t], w.headCount(), w.headDim(), w.ropeDims(),
                            mropePositions[t], mropeSections, w.ropeFreqBase());
                    applyInputMropeByHead(k[t], w.kvHeadCount(), w.headDim(), w.ropeDims(),
                            mropePositions[t], mropeSections, w.ropeFreqBase());
                } else {
                    applyRopeByHead(q[t], w.headCount(), w.headDim(), w.ropeDims(),
                            position, w.ropeFreqBase(), w.ropeNeox());
                    applyRopeByHead(k[t], w.kvHeadCount(), w.headDim(), w.ropeDims(),
                            position, w.ropeFreqBase(), w.ropeNeox());
                }
                cache.append(position, k[t], v[t]);
            }
            if (inputMrope) {
                // V6.32.0: M-RoPE changes Q/K positioning only; it must not
                // force the causal GQA itself back to scalar loops.  Reuse the
                // already rotated Q plus the exact CPU KV authority through a
                // Vector-API tensor engine.  Stable TTT remains in the legacy
                // branch below and is therefore untouched.
                KAILlamaCausalGqaCpuTensorEngine.Result cpuGqa =
                        KAILlamaCausalGqaCpuTensorEngine.execute(
                                q, startPosition, cache, qHeads, kvHeads, headDim);
                attention = cpuGqa.output();
                maxProbabilitySumError = Math.max(
                        maxProbabilitySumError, cpuGqa.maxProbabilitySumError());
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-MROPE-GQA-CPU] layer=%02d batch=%d start=%d qHeads=%d kvHeads=%d headDim=%d pairs=%d ms=%.3f maxProbErr=%.9g %s authority=CPU_REFERENCE_FAILOVER_V6.32.0%n",
                        w.layer(), batch, startPosition, qHeads, kvHeads, headDim,
                        cpuGqa.causalHeadPairs(), cpuGqa.elapsedNanos() / 1_000_000.0,
                        cpuGqa.maxProbabilitySumError(),
                        KAILlamaCausalGqaCpuTensorEngine.runtimeDescription());
            } else if (KAITextPrefillCpuTensorGate.eligible(batch)) {
                // Numerically checked CPU tensor path already used by M-RoPE.
                // No CUDA mixed-plan experiment is enabled by this branch.
                try {
                    KAILlamaCausalGqaCpuTensorEngine.Result tensor =
                            KAILlamaCausalGqaCpuTensorEngine.execute(
                                    q, startPosition, cache, qHeads, kvHeads, headDim);
                    attention = tensor.output();
                    maxProbabilitySumError = Math.max(maxProbabilitySumError,
                            tensor.maxProbabilitySumError());
                    System.out.printf(java.util.Locale.ROOT,
                            "[KAI-TEXT-PREFILL] layer=%d batch=%d attentionMs=%.3f mode=CPU_TENSOR_VALIDATED gpuExperimental=false%n",
                            w.layer(), batch, tensor.elapsedNanos() / 1_000_000.0);
                } catch (java.util.concurrent.CancellationException cancellation) {
                    throw cancellation;
                } catch (RuntimeException failure) {
                    System.err.println("[KAI-TEXT-PREFILL] layer=" + w.layer()
                            + " mode=CPU_TENSOR_FAILED fallback=SCALAR reason=" + failure);
                    KAITextPrefillCpuTensorGate.disableAfterFailure();
                    maxProbabilitySumError = scalarTextCausalGqa(
                            q, cache, attention, startPosition, qHeads, kvHeads,
                            headDim, queriesPerKvHead, invSqrtHeadDim, router,
                            maxProbabilitySumError);
                }
            } else {
                maxProbabilitySumError = scalarTextCausalGqa(
                        q, cache, attention, startPosition, qHeads, kvHeads,
                        headDim, queriesPerKvHead, invSqrtHeadDim, router,
                        maxProbabilitySumError);
            }
        }
        if (kProjection != null) kProjection.close();
        if (vProjection != null) vProjection.close();
        if (qProjection != null) qProjection.close();

        // V6.32.0: complete layer-resident prefill. Attention-O, both residuals,
        // row RMSNorm and FFN stay on the shared CUDA stream; intermediate layers
        // return an opaque device activation consumed by the next layer.
        KAICudaAttentionGqaRuntime.ResidentPrefillAttention fullResidentAttention =
                mropeBatchDone ? KAICudaAttentionGqaRuntime.residentPrefillAttention(
                        batch, Math.multiplyExact(qHeads, headDim)) : null;
        if (fullResidentAttention != null) {
            float[][] residentOutputs = new float[batch][w.embeddingSize()];
            KAICudaQ4KRuntime.PrefillResidentLayerResult layerResident =
                    KAICudaQ4KRuntime.executePrefillLayerResidentBatch(
                            w, fullResidentAttention, inputs, residentOutputs, materializeOutput);
            if (layerResident != null) {
                prefillMetrics = prefillMetrics.plus(layerResident.metrics);
                long elapsed = System.nanoTime() - start;
                KAITensorExecutionMode mode = router.decideF32MatVec(
                        w.embeddingSize(), w.embeddingSize()).mode();
                return new BatchResult(
                        residentOutputs, startPosition, batch, cache.usedPositions(), mode,
                        maxProbabilitySumError, prefillMetrics, elapsed);
            }
            // Continue through the V6.32.0 host compatibility path only after
            // restoring the exact previous-layer activation if one was resident.
            if (KAICudaQ4KRuntime.currentPrefillLayerActivation(batch,w.embeddingSize()) != null) {
                if (!KAICudaQ4KRuntime.materializeCurrentPrefillLayer(inputs))
                    throw new IllegalStateException("Unable to materialize resident layer after full-chain rejection; recovery="
                            + System.getProperty("kai.cuda.prefill.layerResident.materialize.lastFailure", "UNKNOWN"));
                KAICudaQ4KRuntime.clearCurrentPrefillLayerActivation();
            }
        }

        // V6.32.0: a successful batched IM-RoPE/GQA leaves the full attention
        // matrix resident. Feed it directly to Attention-O BatchN; only the O
        // projection result crosses to host for the still-compatible residual/FFN path.
        KAICudaAttentionGqaRuntime.ResidentPrefillAttention residentPrefillAttention =
                mropeBatchDone ? KAICudaAttentionGqaRuntime.residentPrefillAttention(
                        batch, Math.multiplyExact(qHeads, headDim)) : null;
        float[][] attentionProjection = new float[batch][w.embeddingSize()];
        float[][] residualAfterAttention = new float[batch][];
        KAIPrefillMetrics residentAttnOMetrics = residentPrefillAttention == null ? null
                : KAICudaQ4KRuntime.executePrefillAttentionOutputResidentBatch(
                        w.attentionOutput(), residentPrefillAttention, attentionProjection);
        if (residentAttnOMetrics != null) {
            prefillMetrics = prefillMetrics.plus(residentAttnOMetrics);
            for (int t = 0; t < batch; t++) {
                residualAfterAttention[t] = router.executeF32VectorAdd(
                        inputs[t], attentionProjection[t]).output();
            }
        } else {
            // If the new resident O gate rejects, materialize the exact Stage2
            // attention once and use the established projection path. Consume
            // the pooled projection output before close() releases it.
            if (residentPrefillAttention != null
                    && !KAICudaAttentionGqaRuntime.materializeResidentPrefillAttention(
                            residentPrefillAttention, attention)) {
                throw new IllegalStateException("Unable to materialize resident prefill attention for fallback");
            }
            try (KAILlamaWeightMatrix.BatchProjectionResult attentionOutputProjection =
                         w.attentionOutput().matBatchMeasured(router, attention, prefillWorkspace)) {
                prefillMetrics = prefillMetrics.plus(attentionOutputProjection.metrics());
                float[][] legacyAttentionProjection = attentionOutputProjection.output();
                for (int t = 0; t < batch; t++) {
                    residualAfterAttention[t] = router.executeF32VectorAdd(
                            inputs[t], legacyAttentionProjection[t]).output();
                }
            }
        }

        float[][] ffnNorm = new float[batch][];
        float[] ffnNormWeight = w.ffnNorm();
        for (int t = 0; t < batch; t++) {
            ffnNorm[t] = router.executeF32RmsNorm(
                    residualAfterAttention[t], w.rmsEpsilon()).output();
            multiplyInPlace(ffnNorm[t], ffnNormWeight);
        }

        float[][] outputs = new float[batch][];
        if (w.isMoE()) {
            float[][] mixed = KAIMoEExecutor.executeBatch(router, w.moeWeights(), ffnNorm);
            for (int t = 0; t < batch; t++) {
                outputs[t] = router.executeF32VectorAdd(residualAfterAttention[t], mixed[t]).output();
            }
        } else {
        float[][] fusedDown = new float[batch][w.embeddingSize()];
        KAIPrefillMetrics fusedFfnMetrics = KAICudaQ4KRuntime.executePrefillMixedFfnChain(
                w.ffnGate(), w.ffnUp(), w.ffnDown(), ffnNorm, fusedDown);
        if (fusedFfnMetrics == null) {
            fusedFfnMetrics = KAICudaQ4KRuntime.executePrefillQ4FfnChain(
                    w.ffnGate(), w.ffnUp(), w.ffnDown(), ffnNorm, fusedDown);
        }
        if (fusedFfnMetrics != null) {
            prefillMetrics = prefillMetrics.plus(fusedFfnMetrics);
            for (int t = 0; t < batch; t++) {
                outputs[t] = router.executeF32VectorAdd(
                        residualAfterAttention[t], fusedDown[t]).output();
            }
        } else {
            float[][] swiglu = new float[batch][];
            try (KAILlamaWeightMatrix.BatchProjectionResult gateProjection =
                         w.ffnGate().matBatchMeasured(router, ffnNorm, prefillWorkspace);
                 KAILlamaWeightMatrix.BatchProjectionResult upProjection =
                         w.ffnUp().matBatchMeasured(router, ffnNorm, prefillWorkspace)) {
                prefillMetrics = prefillMetrics.plus(gateProjection.metrics())
                        .plus(upProjection.metrics());
                float[][] gate = gateProjection.output();
                float[][] up = upProjection.output();
                for (int t = 0; t < batch; t++) {
                    swiglu[t] = router.executeF32SiluMul(gate[t], up[t]).output();
                }
            }

            try (KAILlamaWeightMatrix.BatchProjectionResult downProjection =
                         w.ffnDown().matBatchMeasured(router, swiglu, prefillWorkspace)) {
                prefillMetrics = prefillMetrics.plus(downProjection.metrics());
                float[][] down = downProjection.output();
                for (int t = 0; t < batch; t++) {
                    outputs[t] = router.executeF32VectorAdd(
                            residualAfterAttention[t], down[t]).output();
                }
            }
        }

        }
        long elapsed = System.nanoTime() - start;
        KAITensorExecutionMode mode = router.decideF32MatVec(
                w.embeddingSize(), w.embeddingSize()).mode();
        return new BatchResult(
                outputs, startPosition, batch, cache.usedPositions(), mode,
                maxProbabilitySumError, prefillMetrics, elapsed);
    }

    public record BatchResult(
            float[][] outputs,
            int startPosition,
            int tokenCount,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            KAIPrefillMetrics prefillMetrics,
            long elapsedNanos) {
        public BatchResult {
            Objects.requireNonNull(outputs, "outputs");
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(prefillMetrics, "prefillMetrics");
            if (tokenCount <= 0 || outputs.length != tokenCount || startPosition < 0
                    || cachePositions != startPosition + tokenCount
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid Transformer batch result");
            }
            float[][] copy = new float[outputs.length][];
            for (int i = 0; i < outputs.length; i++) {
                if (outputs[i] == null || outputs[i].length == 0) {
                    throw new IllegalArgumentException("empty Transformer batch row");
                }
                copy[i] = outputs[i].clone();
            }
            outputs = copy;
        }
        @Override public float[][] outputs() {
            float[][] copy = new float[outputs.length][];
            for (int i = 0; i < outputs.length; i++) copy[i] = outputs[i].clone();
            return copy;
        }
        float[][] outputsInternal() { return outputs; }
    }

    /**
     * V6.32.0 rare-path safety net. Recomputes only the host query and
     * Attention vector after a resident CUDA state becomes unreadable. The CPU
     * KV mirror already contains the current K/V, so no duplicate cache append
     * occurs. Once shared CUDA is disabled, matrix routing naturally falls back
     * to the established CPU implementation.
     */
    private void recomputeAttentionHostForFailover(
            float[] attnNorm, float[] q, float[] attention, int position,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cache,
            KAIDecodeWorkspace workspace) {
        w.query().matVecInto(router, attnNorm, q, workspace.kernelProfile());
        addBiasInPlace(q, w.queryBiasInternal());
        applyPerHeadRmsNormWeightedInPlace(
                q, w.headCount(), w.headDim(), w.queryNormInternal(), w.rmsEpsilon());
        KAIDecodeWorkspace.ropeByHeadInPlace(
                q, w.headCount(), w.headDim(), w.ropeDims(), position,
                w.ropeFreqBase(), w.ropeNeox());

        java.util.Arrays.fill(attention, 0.0f);
        int headDim = w.headDim();
        int qHeads = w.headCount();
        int kvHeads = w.kvHeadCount();
        int queriesPerKvHead = qHeads / kvHeads;
        int attentionPositions = position + 1;
        float scale = (float) (1.0 / Math.sqrt(headDim));
        float[] scores = workspace.scores();
        float[] probabilities = workspace.probabilities();
        double[] expValues = workspace.expValues();
        for (int qHead = 0; qHead < qHeads; qHead++) {
            int kvHead = qHead / queriesPerKvHead;
            int qBase = qHead * headDim;
            for (int t = 0; t < attentionPositions; t++) {
                double dot = 0.0d;
                for (int d = 0; d < headDim; d++) {
                    dot += (double) q[qBase + d] * cache.key(t, kvHead, d);
                }
                scores[t] = (float) (dot * scale);
            }
            KAIDecodeWorkspace.softmaxInto(scores, attentionPositions, probabilities, expValues);
            for (int d = 0; d < headDim; d++) {
                double sum = 0.0d;
                for (int t = 0; t < attentionPositions; t++) {
                    sum += (double) probabilities[t] * cache.value(t, kvHead, d);
                }
                attention[qBase + d] = (float) sum;
            }
        }
        System.out.println("[KAI-CUDA-ATTENTION-LAZY-D2H] fallback=CPU_RECOMPUTE status=READY");
    }

    /**
     * Qwen3-VL decoder IM-RoPE, matching llama.cpp rope_multi(is_imrope=true).
     * Input tuple is [t,x,y,z], while IM-RoPE sections consume t,h(y),w(x),z.
     * Channel pairing is NeoX style: first half against second half.
     */
    private static void applyInputMropeByHead(
            float[] vector,
            int headCount,
            int headDim,
            int ropeDims,
            int[] position,
            int[] sections,
            float freqBase) {
        if (ropeDims <= 0 || ropeDims > headDim || (ropeDims & 1) != 0) {
            throw new IllegalArgumentException("invalid IM-RoPE dimensions");
        }
        int sectDims = sections[0] + sections[1] + sections[2] + sections[3];
        if (sectDims <= 0 || sectDims != ropeDims / 2) {
            throw new IllegalArgumentException("invalid IM-RoPE sections");
        }
        double thetaScale = Math.pow((double) freqBase, -2.0d / ropeDims);
        int half = ropeDims / 2;
        for (int head = 0; head < headCount; head++) {
            int base = head * headDim;
            double theta = 1.0d;
            for (int pair = 0; pair < half; pair++) {
                int sector = pair % sectDims;
                int pos;
                if (sector % 3 == 1 && sector < 3 * sections[1]) {
                    pos = position[2]; // h / y
                } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                    pos = position[1]; // w / x
                } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                    pos = position[0]; // temporal
                } else {
                    pos = position[3];
                }
                double angle = pos * theta;
                double c = Math.cos(angle);
                double sn = Math.sin(angle);
                float x0 = vector[base + pair];
                float x1 = vector[base + half + pair];
                vector[base + pair] = (float) (x0 * c - x1 * sn);
                vector[base + half + pair] = (float) (x0 * sn + x1 * c);
                theta *= thetaScale;
            }
        }
    }

    private void applyRopeByHead(
            float[] vector,
            int headCount,
            int headDim,
            int ropeDims,
            int position,
            float freqBase,
            boolean ropeNeox) {

        for (int head = 0; head < headCount; head++) {
            int base = head * headDim;
            float[] slice = new float[headDim];
            System.arraycopy(vector, base, slice, 0, headDim);
            float[] rotated = ropeNeox
                    ? router.executeF32RopeNeox(
                            slice, ropeDims, position, freqBase).output()
                    : router.executeF32RopeNormal(
                            slice, ropeDims, position, freqBase).output();
            System.arraycopy(rotated, 0, vector, base, headDim);
        }
    }

    /**
     * V6.32.0 Qwen3 Q/K RMSNorm.  The GGUF attn_q_norm/attn_k_norm
     * vectors have headDim elements and are shared by every Q/K head.
     * No temporary arrays are created in decode.
     */

    private static double maxAbsDiff(float[] a, float[] b) {
        if (a.length != b.length) return Double.POSITIVE_INFINITY;
        double max = 0.0;
        for (int i = 0; i < a.length; i++) max = Math.max(max, Math.abs((double)a[i] - b[i]));
        return max;
    }

    private static double maxRelDiff(float[] a, float[] b) {
        if (a.length != b.length) return Double.POSITIVE_INFINITY;
        double max = 0.0;
        for (int i = 0; i < a.length; i++) {
            double den = Math.max(1.0e-6, Math.abs((double)a[i]));
            max = Math.max(max, Math.abs((double)a[i] - b[i]) / den);
        }
        return max;
    }

    private static void applyPerHeadRmsNormWeightedInPlace(
            float[] values, int headCount, int headDim, float[] weight, float epsilon) {
        if (weight == null) return;
        if (values.length != headCount * headDim || weight.length != headDim) {
            throw new IllegalArgumentException("Q/K per-head RMSNorm shape mismatch");
        }
        for (int head = 0; head < headCount; head++) {
            int base = head * headDim;
            double sumSquares = 0.0d;
            for (int i = 0; i < headDim; i++) {
                float value = values[base + i];
                sumSquares += (double) value * value;
            }
            double inverseRms = 1.0d / Math.sqrt(sumSquares / headDim + epsilon);
            for (int i = 0; i < headDim; i++) {
                values[base + i] = (float) (values[base + i] * inverseRms) * weight[i];
            }
        }
    }

    private static void addBiasInPlace(float[] values, float[] bias) {
        if (bias == null) return;
        if (values.length != bias.length) {
            throw new IllegalArgumentException("bias length mismatch");
        }
        for (int i=0;i<values.length;i++) values[i] += bias[i];
    }

    private static void multiplyInPlace(float[] values, float[] weights) {
        if (values.length != weights.length) {
            throw new IllegalArgumentException("elementwise multiply length mismatch");
        }
        for (int i = 0; i < values.length; i++) {
            values[i] *= weights[i];
        }
    }

    public record Result(
            float[] output,
            int position,
            int attentionPositions,
            int headCount,
            int kvHeadCount,
            int ffnSize,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            long elapsedNanos) {

        public Result {
            Objects.requireNonNull(output, "output");
            Objects.requireNonNull(selectedMode, "selectedMode");
            if (output.length == 0 || position < 0 || attentionPositions <= 0
                    || headCount <= 0 || kvHeadCount <= 0 || ffnSize <= 0
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid Transformer block result metadata");
            }
            output = output.clone();
        }

        @Override
        public float[] output() {
            return output.clone();
        }
        float[] outputInternal() { return output; }
    }
    /** Original stable scalar text causal attention, preserved as exact fallback. */
    private static double scalarTextCausalGqa(float[][] q, KAILlamaBlockKVCache cache,
            float[][] attention, int startPosition, int qHeads, int kvHeads, int headDim,
            int queriesPerKvHead, float invSqrtHeadDim, KAITensorExecutionRouter router,
            double maxProbabilitySumError) {
        int batch = q.length;
                for (int t = 0; t < batch; t++) {
                    int position = startPosition + t;
                    int attentionPositions = position + 1;
                    for (int qHead = 0; qHead < qHeads; qHead++) {
                        int kvHead = qHead / queriesPerKvHead;
                        int qBase = qHead * headDim;
                        float[] scores = new float[attentionPositions];
                        for (int p = 0; p < attentionPositions; p++) {
                            double dot = 0.0;
                            for (int d = 0; d < headDim; d++) {
                                dot += (double) q[t][qBase + d] * cache.key(p, kvHead, d);
                            }
                            scores[p] = (float) (dot * invSqrtHeadDim);
                        }
                        float[] probabilities = router.executeF32Softmax(scores).output();
                        double probabilitySum = 0.0;
                        for (float probability : probabilities) probabilitySum += probability;
                        maxProbabilitySumError = Math.max(
                                maxProbabilitySumError, Math.abs(probabilitySum - 1.0));
                        for (int d = 0; d < headDim; d++) {
                            double sum = 0.0;
                            for (int p = 0; p < attentionPositions; p++) {
                                sum += (double) probabilities[p] * cache.value(p, kvHead, d);
                            }
                            attention[t][qBase + d] = (float) sum;
                        }
                    }
                }
        return maxProbabilitySumError;
    }


}
