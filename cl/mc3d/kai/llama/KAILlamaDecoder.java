package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Decoder Llama N-layer para una posición/token por llamada.
 *
 * V6.32.0 encadena el bloque Transformer certificado en V6.32.0 y mantiene
 * un KV cache independiente por layer. Todas las operaciones tensoriales
 * continúan pasando por KAITensorExecutionRouter; no existe binding OpenGL
 * alternativo.
 */
public final class KAILlamaDecoder {

    private final KAITensorExecutionRouter router;
    private final KAILlamaTransformerBlock block;

    public KAILlamaDecoder(KAITensorExecutionRouter router) {
        this(router, new KAIPrefillWorkspace());
    }

    KAILlamaDecoder(
            KAITensorExecutionRouter router,
            KAIPrefillWorkspace prefillWorkspace) {
        this.router = Objects.requireNonNull(router, "router");
        this.block = new KAILlamaTransformerBlock(
                router, Objects.requireNonNull(prefillWorkspace, "prefillWorkspace"));
    }

    public Result forward(
            float[] input,
            int position,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache) {

        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        if (position < 0) {
            throw new IllegalArgumentException("position < 0");
        }
        if (input.length != weights.embeddingSize()) {
            throw new IllegalArgumentException("decoder input embedding size mismatch");
        }
        if (cache.layerCount() != weights.layerCount()
                || cache.kvHeadCount() != weights.kvHeadCount()
                || cache.headDim() != weights.headDim()) {
            throw new IllegalArgumentException("decoder KV cache topology mismatch");
        }
        if (cache.usedPositions() != position) {
            throw new IllegalArgumentException(
                    "decoder KV position mismatch: used=" + cache.usedPositions()
                    + " position=" + position);
        }

        long start = System.nanoTime();
        float[] hidden = input.clone();
        double maxProbabilitySumError = 0.0;
        long blockElapsedNanos = 0L;
        KAITensorExecutionMode selectedMode = null;

        for (int layer = 0; layer < weights.layerCount(); layer++) {
            KAILlamaTransformerBlock.Result result = block.forward(
                    hidden,
                    position,
                    weights.layer(layer),
                    cache.layer(layer));
            hidden = result.outputInternal();
            maxProbabilitySumError = Math.max(
                    maxProbabilitySumError,
                    result.maxProbabilitySumError());
            blockElapsedNanos += result.elapsedNanos();
            if (selectedMode == null) {
                selectedMode = result.selectedMode();
            } else if (selectedMode != result.selectedMode()) {
                // El resultado conserva una sola etiqueta sólo si el backend es homogéneo.
                selectedMode = router.decideF32MatVec(
                        weights.embeddingSize(), weights.embeddingSize()).mode();
            }
        }

        long elapsed = System.nanoTime() - start;
        if (selectedMode == null) {
            throw new IllegalStateException("decoder executed zero layers");
        }

        return new Result(
                hidden,
                position,
                weights.layerCount(),
                cache.usedPositions(),
                selectedMode,
                maxProbabilitySumError,
                blockElapsedNanos,
                elapsed);
    }


    /**
     * Opt-in typed graph execution, sharing the SAME certified transformer
     * block and tensor router as {@link #forward}. Not selected by the regular
     * inference engine. A recurrent node is rejected during preflight before
     * any KV or recurrent state is mutated. This route is token-only and does
     * not substitute resident decode, DeepStack or multimodal prefill.
     */
    public Result forwardGraph(
            float[] input, int position, KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            cl.mc3d.kai.llama.runtime.KAIExecutionGraph graph) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(graph, "graph");
        if (position < 0 || input.length != weights.embeddingSize()
                || graph.embeddingSize() != weights.embeddingSize()
                || cache.layerCount() != weights.layerCount()
                || cache.kvHeadCount() != weights.kvHeadCount()
                || cache.headDim() != weights.headDim()
                || cache.usedPositions() != position) {
            throw new IllegalArgumentException("GRAPH_DECODER_TOPOLOGY_OR_POSITION_MISMATCH");
        }
        // Token-level bridge currently accepts only the same linear chain as
        // the conventional decoder. Future architectures register kernels, not
        // hard-coded branches in KAILlamaDecoder.
        String predecessor = cl.mc3d.kai.llama.runtime.KAIExecutionGraph.INPUT;
        if (graph.nodes().size() != weights.layerCount())
            throw new IllegalArgumentException("GRAPH_DECODER_LAYER_COUNT_MISMATCH");
        for (int layer = 0; layer < graph.nodes().size(); layer++) {
            var node = graph.nodes().get(layer);
            if (node.layer() != layer || node.inputs().size() != 1
                    || !node.inputs().get(0).equals(predecessor))
                throw new IllegalArgumentException("GRAPH_DECODER_LAYER_ORDER_MISMATCH");
            predecessor = node.id();
        }
        if (!graph.output().equals(predecessor))
            throw new IllegalArgumentException("GRAPH_DECODER_FINAL_OUTPUT_MISMATCH");

        long start = System.nanoTime();
        final double[] maxProb = {0.0};
        final long[] blockNanos = {0L};
        final KAITensorExecutionMode[] selected = {null};
        float[] output = cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.execute(
                graph, input, position,
                new cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.KernelBinding() {
                    @Override public boolean supports(
                            cl.mc3d.kai.llama.runtime.KAIExecutionGraph.Node node) {
                        return node.operation() ==
                                cl.mc3d.kai.llama.runtime.KAIExecutionGraph.Operation.TRANSFORMER_BLOCK
                                && node.state() ==
                                cl.mc3d.kai.llama.runtime.KAIExecutionGraph.StateKind.KV_CACHE;
                    }
                    @Override public float[] invoke(
                            cl.mc3d.kai.llama.runtime.KAIExecutionGraph.Node node,
                            float[][] operands, int tokenPosition) {
                        KAILlamaTransformerBlock.Result result = block.forward(
                                operands[0], tokenPosition,
                                weights.layer(node.layer()), cache.layer(node.layer()));
                        maxProb[0] = Math.max(maxProb[0], result.maxProbabilitySumError());
                        blockNanos[0] += result.elapsedNanos();
                        if (selected[0] == null) selected[0] = result.selectedMode();
                        else if (selected[0] != result.selectedMode()) selected[0] =
                                router.decideF32MatVec(weights.embeddingSize(), weights.embeddingSize()).mode();
                        return result.outputInternal();
                    }
                });
        return new Result(output, position, weights.layerCount(), cache.usedPositions(),
                Objects.requireNonNull(selected[0], "GRAPH_ZERO_LAYERS"), maxProb[0],
                blockNanos[0], System.nanoTime() - start);
    }


    /**
     * Architecture-agnostic opt-in graph path. The registered operator binding
     * supplies architecture-specific mathematics and CPU/CUDA execution, while
     * KAIExecutionSession supplies the token boundary for KV/recurrent states.
     * Does not replace the established Qwen3-VL resident/prefill path.
     */
    public float[] forwardArchitectureGraph(float[] input, int position,
            cl.mc3d.kai.llama.runtime.KAIExecutionGraph graph,
            cl.mc3d.kai.llama.runtime.KAIExecutionSession session,
            cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.KernelBinding kernels) {
        return cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.execute(
                graph, input, position, kernels, session);
    }

    /** Shared architecture-agnostic layer-major prefill; standard Qwen3-VL
     * resident and DeepStack paths remain on their existing schedulers. */
    public float[][] forwardArchitectureGraphBatch(float[][] inputs, int startPosition,
            cl.mc3d.kai.llama.runtime.KAIExecutionGraph graph,
            cl.mc3d.kai.llama.runtime.KAIExecutionSession session,
            cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.KernelBinding kernels) {
        return cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor.executeLayerMajor(
                graph,inputs,startPosition,kernels,session);
    }

    /**
     * V6.32.0 reusable decode with exact token-end KV transaction.
     * The normal resident path stages all layers and commits with one D2H.
     * If the transaction aborts, the same token is re-run from the last exact
     * CPU checkpoint with resident chaining suppressed for that recovery pass.
     */
    ReusableResult forwardReusable(
            float[] input,
            int position,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            KAIDecodeWorkspace workspace) {
        return forwardReusable(input, position, position, weights, cache, workspace, false);
    }

    /**
     * V6.32.0 Qwen3-VL decode: physical KV position and logical RoPE
     * position are independent after media prefill. While this mode is active
     * the position-sensitive attention/RoPE path stays on CPU; projection and
     * output kernels may still use already-certified CUDA routes.
     */
    ReusableResult forwardReusable(
            float[] input,
            int position,
            int ropePosition,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            KAIDecodeWorkspace workspace,
            boolean forceCpuAttention) {

        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(workspace, "workspace");
        if (position < 0 || ropePosition < 0 || input.length != weights.embeddingSize()
                || cache.usedPositions() != position) {
            throw new IllegalArgumentException("invalid reusable decoder state");
        }

        // V6.32.0: forceCpuAttention is the permanent semantic/failover authority,
        // not a ban on a CPU-certified M-RoPE CUDA resident chain. Once the
        // logical-RoPE path is certified, multimodal continuation uses the same
        // exact token checkpoint and fence autotuner as TTT.
        boolean mropeDeviceContinuation = forceCpuAttention
                && KAICudaAttentionGqaRuntime.mropeDeviceContinuationReady(cache, position, weights);
        boolean mropeResidentChain = forceCpuAttention
                && (KAICudaAttentionGqaRuntime.mropeLogicalResidentReady() || mropeDeviceContinuation);
        boolean checkpoint = !weights.hasMoE() && (!forceCpuAttention || mropeResidentChain)
                && KAICudaAttentionGqaRuntime.beginTokenCheckpoint(position, weights, cache);
        if (mropeDeviceContinuation) {
            System.out.printf(java.util.Locale.ROOT,
                    "[KAI-CUDA-MROPE-DECODE-HANDOFF] active=true position=%d hostMirror=false authority=GPU_PRIMARY_PREFILL_KV_CONTINUATION_V6.53.1%n",
                    position);
        }
        KAICudaFenceAutotuner.TokenTrial fenceTrial = (!forceCpuAttention || mropeResidentChain)
                ? KAICudaFenceAutotuner.beginToken(position) : null;
        System.setProperty("kai.cuda.mrope.decode.residentChain", Boolean.toString(mropeResidentChain && checkpoint));
        try {
            return forwardReusableOnce(input, position, ropePosition, weights, cache, workspace,
                    checkpoint, fenceTrial, forceCpuAttention);
        } catch (KAICudaTokenCheckpointAbortException aborted) {
            if (fenceTrial != null) KAICudaFenceAutotuner.abortToken(fenceTrial);
            // CPU cache is still exactly at 'position': no layer append is made
            // before the token-wide checkpoint. Re-run this token safely.
            if (cache.usedPositions() != position) {
                throw new IllegalStateException("token checkpoint abort after partial CPU KV commit", aborted);
            }
            try {
                return forwardReusableOnce(input, position, ropePosition, weights, cache, workspace,
                        false, null, forceCpuAttention);
            } finally {
                KAICudaAttentionGqaRuntime.finishRecoveryToken();
            }
        } catch (RuntimeException | Error failure) {
            if (fenceTrial != null) KAICudaFenceAutotuner.abortToken(fenceTrial);
            throw failure;
        }
    }

    private ReusableResult forwardReusableOnce(
            float[] input,
            int position,
            int ropePosition,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            KAIDecodeWorkspace workspace,
            boolean tokenCheckpoint,
            KAICudaFenceAutotuner.TokenTrial fenceTrial,
            boolean forceCpuAttention) {

        long start = System.nanoTime();
        float[] a = workspace.hiddenA();
        float[] b = workspace.hiddenB();
        System.arraycopy(input, 0, a, 0, input.length);
        float[] current = a;
        float[] next = b;
        double maxProbabilitySumError = 0.0d;
        long blockElapsedNanos = 0L;

        KAICudaQ4KRuntime.ResidentBlockActivation residentActivation = null;
        final int fenceBatchSize = fenceTrial != null
                ? fenceTrial.batch() : KAICudaQ4KRuntime.layerHandoffFenceBatchSize();
        final boolean recovery = KAICudaAttentionGqaRuntime.recoveryTokenActive();
        for (int layer = 0; layer < weights.layerCount(); layer++) {
            boolean lastLayer = layer == weights.layerCount() - 1;
            if (tokenCheckpoint && !KAICudaAttentionGqaRuntime.residentReady(position)) {
                KAICudaAttentionGqaRuntime.abortTokenCheckpoint(
                        "resident chain became unavailable before layer=" + layer);
                throw new KAICudaTokenCheckpointAbortException(
                        "resident chain unavailable during token checkpoint");
            }
            // V6.32.0: physical autotuner varies only explicit post-FFN fence cadence.
            // Dataflow, KV checkpoint authority and numerical work remain identical.
            boolean mropeResidentLayer = forceCpuAttention
                    && (KAICudaAttentionGqaRuntime.mropeLogicalResidentReady()
                        || KAICudaAttentionGqaRuntime.mropeDeviceContinuationReady(cache.layer(layer), position));
            boolean keepResident = !weights.hasMoE()
                    && (!forceCpuAttention || mropeResidentLayer) && !recovery && !lastLayer
                    && KAICudaQ4KRuntime.layerHandoffReady();
            boolean materializeOutput = !keepResident;
            boolean fenceAfterBlock = keepResident && ((layer + 1) % fenceBatchSize == 0);
            KAILlamaTransformerBlock.ResidentDecodeResult step = block.forwardReusableResident(
                    current, next, position, ropePosition, weights.layer(layer), cache.layer(layer), workspace,
                    residentActivation, materializeOutput, fenceAfterBlock, forceCpuAttention);
            KAILlamaTransformerBlock.DecodeStats stats = step.stats();
            maxProbabilitySumError = Math.max(
                    maxProbabilitySumError, stats.maxProbabilitySumError());
            blockElapsedNanos += stats.elapsedNanos();
            residentActivation = keepResident ? step.residentOutput() : null;
            float[] swap = current;
            current = next;
            next = swap;
        }

        if (tokenCheckpoint) {
            if (!KAICudaAttentionGqaRuntime.commitTokenCheckpoint(cache, position)) {
                KAICudaAttentionGqaRuntime.abortTokenCheckpoint("commit returned false");
                throw new KAICudaTokenCheckpointAbortException("token checkpoint did not commit");
            }
        }

        long elapsedNanos = System.nanoTime() - start;
        if (fenceTrial != null) KAICudaFenceAutotuner.finishToken(fenceTrial, elapsedNanos);
        return new ReusableResult(
                current,
                position,
                weights.layerCount(),
                cache.usedPositions(),
                KAITensorExecutionMode.CPU_FALLBACK,
                maxProbabilitySumError,
                blockElapsedNanos,
                elapsedNanos);
    }

    record ReusableResult(
            float[] outputInternal,
            int position,
            int layerCount,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            long blockElapsedNanos,
            long elapsedNanos) { }


    /** V6.32.0 layer-major causal prompt prefill with measured projections. */
    public BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache) {
        return forwardBatch(inputs, startPosition, weights, cache, 0);
    }

    /**
     * V6.32.0 Qwen3-VL DeepStack-aware prefill. Plane zero is the normal
     * token/media embedding; planes 1..N are injected after decoder layers
     * 0..N-1 exactly as the Qwen3-VL text graph specifies.
     */
    public BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            int deepstackLayers) {
        return forwardBatch(inputs, startPosition, weights, cache, deepstackLayers, null, null);
    }

    /** V6.32.0 DeepStack + optional Qwen3-VL decoder IM-RoPE prefill. */
    public BatchResult forwardBatch(
            float[][] inputs,
            int startPosition,
            KAILlamaDecoderWeights weights,
            KAILlamaDecoderKVCache cache,
            int deepstackLayers,
            int[][] mropePositions,
            int[] mropeSections) {

        Objects.requireNonNull(inputs, "inputs");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        if (inputs.length == 0 || startPosition < 0) {
            throw new IllegalArgumentException("invalid decoder prefill batch");
        }
        if (cache.usedPositions() != startPosition) {
            throw new IllegalArgumentException(
                    "decoder KV prefill position mismatch: used=" + cache.usedPositions()
                    + " start=" + startPosition);
        }
        if (deepstackLayers < 0 || deepstackLayers > weights.layerCount()) {
            throw new IllegalArgumentException("invalid DeepStack layer count: " + deepstackLayers);
        }
        int baseWidth = weights.embeddingSize();
        int stackedWidth = Math.multiplyExact(baseWidth, 1 + deepstackLayers);
        boolean stacked = deepstackLayers > 0 && inputs[0] != null && inputs[0].length == stackedWidth;
        for (int i = 0; i < inputs.length; i++) {
            int actual = inputs[i] == null ? -1 : inputs[i].length;
            if (actual != baseWidth && !(stacked && actual == stackedWidth)) {
                throw new IllegalArgumentException("decoder prefill embedding mismatch at " + i
                        + ": actual=" + actual + " base=" + baseWidth + " stacked=" + stackedWidth);
            }
        }

        long start = System.nanoTime();
        float[][] hidden = new float[inputs.length][baseWidth];
        for (int i = 0; i < inputs.length; i++) System.arraycopy(inputs[i], 0, hidden[i], 0, baseWidth);
        double maxProbabilitySumError = 0.0;
        long blockElapsedNanos = 0L;
        KAITensorExecutionMode selectedMode = null;
        KAIPrefillMetrics prefillMetrics = KAIPrefillMetrics.zero();

        // v6.54.46: all visual embeddings are already available here. Return
        // only reconstructible vision-only GPU caches to the device before
        // allocating per-layer multimodal KV. No decoder weights/KV are freed.
        if (KAICudaVisionPrefillBoundaryPolicy.shouldRelease(
                cache.layerCount() > 0 && cache.layer(0).gpuPrimary(),
                mropePositions != null && mropePositions.length == inputs.length,
                inputs.length, weights.layerCount())) {
            KAICudaQ4KRuntime.releaseVisionCacheBeforeMultimodalPrefill(
                    inputs.length, weights.layerCount());
        }

        // V6.32.0 one resident prefill epoch. DeepStack planes are packed and
        // uploaded once so their layer injections do not force activation D2H.
        KAICudaQ4KRuntime.beginPrefillResidentChain(
                stacked ? inputs : null, inputs.length, baseWidth, stacked ? deepstackLayers : 0);

        final boolean tracePrefill = Boolean.parseBoolean(
                System.getProperty("kai.llama.prefill.progress.enabled", "true"));
        final long prefillStarted = System.nanoTime();
        System.clearProperty("kai.llama.prefill.live.attentionProgress");
        publishPlannerPrefillProgress("BEGIN", -1, weights.layerCount(), inputs.length, 0.0);
        if (tracePrefill) {
            System.out.println("[KAI-PREFILL] ts=" + KAIEngineServiceTrace.timestamp()
                    + " stage=BEGIN batch=" + inputs.length
                    + " layers=" + weights.layerCount()
                    + " startPosition=" + startPosition
                    + " textCudaStage2=" + KAICudaPrefillAttentionStage2.textEnabled()
                    + " textGate=" + KAICudaPrefillAttentionStage2.textGateDiagnostic()
                    + " textQ4Q6=" + KAICudaPrefillAttentionStage2.specializedQ4Q6TextEnabled()
                    + " planClass=" + System.getProperty("kai.cuda.production.planClass", "NONE"));
        }

        for (int layer = 0; layer < weights.layerCount(); layer++) {
            KAIPlannerPrefillCancel.check();
            final long layerStarted = System.nanoTime();
            System.clearProperty("kai.llama.prefill.live.attentionProgress");
            publishPlannerPrefillProgress("LAYER_BEGIN", layer, weights.layerCount(), inputs.length,
                    (System.nanoTime() - prefillStarted) / 1_000_000.0);
            if (tracePrefill) {
                System.out.println("[KAI-PREFILL] ts=" + KAIEngineServiceTrace.timestamp()
                        + " stage=LAYER_BEGIN layer=" + layer
                        + " layers=" + weights.layerCount()
                        + " batch=" + inputs.length);
            }
            // V6.32.0: start optional CUDA first-touch warmup only near the tail
            // of layer-major CPU prefill, preserving overlap without a multi-second
            // warmup-to-decode gap. No model/KV state is touched by the warmup.
            KAICudaLateWarmupCoordinator.maybeStart(layer, weights.layerCount());
            boolean finalLayer = layer == weights.layerCount() - 1;
            KAILlamaTransformerBlock.BatchResult result = block.forwardBatch(
                    hidden, startPosition, weights.layer(layer), cache.layer(layer),
                    mropePositions, mropeSections, finalLayer);
            boolean residentLayer = KAICudaQ4KRuntime.currentPrefillLayerIs(layer);
            if (residentLayer) {
                if (stacked && layer < deepstackLayers) {
                    if (!KAICudaQ4KRuntime.applyPrefillDeepstackPlane(layer)) {
                        // Exact fallback: materialize the resident layer once, then
                        // apply the same CPU DeepStack addition as the baseline.
                        float[][] recovered = result.outputsInternal();
                        if (!KAICudaQ4KRuntime.materializeCurrentPrefillLayer(recovered))
                            throw new IllegalStateException("Unable to recover resident DeepStack prefill activation; recovery="
                            + System.getProperty("kai.cuda.prefill.layerResident.materialize.lastFailure", "UNKNOWN"));
                        KAICudaQ4KRuntime.clearCurrentPrefillLayerActivation();
                        int planeOffset = Math.multiplyExact(layer + 1, baseWidth);
                        for (int t = 0; t < recovered.length; t++)
                            for (int d = 0; d < baseWidth; d++) recovered[t][d] += inputs[t][planeOffset + d];
                        hidden = recovered;
                    }
                }
                if (finalLayer) hidden = result.outputsInternal();
                // Intermediate resident layers intentionally keep the previous
                // host array untouched; the following layer consumes device state.
            } else {
                hidden = result.outputsInternal();
                if (stacked && layer < deepstackLayers) {
                    int planeOffset = Math.multiplyExact(layer + 1, baseWidth);
                    for (int t = 0; t < hidden.length; t++)
                        for (int d = 0; d < baseWidth; d++) hidden[t][d] += inputs[t][planeOffset + d];
                }
            }
            maxProbabilitySumError = Math.max(
                    maxProbabilitySumError, result.maxProbabilitySumError());
            blockElapsedNanos += result.elapsedNanos();
            prefillMetrics = prefillMetrics.plus(result.prefillMetrics());
            if (selectedMode == null) {
                selectedMode = result.selectedMode();
            } else if (selectedMode != result.selectedMode()) {
                selectedMode = router.decideF32MatVec(
                        weights.embeddingSize(), weights.embeddingSize()).mode();
            }
            publishPlannerPrefillProgress("LAYER_END", layer, weights.layerCount(), inputs.length,
                    (System.nanoTime() - prefillStarted) / 1_000_000.0);
            if (tracePrefill) {
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-PREFILL] ts=%s stage=LAYER_END layer=%d layers=%d batch=%d elapsedMs=%.3f totalElapsedMs=%.3f resident=%s%n",
                        KAIEngineServiceTrace.timestamp(), layer, weights.layerCount(), inputs.length,
                        (System.nanoTime() - layerStarted) / 1_000_000.0,
                        (System.nanoTime() - prefillStarted) / 1_000_000.0, residentLayer);
            }
        }

        publishPlannerPrefillProgress("END", weights.layerCount(), weights.layerCount(), inputs.length,
                (System.nanoTime() - prefillStarted) / 1_000_000.0);
        if (tracePrefill) {
            System.out.printf(java.util.Locale.ROOT,
                    "[KAI-PREFILL] ts=%s stage=END batch=%d layers=%d elapsedMs=%.3f%n",
                    KAIEngineServiceTrace.timestamp(), inputs.length, weights.layerCount(),
                    (System.nanoTime() - prefillStarted) / 1_000_000.0);
        }

        long elapsed = System.nanoTime() - start;
        if (selectedMode == null) {
            throw new IllegalStateException("decoder prefill executed zero layers");
        }
        return new BatchResult(
                hidden, startPosition, inputs.length, weights.layerCount(),
                cache.usedPositions(), selectedMode, maxProbabilitySumError,
                prefillMetrics, blockElapsedNanos, elapsed);
    }

    /** Minimal best-effort local diagnostic; never used for numerical dispatch. */
    private static void publishPlannerPrefillProgress(String stage, int layer, int layers,
            int batch, double elapsedMs) {
        System.setProperty("kai.llama.prefill.live.stage", stage);
        System.setProperty("kai.llama.prefill.live.layer", Integer.toString(layer));
        System.setProperty("kai.llama.prefill.live.layers", Integer.toString(layers));
        System.setProperty("kai.llama.prefill.live.batch", Integer.toString(batch));
        System.setProperty("kai.llama.prefill.live.elapsedMs",
                String.format(java.util.Locale.ROOT, "%.1f", elapsedMs));
        System.setProperty("kai.llama.prefill.live.updated", Long.toString(System.currentTimeMillis()));
    }

    private static float[][] clone2d(float[][] source) {
        float[][] copy = new float[source.length][];
        for (int i = 0; i < source.length; i++) copy[i] = source[i].clone();
        return copy;
    }

    public record BatchResult(
            float[][] outputs,
            int startPosition,
            int tokenCount,
            int layerCount,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            KAIPrefillMetrics prefillMetrics,
            long blockElapsedNanos,
            long elapsedNanos) {
        public BatchResult {
            Objects.requireNonNull(outputs, "outputs");
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(prefillMetrics, "prefillMetrics");
            if (tokenCount <= 0 || outputs.length != tokenCount || startPosition < 0
                    || layerCount <= 0 || cachePositions != startPosition + tokenCount
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0
                    || blockElapsedNanos < 0L || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid decoder batch result");
            }
            outputs = clone2d(outputs);
        }
        @Override public float[][] outputs() { return clone2d(outputs); }
        float[][] outputsInternal() { return outputs; }
    }

    public record Result(
            float[] output,
            int position,
            int layerCount,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            long blockElapsedNanos,
            long elapsedNanos) {

        public Result {
            Objects.requireNonNull(output, "output");
            Objects.requireNonNull(selectedMode, "selectedMode");
            if (output.length == 0 || position < 0 || layerCount <= 0
                    || cachePositions != position + 1
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0
                    || blockElapsedNanos < 0L || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid decoder result metadata");
            }
            output = output.clone();
        }

        @Override
        public float[] output() {
            return output.clone();
        }
        float[] outputInternal() { return output; }
    }
}
