package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * Forward estructural Llama para un token/posicion.
 *
 * token ID -> token embedding -> N-layer decoder -> final RMSNorm
 *          -> output projection -> logits[vocab].
 *
 * V6.32.0 no tokeniza ni samplea. Todas las primitivas tensoriales continúan
 * delegándose al KAITensorExecutionRouter.
 */
public final class KAILlamaForwardEngine {

    private final KAITensorExecutionRouter router;
    private final KAILlamaDecoder decoder;
    private final KAIDecodeWorkspace decodeWorkspace;

    public KAILlamaForwardEngine(KAITensorExecutionRouter router) {
        this(router, new KAIPrefillWorkspace(), new KAIDecodeWorkspace());
    }

    KAILlamaForwardEngine(
            KAITensorExecutionRouter router,
            KAIPrefillWorkspace prefillWorkspace) {
        this(router, prefillWorkspace, new KAIDecodeWorkspace());
    }

    KAILlamaForwardEngine(
            KAITensorExecutionRouter router,
            KAIPrefillWorkspace prefillWorkspace,
            KAIDecodeWorkspace decodeWorkspace) {
        this.router = Objects.requireNonNull(router, "router");
        this.decoder = new KAILlamaDecoder(
                router, Objects.requireNonNull(prefillWorkspace, "prefillWorkspace"));
        this.decodeWorkspace = Objects.requireNonNull(decodeWorkspace, "decodeWorkspace");
    }

    public Result forwardToken(
            int tokenId,
            int position,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {

        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        KAILlamaArchitectureConfig config = weights.config();
        if (tokenId < 0 || tokenId >= config.vocabSize()) {
            throw new IllegalArgumentException("token ID outside vocabulary: " + tokenId);
        }
        if (position < 0) {
            throw new IllegalArgumentException("position < 0");
        }

        long start = System.nanoTime();
        float[] embedding = weights.tokenEmbedding().row(tokenId);
        KAILlamaDecoder.Result decoded = decoder.forward(
                embedding, position, weights.decoder(), cache);

        float[] decodedOutput = decoded.outputInternal();
        float[] normalized = router.executeF32RmsNorm(
                decodedOutput, config.rmsEpsilon()).output();
        float[] normWeight = weights.outputNorm();
        for (int i = 0; i < normalized.length; i++) {
            normalized[i] *= normWeight[i];
        }
        float[] logits = weights.output().matVec(router, normalized);
        long elapsed = System.nanoTime() - start;

        return new Result(
                tokenId,
                position,
                embedding,
                decodedOutput,
                normalized,
                logits,
                cache.usedPositions(),
                decoded.selectedMode(),
                decoded.maxProbabilitySumError(),
                weights.tiedOutput(),
                elapsed);
    }


    /**
     * V6.32.0 real interactive CPU decode path with context-owned scratch.
     * The returned logits remain owned by the workspace and are valid until
     * the next token decode on this context; callers that persist them must
     * copy them (ForwardContextState does so).
     */
    ReusableResult forwardTokenReusable(
            int tokenId,
            int position,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {
        return forwardTokenReusable(tokenId, position, position, weights, cache, false);
    }

    /** V6.32.0 physical-KV/logical-RoPE split used after Qwen3-VL media prefill. */
    ReusableResult forwardTokenReusable(
            int tokenId,
            int position,
            int ropePosition,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache,
            boolean forceCpuAttention) {

        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        KAILlamaArchitectureConfig config = weights.config();
        if (tokenId < 0 || tokenId >= config.vocabSize() || position < 0 || ropePosition < 0) {
            throw new IllegalArgumentException("invalid reusable forward token/position");
        }

        int kvSize = Math.multiplyExact(config.kvHeadCount(), config.headDim());
        decodeWorkspace.ensure(
                config.embeddingSize(), Math.multiplyExact(config.headCount(), config.headDim()),
                kvSize, config.feedForwardSize(), config.vocabSize(), cache.capacity());
        decodeWorkspace.beginToken();

        long start = System.nanoTime();
        float[] embedding = decodeWorkspace.embedding();
        long cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
        weights.tokenEmbedding().rowInto(tokenId, embedding);
        KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.EMBEDDING, cpuOtherStarted);
        KAILlamaDecoder.ReusableResult decoded = decoder.forwardReusable(
                embedding, position, ropePosition, weights.decoder(), cache, decodeWorkspace, forceCpuAttention);

        // V6.32.0 advances the V6.32.0 final-boundary roadmap: try one
        // resident FINAL_RMSNORM -> output.weight -> GPU argmax chain before
        // materializing the normalized vector on the host.  Any gate rejection
        // or runtime failure falls through to the V6.32.0 stable path.
        long outputStarted = System.nanoTime();
        long boundaryStarted = KAIDecodeBoundaryMetrics.start();
        KAICudaQ4KRuntime.GpuLogitsResult gpuLogits =
                KAICudaQ4KRuntime.executeFinalBoundaryGreedy(
                        weights.output(), decoded.outputInternal(), weights.outputNormInternal(),
                        config.rmsEpsilon());
        float[] normalized = decodeWorkspace.normalized();
        if (gpuLogits == null) {
            cpuOtherStarted = KAIDecodeCpuOtherMetrics.start();
            KAIDecodeWorkspace.rmsNormWeightedInto(
                    decoded.outputInternal(), weights.outputNormInternal(),
                    config.rmsEpsilon(), normalized);
            KAIDecodeCpuOtherMetrics.record(KAIDecodeCpuOtherMetrics.Op.OUTPUT_NORM, cpuOtherStarted);
            gpuLogits = KAICudaQ4KRuntime.executeOutputGreedy(weights.output(), normalized);
        }
        KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.OUTPUT, boundaryStarted);
        float[] logits = null;
        if (gpuLogits == null) {
            logits = decodeWorkspace.logits();
            weights.output().matVecInto(
                    router, normalized, logits, decodeWorkspace.kernelProfile());
        } else {
            decodeWorkspace.kernelProfile().record(
                    weights.output().type(), weights.output().name(),
                    weights.output().rows(), weights.output().cols(),
                    System.nanoTime() - outputStarted);
        }

        return new ReusableResult(
                logits,
                gpuLogits == null ? null : gpuLogits.handle(),
                gpuLogits == null ? KAILlama.TOKEN_NULL : gpuLogits.token(),
                decoded.selectedMode(),
                decoded.maxProbabilitySumError(),
                System.nanoTime() - start,
                decodeWorkspace.snapshot());
    }

    record ReusableResult(
            float[] logitsInternal,
            KAICudaQ4KRuntime.GpuLogitsHandle gpuLogitsHandle,
            int gpuGreedyToken,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            long elapsedNanos,
            KAIDecodeWorkspace.Snapshot workspaceSnapshot) { }

    /**
     * V6.32.0 multimodal injection path. The caller supplies an already
     * projected LLM-width embedding. From this point onward it follows the
     * exact same decoder/final-boundary path as token embeddings. CPU remains
     * the authority for producing the multimodal embedding itself.
     */
    ReusableResult forwardEmbeddingReusable(
            float[] inputEmbedding,
            int position,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {
        return forwardEmbeddingReusable(inputEmbedding, position, position, weights, cache, false);
    }

    /** V6.32.0 physical-KV/logical-RoPE split for precomputed embeddings. */
    ReusableResult forwardEmbeddingReusable(
            float[] inputEmbedding,
            int position,
            int ropePosition,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache,
            boolean forceCpuAttention) {

        Objects.requireNonNull(inputEmbedding, "inputEmbedding");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        KAILlamaArchitectureConfig config = weights.config();
        if (position < 0 || ropePosition < 0 || inputEmbedding.length != config.embeddingSize()) {
            throw new IllegalArgumentException("invalid multimodal embedding/position");
        }

        int kvSize = Math.multiplyExact(config.kvHeadCount(), config.headDim());
        decodeWorkspace.ensure(
                config.embeddingSize(), Math.multiplyExact(config.headCount(), config.headDim()),
                kvSize, config.feedForwardSize(), config.vocabSize(), cache.capacity());
        decodeWorkspace.beginToken();

        long start = System.nanoTime();
        float[] embedding = decodeWorkspace.embedding();
        System.arraycopy(inputEmbedding, 0, embedding, 0, embedding.length);
        KAILlamaDecoder.ReusableResult decoded = decoder.forwardReusable(
                embedding, position, ropePosition, weights.decoder(), cache, decodeWorkspace, forceCpuAttention);

        long outputStarted = System.nanoTime();
        long boundaryStarted = KAIDecodeBoundaryMetrics.start();
        KAICudaQ4KRuntime.GpuLogitsResult gpuLogits =
                KAICudaQ4KRuntime.executeFinalBoundaryGreedy(
                        weights.output(), decoded.outputInternal(), weights.outputNormInternal(),
                        config.rmsEpsilon());
        float[] normalized = decodeWorkspace.normalized();
        if (gpuLogits == null) {
            KAIDecodeWorkspace.rmsNormWeightedInto(
                    decoded.outputInternal(), weights.outputNormInternal(),
                    config.rmsEpsilon(), normalized);
            gpuLogits = KAICudaQ4KRuntime.executeOutputGreedy(weights.output(), normalized);
        }
        KAIDecodeBoundaryMetrics.record(KAIDecodeBoundaryMetrics.Phase.OUTPUT, boundaryStarted);
        float[] logits = null;
        if (gpuLogits == null) {
            logits = decodeWorkspace.logits();
            weights.output().matVecInto(
                    router, normalized, logits, decodeWorkspace.kernelProfile());
        } else {
            decodeWorkspace.kernelProfile().record(
                    weights.output().type(), weights.output().name(),
                    weights.output().rows(), weights.output().cols(),
                    System.nanoTime() - outputStarted);
        }
        return new ReusableResult(
                logits, gpuLogits == null ? null : gpuLogits.handle(),
                gpuLogits == null ? KAILlama.TOKEN_NULL : gpuLogits.token(),
                decoded.selectedMode(), decoded.maxProbabilitySumError(),
                System.nanoTime() - start, decodeWorkspace.snapshot());
    }


    /**
     * V6.32.0 measured batched causal prefill. All prompt embeddings cross each layer
     * together; only positions requested by logitsMask execute final output
     * projection (normally the last prompt token).
     */
    public BatchResult forwardBatch(
            int[] tokenIds,
            int startPosition,
            boolean[] logitsMask,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {

        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(logitsMask, "logitsMask");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        if (tokenIds.length == 0 || logitsMask.length != tokenIds.length
                || startPosition < 0) {
            throw new IllegalArgumentException("invalid forward prefill batch");
        }
        KAILlamaArchitectureConfig config = weights.config();
        float[][] embeddings = new float[tokenIds.length][];
        int requested = 0;
        for (int i = 0; i < tokenIds.length; i++) {
            int tokenId = tokenIds[i];
            if (tokenId < 0 || tokenId >= config.vocabSize()) {
                throw new IllegalArgumentException("token ID outside vocabulary: " + tokenId);
            }
            embeddings[i] = weights.tokenEmbedding().row(tokenId);
            if (logitsMask[i]) requested++;
        }
        if (requested == 0) {
            throw new IllegalArgumentException("prefill batch did not request logits");
        }

        long start = System.nanoTime();
        KAILlamaDecoder.BatchResult decoded = decoder.forwardBatch(
                embeddings, startPosition, weights.decoder(), cache);
        float[][] decodedRows = decoded.outputsInternal();
        int[] requestedIndexes = new int[requested];
        int out = 0;
        for (int i = 0; i < tokenIds.length; i++) if (logitsMask[i]) requestedIndexes[out++] = i;

        KAICudaQ4KRuntime.GpuLogitsResult gpuLogits = null;
        if (requested == 1) {
            // V6.32.0: the final prompt row may use the same resident
            // RMSNorm->output->argmax boundary as productive decode.
            KAICudaLateWarmupCoordinator.awaitBeforeFinalOutput();
            int idx = requestedIndexes[0];
            gpuLogits = KAICudaQ4KRuntime.executeFinalBoundaryGreedyResident(
                    weights.output(), idx, decodedRows[idx], weights.outputNormInternal(),
                    config.rmsEpsilon());
            if (gpuLogits == null) {
                gpuLogits = KAICudaQ4KRuntime.executeFinalBoundaryGreedy(
                        weights.output(), decodedRows[idx], weights.outputNormInternal(),
                        config.rmsEpsilon());
            }
        }

        float[][] logits;
        if (gpuLogits != null) {
            logits = new float[0][];
        } else {
            float[][] normalized = new float[requested][];
            float[] normWeight = weights.outputNorm();
            for (int i = 0; i < requested; i++) {
                float[] row = router.executeF32RmsNorm(
                        decodedRows[requestedIndexes[i]], config.rmsEpsilon()).output();
                for (int d = 0; d < row.length; d++) row[d] *= normWeight[d];
                normalized[i] = row;
            }
            if (requested == 1) gpuLogits = KAICudaQ4KRuntime.executeOutputGreedy(weights.output(), normalized[0]);
            if (gpuLogits != null) logits = new float[0][];
            else logits = weights.output().matBatch(router, normalized);
        }
        long elapsed = System.nanoTime() - start;
        KAICudaQ4KRuntime.finishPrefillResidentChain();

        return new BatchResult(
                tokenIds.clone(), startPosition, decodedRows, logits,
                requestedIndexes, gpuLogits == null ? null : gpuLogits.handle(),
                gpuLogits == null ? KAILlama.TOKEN_NULL : gpuLogits.token(),
                cache.usedPositions(), decoded.selectedMode(),
                decoded.maxProbabilitySumError(), decoded.prefillMetrics(),
                weights.tiedOutput(), elapsed);
    }

    /**
     * V6.54.0 embedding path: run causal prefill and return final-normalized
     * hidden states without executing output.weight/logits. This is the
     * primitive used by KAI text embeddings; it deliberately reuses the same
     * decoder weights/KV semantics as productive LLAMA inference while avoiding
     * a vocabulary-sized projection that is irrelevant to retrieval.
     */
    public HiddenBatchResult forwardHiddenBatch(
            int[] tokenIds,
            int startPosition,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {

        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        if (tokenIds.length == 0 || startPosition < 0) {
            throw new IllegalArgumentException("invalid hidden-state prefill batch");
        }
        KAILlamaArchitectureConfig config = weights.config();
        float[][] embeddings = new float[tokenIds.length][];
        for (int i = 0; i < tokenIds.length; i++) {
            int tokenId = tokenIds[i];
            if (tokenId < 0 || tokenId >= config.vocabSize()) {
                throw new IllegalArgumentException("token ID outside vocabulary: " + tokenId);
            }
            embeddings[i] = weights.tokenEmbedding().row(tokenId);
        }

        long start = System.nanoTime();
        KAILlamaDecoder.BatchResult decoded = decoder.forwardBatch(
                embeddings, startPosition, weights.decoder(), cache);
        float[][] decodedRows = decoded.outputsInternal();
        float[][] normalized = new float[decodedRows.length][];
        float[] normWeight = weights.outputNorm();
        for (int i = 0; i < decodedRows.length; i++) {
            float[] row = router.executeF32RmsNorm(
                    decodedRows[i], config.rmsEpsilon()).output();
            for (int d = 0; d < row.length; d++) row[d] *= normWeight[d];
            normalized[i] = row;
        }
        KAICudaQ4KRuntime.finishPrefillResidentChain();
        return new HiddenBatchResult(tokenIds.clone(), startPosition, normalized,
                cache.usedPositions(), decoded.selectedMode(),
                decoded.maxProbabilitySumError(), decoded.prefillMetrics(),
                System.nanoTime() - start);
    }

    public record HiddenBatchResult(
            int[] tokenIds,
            int startPosition,
            float[][] normalizedHiddenStates,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            KAIPrefillMetrics prefillMetrics,
            long elapsedNanos) {
        public HiddenBatchResult {
            Objects.requireNonNull(tokenIds, "tokenIds");
            Objects.requireNonNull(normalizedHiddenStates, "normalizedHiddenStates");
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(prefillMetrics, "prefillMetrics");
            if (tokenIds.length == 0 || normalizedHiddenStates.length != tokenIds.length
                    || startPosition < 0 || cachePositions != startPosition + tokenIds.length
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid Llama hidden-state result");
            }
            tokenIds = tokenIds.clone();
            normalizedHiddenStates = clone2d(normalizedHiddenStates);
        }
        @Override public int[] tokenIds() { return tokenIds.clone(); }
        @Override public float[][] normalizedHiddenStates() { return clone2d(normalizedHiddenStates); }
        float[][] normalizedHiddenStatesInternal() { return normalizedHiddenStates; }

        private static float[][] clone2d(float[][] source) {
            float[][] copy = new float[source.length][];
            for (int i = 0; i < source.length; i++) copy[i] = source[i].clone();
            return copy;
        }
    }

    /** V6.32.0 batched precomputed-embedding prefill for multimodal input. */
    public BatchResult forwardBatchEmbeddings(
            float[][] embeddings,
            int startPosition,
            boolean[] logitsMask,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache) {
        return forwardBatchEmbeddings(embeddings, startPosition, logitsMask, weights, cache, null);
    }

    /** V6.32.0 precomputed embeddings with optional Qwen3-VL [t,x,y,z] positions. */
    public BatchResult forwardBatchEmbeddings(
            float[][] embeddings,
            int startPosition,
            boolean[] logitsMask,
            KAILlamaForwardWeights weights,
            KAILlamaDecoderKVCache cache,
            int[][] mropePositions) {

        Objects.requireNonNull(embeddings, "embeddings");
        Objects.requireNonNull(logitsMask, "logitsMask");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(cache, "cache");
        if (embeddings.length == 0 || logitsMask.length != embeddings.length || startPosition < 0) {
            throw new IllegalArgumentException("invalid embedding prefill batch");
        }
        KAILlamaArchitectureConfig config = weights.config();
        float[][] input = new float[embeddings.length][];
        int requested = 0;
        int firstWidth = embeddings[0] == null ? -1 : embeddings[0].length;
        boolean deepstackInput = config.deepstackLayers() > 0 && firstWidth == config.multimodalInputWidth();
        int acceptedWidth = deepstackInput ? config.multimodalInputWidth() : config.embeddingSize();
        for (int i = 0; i < embeddings.length; i++) {
            if (embeddings[i] == null || embeddings[i].length != acceptedWidth) {
                throw new IllegalArgumentException("embedding width mismatch at index " + i
                        + ": actual=" + (embeddings[i] == null ? -1 : embeddings[i].length)
                        + " accepted=" + acceptedWidth);
            }
            input[i] = embeddings[i].clone();
            if (logitsMask[i]) requested++;
        }
        if (requested == 0) throw new IllegalArgumentException("embedding prefill did not request logits");

        long start = System.nanoTime();
        if (mropePositions != null && !config.usesInputMrope()) {
            throw new IllegalArgumentException("custom M-RoPE positions supplied to non-M-RoPE architecture "
                    + config.architecture());
        }
        KAILlamaDecoder.BatchResult decoded = decoder.forwardBatch(
                input, startPosition, weights.decoder(), cache,
                deepstackInput ? config.deepstackLayers() : 0,
                mropePositions, mropePositions == null ? null : config.ropeDimensionSections());
        float[][] decodedRows = decoded.outputsInternal();
        int[] requestedIndexes = new int[requested];
        int out = 0;
        for (int i = 0; i < embeddings.length; i++) if (logitsMask[i]) requestedIndexes[out++] = i;

        KAICudaQ4KRuntime.GpuLogitsResult gpuLogits = null;
        if (requested == 1) {
            KAICudaLateWarmupCoordinator.awaitBeforeFinalOutput();
            int idx = requestedIndexes[0];
            gpuLogits = KAICudaQ4KRuntime.executeFinalBoundaryGreedyResident(
                    weights.output(), idx, decodedRows[idx], weights.outputNormInternal(),
                    config.rmsEpsilon());
            if (gpuLogits == null) {
                gpuLogits = KAICudaQ4KRuntime.executeFinalBoundaryGreedy(
                        weights.output(), decodedRows[idx], weights.outputNormInternal(),
                        config.rmsEpsilon());
            }
        }

        float[][] logits;
        if (gpuLogits != null) {
            logits = new float[0][];
        } else {
            float[][] normalized = new float[requested][];
            float[] normWeight = weights.outputNorm();
            for (int i = 0; i < requested; i++) {
                float[] row = router.executeF32RmsNorm(
                        decodedRows[requestedIndexes[i]], config.rmsEpsilon()).output();
                for (int d = 0; d < row.length; d++) row[d] *= normWeight[d];
                normalized[i] = row;
            }
            if (requested == 1) gpuLogits = KAICudaQ4KRuntime.executeOutputGreedy(weights.output(), normalized[0]);
            if (gpuLogits != null) logits = new float[0][];
            else logits = weights.output().matBatch(router, normalized);
        }
        int[] syntheticIds = new int[embeddings.length];
        java.util.Arrays.fill(syntheticIds, KAILlama.TOKEN_NULL);
        KAICudaQ4KRuntime.finishPrefillResidentChain();
        return new BatchResult(
                syntheticIds, startPosition, decodedRows, logits, requestedIndexes,
                gpuLogits == null ? null : gpuLogits.handle(),
                gpuLogits == null ? KAILlama.TOKEN_NULL : gpuLogits.token(),
                cache.usedPositions(), decoded.selectedMode(), decoded.maxProbabilitySumError(),
                decoded.prefillMetrics(), weights.tiedOutput(), System.nanoTime() - start);
    }

    public record BatchResult(
            int[] tokenIds,
            int startPosition,
            float[][] decoderOutputs,
            float[][] logits,
            int[] logitsTokenIndexes,
            KAICudaQ4KRuntime.GpuLogitsHandle gpuLogitsHandle,
            int gpuGreedyToken,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            KAIPrefillMetrics prefillMetrics,
            boolean tiedOutput,
            long elapsedNanos) {
        public BatchResult {
            Objects.requireNonNull(tokenIds, "tokenIds");
            Objects.requireNonNull(decoderOutputs, "decoderOutputs");
            Objects.requireNonNull(logits, "logits");
            Objects.requireNonNull(logitsTokenIndexes, "logitsTokenIndexes");
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(prefillMetrics, "prefillMetrics");
            boolean gpuResidentLogits = gpuLogitsHandle != null;
            boolean logitsShapeOk = gpuResidentLogits
                    ? logits.length == 0 && logitsTokenIndexes.length == 1
                            && gpuGreedyToken >= 0
                    : logits.length > 0 && logits.length == logitsTokenIndexes.length;
            if (tokenIds.length == 0 || decoderOutputs.length != tokenIds.length
                    || !logitsShapeOk
                    || startPosition < 0 || cachePositions != startPosition + tokenIds.length
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid Llama prefill result");
            }
            tokenIds = tokenIds.clone();
            decoderOutputs = clone2d(decoderOutputs);
            logits = clone2d(logits);
            logitsTokenIndexes = logitsTokenIndexes.clone();
        }
        @Override public int[] tokenIds() { return tokenIds.clone(); }
        @Override public float[][] decoderOutputs() { return clone2d(decoderOutputs); }
        @Override public float[][] logits() {
            if (gpuLogitsHandle != null) {
                return new float[][] { KAICudaQ4KRuntime.materializeGpuLogits(gpuLogitsHandle) };
            }
            return clone2d(logits);
        }
        @Override public int[] logitsTokenIndexes() { return logitsTokenIndexes.clone(); }
        float[][] decoderOutputsInternal() { return decoderOutputs; }
        float[][] logitsInternal() {
            if (gpuLogitsHandle != null) {
                return new float[][] { KAICudaQ4KRuntime.materializeGpuLogits(gpuLogitsHandle) };
            }
            return logits;
        }

        private static float[][] clone2d(float[][] source) {
            float[][] copy = new float[source.length][];
            for (int i = 0; i < source.length; i++) copy[i] = source[i].clone();
            return copy;
        }
    }

    public record Result(
            int tokenId,
            int position,
            float[] embedding,
            float[] decoderOutput,
            float[] normalizedOutput,
            float[] logits,
            int cachePositions,
            KAITensorExecutionMode selectedMode,
            double maxProbabilitySumError,
            boolean tiedOutput,
            long elapsedNanos) {

        public Result {
            Objects.requireNonNull(embedding, "embedding");
            Objects.requireNonNull(decoderOutput, "decoderOutput");
            Objects.requireNonNull(normalizedOutput, "normalizedOutput");
            Objects.requireNonNull(logits, "logits");
            Objects.requireNonNull(selectedMode, "selectedMode");
            if (tokenId < 0 || position < 0 || cachePositions != position + 1
                    || embedding.length == 0 || decoderOutput.length != embedding.length
                    || normalizedOutput.length != embedding.length || logits.length == 0
                    || !Double.isFinite(maxProbabilitySumError)
                    || maxProbabilitySumError < 0.0 || elapsedNanos < 0L) {
                throw new IllegalArgumentException("invalid Llama forward result");
            }
            embedding = embedding.clone();
            decoderOutput = decoderOutput.clone();
            normalizedOutput = normalizedOutput.clone();
            logits = logits.clone();
        }
        @Override public float[] embedding() { return embedding.clone(); }
        @Override public float[] decoderOutput() { return decoderOutput.clone(); }
        @Override public float[] normalizedOutput() { return normalizedOutput.clone(); }
        @Override public float[] logits() { return logits.clone(); }
        float[] logitsInternal() { return logits; }
    }
}
