package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Certificación V6.32.0 del wiring GGUF -> forward Llama completo.
 *
 * Usa un backing KAIGGUFModelData real en memoria con metadata, descriptores
 * y bytes F32. La referencia usa los pesos fuente directos, mientras la ruta
 * bajo prueba vuelve a reconstruirlos exclusivamente desde KAILlamaModel.
 */
public final class KAILlamaForwardProbe {

    private static final float TOLERANCE = 1.0e-5f;
    private final PhoenixGpuCompute compute;

    public KAILlamaForwardProbe(PhoenixGpuCompute compute) {
        this.compute = Objects.requireNonNull(compute, "compute");
    }

    public Result certify() {
        long start = System.nanoTime();
        Run explicit = runFixture(false);
        Run tied = runFixture(true);
        long elapsed = System.nanoTime() - start;

        boolean certified = explicit.certified && tied.certified
                && explicit.prefillBatchCertified && tied.prefillBatchCertified
                && !explicit.tiedOutput && tied.tiedOutput;
        int mismatches = explicit.mismatchCount + tied.mismatchCount;
        float maxError = Math.max(explicit.maxAbsError, tied.maxAbsError);
        float embeddingError = Math.max(explicit.embeddingMaxAbsError, tied.embeddingMaxAbsError);
        double attentionError = Math.max(explicit.attentionProbabilitySumError,
                tied.attentionProbabilitySumError);

        return new Result(
                certified,
                explicit.selectedMode,
                explicit.layerCount,
                explicit.positions,
                explicit.embeddingSize,
                explicit.headCount,
                explicit.kvHeadCount,
                explicit.ffnSize,
                explicit.vocabSize,
                explicit.cachePositions,
                explicit.configMapped,
                explicit.tiedOutput,
                tied.tiedOutput,
                mismatches,
                maxError,
                embeddingError,
                attentionError,
                explicit.logitsChecksum,
                tied.logitsChecksum,
                explicit.prefillBatchCertified && tied.prefillBatchCertified,
                Math.max(explicit.prefillBatchMaxAbsError, tied.prefillBatchMaxAbsError),
                elapsed,
                certified
                        ? "GGUF Llama wiring certified: token embedding -> N-layer decoder -> final RMSNorm -> logits; explicit and tied output projections"
                        : "GGUF forward wiring mismatch");
    }

    private Run runFixture(boolean tiedOutput) {
        final int nLayer = 2;
        final int nPositions = 3;
        final int nEmbd = 32;
        final int nHead = 4;
        final int nHeadKv = 2;
        final int nFfn = 64;
        final int vocab = 17;
        final int ropeDims = 8;
        final float epsilon = 1.0e-5f;
        final float freqBase = 10000.0f;

        Fixture fixture = fixture(tiedOutput, nLayer, nEmbd, nHead, nHeadKv,
                nFfn, vocab, ropeDims, epsilon, freqBase);
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        KAILlamaForwardWeights actualWeights = KAILlamaForwardWeights.fromModel(fixture.model);
        KAILlamaForwardEngine engine = new KAILlamaForwardEngine(router);
        KAILlamaDecoderKVCache actualCache = KAILlamaDecoderKVCache.forWeights(
                actualWeights.decoder(), nPositions + 1);

        KAILlamaDecoder referenceDecoder = new KAILlamaDecoder(router);
        KAILlamaDecoderKVCache referenceCache = KAILlamaDecoderKVCache.forWeights(
                fixture.directDecoder, nPositions + 1);

        int[] tokens = {3, 11, 5};
        int mismatchCount = 0;
        float maxAbsError = 0.0f;
        float embeddingMaxAbsError = 0.0f;
        double attentionError = 0.0;
        double checksum = 0.0;
        KAITensorExecutionMode selectedMode = null;
        float[][] sequentialDecoderOutputs = new float[nPositions][];
        float[] sequentialLastLogits = null;

        for (int position = 0; position < nPositions; position++) {
            int token = tokens[position];
            KAILlamaForwardEngine.Result actual = engine.forwardToken(
                    token, position, actualWeights, actualCache);

            float[] expectedEmbedding = row(fixture.tokenEmbedding, token, nEmbd);
            KAILlamaDecoder.Result referenceDecoded = referenceDecoder.forward(
                    expectedEmbedding, position, fixture.directDecoder, referenceCache);
            float[] expectedNorm = weightedRmsNorm(
                    referenceDecoded.output(), fixture.outputNorm, epsilon);
            float[] outputMatrix = tiedOutput ? fixture.tokenEmbedding : fixture.outputWeight;
            float[] expectedLogits = matVec(outputMatrix, vocab, nEmbd, expectedNorm);

            ErrorStats embErr = compare(actual.embedding(), expectedEmbedding);
            ErrorStats decErr = compare(actual.decoderOutput(), referenceDecoded.output());
            ErrorStats normErr = compare(actual.normalizedOutput(), expectedNorm);
            ErrorStats logitsErr = compare(actual.logits(), expectedLogits);

            embeddingMaxAbsError = Math.max(embeddingMaxAbsError, embErr.maxAbsError);
            maxAbsError = Math.max(maxAbsError,
                    Math.max(Math.max(decErr.maxAbsError, normErr.maxAbsError), logitsErr.maxAbsError));
            mismatchCount += embErr.mismatchCount + decErr.mismatchCount
                    + normErr.mismatchCount + logitsErr.mismatchCount;
            attentionError = Math.max(attentionError, actual.maxProbabilitySumError());
            selectedMode = actual.selectedMode();
            sequentialDecoderOutputs[position] = actual.decoderOutput();
            if (position == nPositions - 1) {
                sequentialLastLogits = actual.logits();
                checksum = checksum(sequentialLastLogits);
            }
        }

        // V6.32.0: compare the measured layer-major batched prefill against the
        // already-certified sequential token path using identical weights.
        KAILlamaDecoderKVCache batchCache = KAILlamaDecoderKVCache.forWeights(
                actualWeights.decoder(), nPositions + 1);
        boolean[] logitsMask = new boolean[nPositions];
        logitsMask[nPositions - 1] = true;
        KAILlamaForwardEngine.BatchResult batchResult = engine.forwardBatch(
                tokens, 0, logitsMask, actualWeights, batchCache);
        float batchPrefillMaxAbsError = 0.0f;
        int batchPrefillMismatches = 0;
        float[][] batchDecoder = batchResult.decoderOutputs();
        for (int i = 0; i < nPositions; i++) {
            ErrorStats e = compare(batchDecoder[i], sequentialDecoderOutputs[i]);
            batchPrefillMismatches += e.mismatchCount;
            batchPrefillMaxAbsError = Math.max(batchPrefillMaxAbsError, e.maxAbsError);
        }
        ErrorStats batchLogitsError = compare(
                batchResult.logits()[0], sequentialLastLogits);
        batchPrefillMismatches += batchLogitsError.mismatchCount;
        batchPrefillMaxAbsError = Math.max(
                batchPrefillMaxAbsError, batchLogitsError.maxAbsError);
        KAIPrefillMetrics prefillMetrics = batchResult.prefillMetrics();
        long expectedBatchProjections = (long) nLayer * 7L;
        boolean prefillBatchCertified = batchPrefillMismatches == 0
                && batchPrefillMaxAbsError <= TOLERANCE
                && batchCache.usedPositions() == nPositions
                && prefillMetrics.usedPhysicalBatch()
                && prefillMetrics.projections() == expectedBatchProjections
                && prefillMetrics.f32Projections() == expectedBatchProjections
                && prefillMetrics.packedProjections() == 0
                && prefillMetrics.fallbackProjections() == 0
                && prefillMetrics.vectors() == expectedBatchProjections * nPositions;
        mismatchCount += batchPrefillMismatches;
        maxAbsError = Math.max(maxAbsError, batchPrefillMaxAbsError);
        attentionError = Math.max(attentionError, batchResult.maxProbabilitySumError());

        KAILlamaArchitectureConfig c = actualWeights.config();
        boolean configMapped = "llama".equals(c.architecture())
                && c.layerCount() == nLayer
                && c.embeddingSize() == nEmbd
                && c.headCount() == nHead
                && c.kvHeadCount() == nHeadKv
                && c.feedForwardSize() == nFfn
                && c.vocabSize() == vocab
                && c.ropeDims() == ropeDims
                && Math.abs(c.rmsEpsilon() - epsilon) <= 1e-12f
                && Math.abs(c.ropeFreqBase() - freqBase) <= 1e-6f;

        boolean certified = configMapped
                && actualWeights.tiedOutput() == tiedOutput
                && mismatchCount == 0
                && maxAbsError <= TOLERANCE
                && embeddingMaxAbsError <= TOLERANCE
                && attentionError <= 1.0e-6
                && actualCache.usedPositions() == nPositions
                && referenceCache.usedPositions() == nPositions
                && prefillBatchCertified;

        fixture.model.close();

        return new Run(certified, selectedMode, nLayer, nPositions, nEmbd,
                nHead, nHeadKv, nFfn, vocab, actualCache.usedPositions(),
                configMapped, tiedOutput, mismatchCount, maxAbsError,
                embeddingMaxAbsError, attentionError, checksum,
                prefillBatchCertified, batchPrefillMaxAbsError);
    }

    private static Fixture fixture(
            boolean tiedOutput,
            int nLayer,
            int nEmbd,
            int nHead,
            int nHeadKv,
            int nFfn,
            int vocab,
            int ropeDims,
            float epsilon,
            float freqBase) {

        TensorImage image = new TensorImage();
        float[] tokenEmbedding = matrix(vocab, nEmbd, 0.055f, 0.13f);
        float[] outputNorm = vector(nEmbd, 1.0f, 0.025f, 0.37f);
        float[] outputWeight = tiedOutput
                ? tokenEmbedding
                : matrix(vocab, nEmbd, 0.047f, 0.71f);

        image.add("token_embd.weight", new long[]{nEmbd, vocab}, -1, tokenEmbedding);
        image.add("output_norm.weight", new long[]{nEmbd}, -1, outputNorm);
        if (!tiedOutput) {
            image.add("output.weight", new long[]{nEmbd, vocab}, -1, outputWeight);
        }

        int headDim = nEmbd / nHead;
        int qSize = nHead * headDim;
        int kvSize = nHeadKv * headDim;
        ArrayList<KAILlamaTransformerBlockWeights> directLayers = new ArrayList<>();

        for (int layer = 0; layer < nLayer; layer++) {
            float phase = 0.21f + layer * 0.53f;
            float[] attnNorm = vector(nEmbd, 1.0f, 0.021f, phase);
            float[] ffnNorm = vector(nEmbd, 0.97f, 0.027f, phase + 0.11f);
            float[] wq = matrix(qSize, nEmbd, 0.050f, phase + 0.17f);
            float[] wk = matrix(kvSize, nEmbd, 0.045f, phase + 0.23f);
            float[] wv = matrix(kvSize, nEmbd, 0.057f, phase + 0.31f);
            float[] wo = matrix(nEmbd, qSize, 0.041f, phase + 0.43f);
            float[] gate = matrix(nFfn, nEmbd, 0.048f, phase + 0.59f);
            float[] up = matrix(nFfn, nEmbd, 0.044f, phase + 0.67f);
            float[] down = matrix(nEmbd, nFfn, 0.035f, phase + 0.79f);
            String p = "blk." + layer + ".";

            image.add(p + "attn_norm.weight", new long[]{nEmbd}, layer, attnNorm);
            image.add(p + "attn_q.weight", new long[]{nEmbd, qSize}, layer, wq);
            image.add(p + "attn_k.weight", new long[]{nEmbd, kvSize}, layer, wk);
            image.add(p + "attn_v.weight", new long[]{nEmbd, kvSize}, layer, wv);
            image.add(p + "attn_output.weight", new long[]{qSize, nEmbd}, layer, wo);
            image.add(p + "ffn_norm.weight", new long[]{nEmbd}, layer, ffnNorm);
            image.add(p + "ffn_gate.weight", new long[]{nEmbd, nFfn}, layer, gate);
            image.add(p + "ffn_up.weight", new long[]{nEmbd, nFfn}, layer, up);
            image.add(p + "ffn_down.weight", new long[]{nFfn, nEmbd}, layer, down);

            directLayers.add(new KAILlamaTransformerBlockWeights(
                    layer, nEmbd, nHead, nHeadKv, ropeDims, epsilon, freqBase,
                    attnNorm,
                    KAILlamaWeightMatrix.f32(p + "attn_q.weight", qSize, nEmbd, wq),
                    KAILlamaWeightMatrix.f32(p + "attn_k.weight", kvSize, nEmbd, wk),
                    KAILlamaWeightMatrix.f32(p + "attn_v.weight", kvSize, nEmbd, wv),
                    KAILlamaWeightMatrix.f32(p + "attn_output.weight", nEmbd, qSize, wo),
                    ffnNorm,
                    KAILlamaWeightMatrix.f32(p + "ffn_gate.weight", nFfn, nEmbd, gate),
                    KAILlamaWeightMatrix.f32(p + "ffn_up.weight", nFfn, nEmbd, up),
                    KAILlamaWeightMatrix.f32(p + "ffn_down.weight", nEmbd, nFfn, down)));
        }

        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("general.architecture", "llama");
        metadata.put("general.name", "KAI V6.18 synthetic Llama");
        metadata.put("llama.block_count", nLayer);
        metadata.put("llama.embedding_length", nEmbd);
        metadata.put("llama.context_length", 128);
        metadata.put("llama.feed_forward_length", nFfn);
        metadata.put("llama.attention.head_count", nHead);
        metadata.put("llama.attention.head_count_kv", nHeadKv);
        metadata.put("llama.rope.dimension_count", ropeDims);
        metadata.put("llama.attention.layer_norm_rms_epsilon", epsilon);
        metadata.put("llama.rope.freq_base", freqBase);

        ImageBuilt built = image.build();
        KAIGGUFModelData data = new KAIGGUFModelData(
                Path.of("KAI-V6.18-synthetic.gguf"), KAILlamaLoadMode.RAM,
                3, 0L, 32, "llama", "KAI V6.18 synthetic Llama",
                nLayer, nEmbd, 128, built.storage.capacity(), metadata,
                built.tensors, built.storage);

        String[] tokens = new String[vocab];
        for (int i = 0; i < vocab; i++) tokens[i] = "tok" + i;
        KAILlamaVocab v = new KAILlamaVocab(
                KAILlamaVocabType.SPM, "llama", tokens, null, null,
                -1, -1, -1, -1, -1, -1, -1, -1, -1,
                false, false, Map.of());
        KAITensorStore store = data.createTensorStore();
        KAILlamaModel model = new KAILlamaModel(
                618L, Path.of("KAI-V6.18-synthetic.gguf"), "llama",
                "KAI V6.18 synthetic Llama", metadata, v, nLayer, nEmbd,
                128, built.tensors.size(), built.storage.capacity(),
                KAILlamaBackend.CUDA_CPU, store, data);

        return new Fixture(model, new KAILlamaDecoderWeights(directLayers),
                tokenEmbedding, outputNorm, outputWeight);
    }

    private static float[] weightedRmsNorm(float[] input, float[] weight, float epsilon) {
        double sum = 0.0;
        for (float v : input) sum += (double) v * v;
        double inv = 1.0 / Math.sqrt(sum / input.length + epsilon);
        float[] out = new float[input.length];
        for (int i = 0; i < out.length; i++) out[i] = (float) (input[i] * inv) * weight[i];
        return out;
    }

    private static float[] matVec(float[] matrix, int rows, int cols, float[] x) {
        float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            double sum = 0.0;
            int base = r * cols;
            for (int c = 0; c < cols; c++) sum += (double) matrix[base + c] * x[c];
            out[r] = (float) sum;
        }
        return out;
    }

    private static float[] row(float[] matrix, int row, int cols) {
        return Arrays.copyOfRange(matrix, row * cols, row * cols + cols);
    }

    private static ErrorStats compare(float[] actual, float[] expected) {
        if (actual.length != expected.length) return new ErrorStats(1, Float.POSITIVE_INFINITY);
        int mismatches = 0;
        float max = 0.0f;
        for (int i = 0; i < actual.length; i++) {
            float e = Math.abs(actual[i] - expected[i]);
            max = Math.max(max, e);
            if (!Float.isFinite(actual[i]) || e > TOLERANCE) mismatches++;
        }
        return new ErrorStats(mismatches, max);
    }

    private static float[] vector(int n, float bias, float scale, float phase) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = bias + scale * (float) (Math.sin(i * 0.31 + phase) + 0.35 * Math.cos(i * 0.17 + phase));
        }
        return out;
    }

    private static float[] matrix(int rows, int cols, float scale, float phase) {
        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                out[r * cols + c] = scale * (float) (
                        Math.sin((r + 1) * 0.19 + (c + 1) * 0.13 + phase)
                        + 0.42 * Math.cos((r + 1) * 0.07 - (c + 1) * 0.11 + phase));
            }
        }
        return out;
    }

    private static double checksum(float[] values) {
        double sum = 0.0;
        for (int i = 0; i < values.length; i++) sum += values[i] * (i + 1.0);
        return sum;
    }

    private static int align32(int value) { return (value + 31) & ~31; }

    private static final class TensorImage {
        private final List<Spec> specs = new ArrayList<>();
        void add(String name, long[] shape, int layer, float[] values) {
            specs.add(new Spec(name, shape.clone(), layer, values.clone()));
        }
        ImageBuilt build() {
            int offset = 0;
            ArrayList<Integer> offsets = new ArrayList<>();
            for (Spec s : specs) {
                offset = align32(offset);
                offsets.add(offset);
                offset = Math.addExact(offset, Math.multiplyExact(s.values.length, Float.BYTES));
            }
            ByteBuffer storage = ByteBuffer.allocate(align32(offset)).order(ByteOrder.LITTLE_ENDIAN);
            ArrayList<KAIGGUFTensor> tensors = new ArrayList<>();
            for (int i = 0; i < specs.size(); i++) {
                Spec s = specs.get(i);
                int off = offsets.get(i);
                storage.position(off);
                for (float v : s.values) storage.putFloat(v);
                tensors.add(new KAIGGUFTensor(
                        s.name, KAITensorType.F32, s.shape,
                        (long) s.values.length * Float.BYTES, off, s.layer, KAITensorLocation.RAM));
            }
            storage.clear();
            return new ImageBuilt(tensors, storage);
        }
    }

    private record Spec(String name, long[] shape, int layer, float[] values) {}
    private record ImageBuilt(List<KAIGGUFTensor> tensors, ByteBuffer storage) {}
    private record Fixture(KAILlamaModel model, KAILlamaDecoderWeights directDecoder,
                           float[] tokenEmbedding, float[] outputNorm, float[] outputWeight) {}
    private record ErrorStats(int mismatchCount, float maxAbsError) {}
    private record Run(boolean certified, KAITensorExecutionMode selectedMode,
                       int layerCount, int positions, int embeddingSize,
                       int headCount, int kvHeadCount, int ffnSize, int vocabSize,
                       int cachePositions, boolean configMapped, boolean tiedOutput,
                       int mismatchCount, float maxAbsError, float embeddingMaxAbsError,
                       double attentionProbabilitySumError, double logitsChecksum,
                       boolean prefillBatchCertified, float prefillBatchMaxAbsError) {}

    public record Result(
            boolean certified,
            KAITensorExecutionMode selectedMode,
            int layerCount,
            int executedPositions,
            int embeddingSize,
            int headCount,
            int kvHeadCount,
            int ffnSize,
            int vocabSize,
            int cachePositions,
            boolean architectureConfigMapped,
            boolean explicitOutputTied,
            boolean tiedOutputFallbackCertified,
            int mismatchCount,
            float maxAbsError,
            float embeddingMaxAbsError,
            double attentionProbabilitySumError,
            double explicitLogitsChecksum,
            double tiedLogitsChecksum,
            boolean prefillBatchCertified,
            float prefillBatchMaxAbsError,
            long elapsedNanos,
            String detail) {
        public Result {
            Objects.requireNonNull(selectedMode, "selectedMode");
            Objects.requireNonNull(detail, "detail");
        }
    }
}
