package cl.mc3d.kai.llama;

/**
 * V6.54.21 - Move the first Q4_K grouped-prefill numerical certification to
 * the preload worker. Uses real model matrices and deterministic nonzero
 * activations. No output or KV cache belonging to a user prompt is modified.
 * A failed or unsupported gate stays on the existing CPU / per-projection path.
 */
public final class KAICudaPrefillPrecertifier {
    private KAICudaPrefillPrecertifier() { }

    public record Result(boolean attempted, boolean qkvReady, boolean ffnReady,
                         int layersChecked, long millis, String reason) { }

    public static Result prepare(KAILlamaModel model) {
        if (model == null || !Boolean.getBoolean("kai.cuda.production.enabled")) {
            return new Result(false, false, false, 0, 0L, "CUDA_NOT_PRODUCTION_READY");
        }
        if (model.metadataInt(model.architecture() + ".expert_count", 0) > 0) {
            return new Result(false, false, false, 0, 0L, "MOE_DENSE_FFN_PROBE_NOT_APPLICABLE");
        }
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.preCertifyOnPreload", "true"))) {
            return new Result(false, false, false, 0, 0L, "DISABLED_BY_CONFIGURATION");
        }
        long start = System.nanoTime();
        boolean qkv = false, ffn = false;
        int checked = 0;
        int layers = Math.min(model.layerCount(), 128);
        int batch = Math.max(9, Math.max(
                Integer.getInteger("kai.cuda.prefill.q4.qkvGroup.minBatch", 8),
                Integer.getInteger("kai.cuda.prefill.q4.ffnGroup.minBatch", 8)));
        // Keep this bounded independently of user-selected prompt batch sizes.
        if (batch > 32) return new Result(false, false, false, 0, 0L, "BATCH_TOO_LARGE");
        for (int layer = 0; layer < layers && (!qkv || !ffn); layer++) {
            KAILlamaTransformerBlockWeights weights;
            try { weights = KAILlamaTransformerBlockWeights.fromModel(model, layer); }
            catch (RuntimeException unsupportedLayer) { continue; }
            if (weights.isMoE()) break;
            checked++;
            if (!qkv && eligibleQkv(weights)) {
                float[][] inputs = sample(batch, weights.embeddingSize());
                float[][] qOut = new float[batch][weights.query().rows()];
                float[][] kOut = new float[batch][weights.key().rows()];
                float[][] vOut = new float[batch][weights.value().rows()];
                qkv = KAICudaQ4KRuntime.executePrefillQ4QkvBatchN(
                        weights.query(), weights.key(), weights.value(),
                        inputs, qOut, kOut, vOut) != null;
            }
            if (!ffn && eligibleFfn(weights)) {
                float[][] inputs = sample(batch, weights.embeddingSize());
                float[][] output = new float[batch][weights.embeddingSize()];
                ffn = KAICudaQ4KRuntime.executePrefillQ4FfnChain(
                        weights.ffnGate(), weights.ffnUp(), weights.ffnDown(), inputs, output) != null;
            }
        }
        long ms = (System.nanoTime() - start) / 1_000_000L;
        System.out.println("[KAI-CUDA-PREFILL-PRECERT] stage=PRELOAD"
                + " qkv=" + qkv + " ffn=" + ffn + " layersChecked=" + checked
                + " millis=" + ms + " model=" + model.name()
                + " authority=FRESH_REAL_TENSOR_NUMERICAL_GATE");
        return new Result(true, qkv, ffn, checked, ms,
                qkv && ffn ? "READY" : "UNSUPPORTED_OR_NUMERIC_FALLBACK");
    }

    private static boolean eligibleQkv(KAILlamaTransformerBlockWeights w) {
        return w.query().type() == KAITensorType.Q4_K
                && w.key().type() == KAITensorType.Q4_K
                && w.value().type() == KAITensorType.Q4_K;
    }

    private static boolean eligibleFfn(KAILlamaTransformerBlockWeights w) {
        return w.ffnGate().type() == KAITensorType.Q4_K
                && w.ffnUp().type() == KAITensorType.Q4_K
                && w.ffnDown().type() == KAITensorType.Q4_K;
    }

    private static float[][] sample(int batch, int width) {
        float[][] a = new float[batch][width];
        for (int b = 0; b < batch; b++)
            for (int j = 0; j < width; j++)
                a[b][j] = (float) Math.sin((b + 1) * 0.17 + j * 0.037) * 0.04f;
        return a;
    }
}
