package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVecProbe;

/**
 * V6.39.0 production CUDA bootstrap for one resident LLAMA model.
 *
 * <p>GPU placement is only a resource decision.  This bootstrap performs the
 * numerical/runtime gates that make CUDA an execution authority: driver FFM,
 * primitive roadmap, KV lifecycle, attention pipeline/GQA, exact model mixed-Q
 * certification and weight preload.  Only a fully ready chain may publish
 * {@code kai.cuda.production.enabled=true}.</p>
 */
public final class KAICudaProductionBootstrap {
    private KAICudaProductionBootstrap() { }

    public static Result bootstrap(KAILlamaModel model, int deviceOrdinal, String source) {
        long started = System.nanoTime();
        String safeSource = source == null || source.isBlank() ? "UNKNOWN" : source.replace(' ', '_');
        System.out.println("[KAI-CUDA-PRODUCTION-BOOTSTRAP] ts=" + KAIEngineServiceTrace.timestamp()
                + " stage=BEGIN source=" + safeSource
                + " model=" + safe(model == null ? null : model.name())
                + " architecture=" + safe(model == null ? null : model.architecture())
                + " layers=" + (model == null ? -1 : model.layerCount())
                + " bytes=" + (model == null ? -1L : model.sizeBytes())
                + " device=" + deviceOrdinal);

        boolean driver = false;
        boolean primitives = false;
        boolean kv = false;
        boolean pipeline = false;
        boolean attention = false;
        boolean mixed = false;
        boolean preload = false;
        String reason = "CUDA_BOOTSTRAP_NOT_STARTED";
        String plan = "NONE";
        try {
            KAICudaQ4KRuntime.resetForNewModel();
            // Do not run the conventional-KV CUDA production bootstrap for a
            // hybrid/recurrent graph. Its CPU graph and CUDA operators require
            // independent numerical certification; absence of certification is
            // NOT an error in GGUF model loading.
            KAICudaLegacyAttentionDiagnosticGate.Decision architecture =
                    KAICudaLegacyAttentionDiagnosticGate.inspect(model);
            if (!architecture.supported()) return finish(false, driver, primitives,
                    kv, pipeline, attention, mixed, preload, plan,
                    "ARCHITECTURE_SPECIFIC_CUDA_BOOTSTRAP_REQUIRED_" + architecture.reason(),
                    safeSource, started);
            phase("DRIVER_BEGIN", safeSource);
            driver = PhoenixCudaF32MatVecProbe.run();
            phase("DRIVER_END", safeSource, "certified", driver);
            if (!driver) return finish(false, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, "CUDA_DRIVER_NOT_CERTIFIED", safeSource, started);

            phase("PRIMITIVES_BEGIN", safeSource);
            primitives = KAICudaPrimitiveRoadmapProbe.run();
            phase("PRIMITIVES_END", safeSource, "certified", primitives);
            if (!primitives) return finish(false, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, "CUDA_PRIMITIVES_NOT_CERTIFIED", safeSource, started);

            phase("KV_CERT_BEGIN", safeSource);
            kv = KAICudaKvStorageShadowProbe.run(model);
            phase("KV_CERT_END", safeSource, "certified", kv);
            phase("ATTENTION_PIPELINE_BEGIN", safeSource);
            pipeline = kv && KAICudaAttentionPipelineShadowProbe.run(model);
            phase("ATTENTION_PIPELINE_END", safeSource, "certified", pipeline);
            phase("ATTENTION_GQA_BEGIN", safeSource);
            attention = pipeline && KAICudaAttentionGqaProbe.run(model);
            phase("ATTENTION_GQA_END", safeSource, "certified", attention);
            if (!attention) return finish(false, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, "CUDA_ATTENTION_NOT_CERTIFIED", safeSource, started);

            KAILlamaForwardWeights weights = KAIBasicForwardInferenceEngine.sharedWeightsForCudaPreload(model);
            phase("MIXED_PLAN_BEGIN", safeSource);
            mixed = KAICudaQ4KRuntime.promoteMixedIfSupported(weights, safeSource);
            phase("MIXED_PLAN_END", safeSource, "certified", mixed);
            plan = System.getProperty("kai.cuda.production.quantPlan", "NONE");
            if (!mixed) return finish(false, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, "CUDA_MODEL_PLAN_NOT_CERTIFIED", safeSource, started);

            phase("PRELOAD_BEGIN", safeSource);
            preload = KAICudaQ4KRuntime.preload(weights);
            phase("PRELOAD_END", safeSource, "ready", preload);
            boolean ready = preload && KAICudaAttentionGqaRuntime.productionReady();
            reason = ready ? "CUDA_PRODUCTION_READY" : "CUDA_PRODUCTION_CHAIN_NOT_READY";
            return finish(ready, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, reason, safeSource, started);
        } catch (Throwable failure) {
            try { System.setProperty("kai.cuda.production.enabled", "false"); } catch (Throwable ignored) { }
            reason = "CUDA_BOOTSTRAP_FAILED:" + rootMessage(failure);
            return finish(false, driver, primitives, kv, pipeline, attention,
                    mixed, preload, plan, reason, safeSource, started);
        }
    }

    private static Result finish(boolean ready, boolean driver, boolean primitives,
            boolean kv, boolean pipeline, boolean attention, boolean mixed,
            boolean preload, String plan, String reason, String source, long started) {
        if (!ready) System.setProperty("kai.cuda.production.enabled", "false");
        long elapsedMs = (System.nanoTime() - started) / 1_000_000L;
        System.setProperty("kai.cuda.production.bootstrap.ready", Boolean.toString(ready));
        System.setProperty("kai.cuda.production.bootstrap.reason", reason);
        System.setProperty("kai.cuda.production.bootstrap.elapsedMs", Long.toString(elapsedMs));
        System.out.println("[KAI-CUDA-PRODUCTION-BOOTSTRAP] ts=" + KAIEngineServiceTrace.timestamp()
                + " stage=" + (ready ? "READY" : "FALLBACK")
                + " source=" + source
                + " driverCertified=" + driver
                + " primitivesCertified=" + primitives
                + " kvCertified=" + kv
                + " pipelineCertified=" + pipeline
                + " attentionCertified=" + attention
                + " mixedPlanCertified=" + mixed
                + " preloadReady=" + preload
                + " productionReady=" + ready
                + " plan=" + safe(plan)
                + " reason=" + safe(reason)
                + " elapsedMs=" + elapsedMs);
        return new Result(ready, reason, plan, elapsedMs);
    }

    private static void phase(String stage, String source, Object... fields) {
        StringBuilder line = new StringBuilder(160)
                .append("[KAI-CUDA-PRODUCTION-BOOTSTRAP] ts=")
                .append(KAIEngineServiceTrace.timestamp())
                .append(" stage=").append(stage)
                .append(" source=").append(source);
        if (fields != null) {
            for (int i = 0; i + 1 < fields.length; i += 2) {
                line.append(' ').append(fields[i]).append('=').append(fields[i + 1]);
            }
        }
        System.out.println(line);
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        String message = root.getMessage();
        return root.getClass().getSimpleName() + (message == null ? "" : ":" + message);
    }

    private static String safe(Object value) {
        if (value == null) return "null";
        return String.valueOf(value).replace('\r', '_').replace('\n', '_').replace('\t', '_').replace(' ', '_');
    }

    public record Result(boolean ready, String reason, String plan, long elapsedMs) { }
}
