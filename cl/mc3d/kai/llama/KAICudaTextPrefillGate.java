package cl.mc3d.kai.llama;

/**
 * V6.54.24: explicit optional admission for text Stage-2 on MIXED_ALLQ.
 * This is a guarded experiment, not a claim of model-level CUDA numerical or
 * throughput certification. The original CPU authority remains the default.
 */
final class KAICudaTextPrefillGate {
    private KAICudaTextPrefillGate() { }
    static boolean mixedAllQ(boolean optIn, boolean productionReady,
                             boolean mixedCertified, String planClass) {
        return optIn && productionReady && mixedCertified
                && "MIXED_ALLQ".equals(planClass);
    }
    static String reason(boolean stageEnabled, boolean attentionCertified,
                         boolean pipelineCertified, boolean kvCertified,
                         boolean productionEnabled, boolean attentionDisabled,
                         boolean mixedPlan, boolean mixedCertified, boolean optIn, String planClass) {
        if (!stageEnabled) return "STAGE2_DISABLED";
        if (!attentionCertified) return "ATTENTION_GQA_UNCERTIFIED";
        if (!pipelineCertified) return "ATTENTION_PIPELINE_UNCERTIFIED";
        if (!kvCertified) return "KV_SHADOW_UNCERTIFIED";
        if (!productionEnabled) return "CUDA_PRODUCTION_DISABLED";
        if (attentionDisabled) return "ATTENTION_RUNTIME_DISABLED";
        if (mixedPlan) return "LEGACY_MIXED_PLAN";
        if ("SPECIALIZED_Q4Q6_FAST_PATH".equals(planClass)) return "SPECIALIZED_Q4Q6_SELECTION";
        if ("MIXED_ALLQ".equals(planClass) && !mixedCertified) return "MIXED_PLAN_UNCERTIFIED";
        if ("MIXED_ALLQ".equals(planClass) && !optIn) return "MIXED_ALLQ_EXPERIMENT_OPT_IN_REQUIRED";
        if ("MIXED_ALLQ".equals(planClass)) return "MIXED_ALLQ_ELIGIBLE_WITH_OPT_IN";
        return "UNSUPPORTED_QUANT_PLAN_" + planClass;
    }
}
