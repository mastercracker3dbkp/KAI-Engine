package cl.mc3d.kai.llama;

import java.util.Locale;

/**
 * V6.32.0 accelerated experimental mixed-Q prefill residency plan. V6.32.0 remains the
 * stable baseline. Q2_K/Q3_K may use true BatchN reuse8 kernels, Q4 V may use a real-geometry
 * fresh gate, and the Q2/Q3 FFN may stay device-resident through Gate/Up/SiLU/Down.
 */
public final class KAICudaMixedPrefillPlan {
    private KAICudaMixedPrefillPlan() { }

    static void prepare(KAICudaQuantizationPlan plan) {
        if (plan == null) return;
        System.setProperty("kai.cuda.prefill.mixedPlan.ready", "true");
        boolean hasQ2=plan.count(KAITensorType.Q2_K)>0,hasQ3=plan.count(KAITensorType.Q3_K)>0;
        boolean experimental=Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mixedBatch.experimental","true"));
        boolean active=experimental&&(hasQ2||hasQ3)&&!plan.specializedQ4Q6Only();
        System.setProperty("kai.cuda.prefill.mixedPlan.active", Boolean.toString(active));
        System.setProperty("kai.cuda.prefill.mixedPlan.fingerprint", plan.fingerprint());
        for (KAITensorType t : KAITensorType.values()) {
            int count = plan.count(t);
            if (count > 0) System.setProperty("kai.cuda.prefill.mixedPlan."+t.name().toLowerCase(Locale.ROOT)+".tensors", Integer.toString(count));
        }
        System.setProperty("kai.cuda.prefill.mixedPlan.kvSeed", "CPU_PREFILL_KV_AUTHORITATIVE_THEN_GPU_RANGE_RESEED_PLUS_NEXT_ROPE_ACTIVE");
        System.setProperty("kai.cuda.prefill.mixedPlan.panel", "TRUE_BATCHN_REUSE8_Q2_Q3_PLUS_Q4V_DEVICE_RESIDENT_FFN_PLUS_GPU_CAUSAL_GQA_STAGE2");
        System.setProperty("kai.cuda.prefill.mixedPlan.transport", "Q2QK_Q3O_PER_PROJECTION;Q2Q2Q3_FFN_ONE_H2D_ONE_FINAL_D2H;Q4V_BATCHN;GPU_ROPE_CAUSAL_GQA_STAGE2;POST_PREFILL_KV_GPU_RESEED_ROPE_PRELOAD");
        System.setProperty("kai.cuda.prefill.mixedPlan.activation", active?"EXPERIMENTAL_ACTIVE_FRESH_NUMERICAL_GATE":"INACTIVE_NO_Q2_Q3_OR_DISABLED");
        System.setProperty("kai.cuda.prefill.mixedPlan.authority", "EXPERIMENTAL_RESIDENCY_JUMP_V6.32.0_STABLE_BASELINE_V6.32.0");
    }

    public static boolean ready(){return Boolean.getBoolean("kai.cuda.prefill.mixedPlan.ready");}
    public static boolean active(){return Boolean.getBoolean("kai.cuda.prefill.mixedPlan.active");}
    public static String authority(){return "EXPERIMENTAL_RESIDENCY_JUMP_V6.32.0_STABLE_BASELINE_V6.32.0";}
    public static String panel(){return "TRUE_BATCHN_REUSE8_Q2_Q3_PLUS_Q4V_DEVICE_RESIDENT_FFN_PLUS_GPU_CAUSAL_GQA_STAGE2";}
}
