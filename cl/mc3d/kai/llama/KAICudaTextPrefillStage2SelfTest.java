package cl.mc3d.kai.llama;

/** v6.42.0 regression contract for specialized Q4_K/Q6_K text prefill CUDA. */
public final class KAICudaTextPrefillStage2SelfTest {
    private KAICudaTextPrefillStage2SelfTest() { }

    public static void main(String[] args) {
        String[] keys = {
            "kai.cuda.production.enabled",
            "kai.cuda.production.mixedPlanCertified",
            "kai.cuda.production.planClass",
            "kai.cuda.attention.gqa.certified",
            "kai.cuda.attention.pipeline.shadow.certified",
            "kai.cuda.kv.storage.shadow.certified",
            "kai.cuda.attention.gqa.disabled",
            "kai.cuda.prefill.textGqa.specializedQ4Q6.enabled",
            "kai.cuda.prefill.textGqa.specializedQ4Q6.disabled",
            "kai.cuda.prefill.mixedPlan.active"
        };
        java.util.Map<String,String> previous = new java.util.HashMap<>();
        for (String key : keys) previous.put(key, System.getProperty(key));
        try {
            System.setProperty("kai.cuda.production.enabled", "true");
            System.setProperty("kai.cuda.production.mixedPlanCertified", "true");
            System.setProperty("kai.cuda.production.planClass", "SPECIALIZED_Q4Q6_FAST_PATH");
            System.setProperty("kai.cuda.attention.gqa.certified", "true");
            System.setProperty("kai.cuda.attention.pipeline.shadow.certified", "true");
            System.setProperty("kai.cuda.kv.storage.shadow.certified", "true");
            System.setProperty("kai.cuda.attention.gqa.disabled", "false");
            System.setProperty("kai.cuda.prefill.mixedPlan.active", "false");
            System.setProperty("kai.cuda.prefill.textGqa.specializedQ4Q6.enabled", "true");
            System.setProperty("kai.cuda.prefill.textGqa.specializedQ4Q6.disabled", "false");

            check(KAICudaPrefillAttentionStage2.specializedQ4Q6TextEnabled(), "specialized gate");
            check(KAICudaPrefillAttentionStage2.textEnabled(), "text Stage2 must be active");

            System.setProperty("kai.cuda.prefill.textGqa.specializedQ4Q6.disabled", "true");
            check(!KAICudaPrefillAttentionStage2.specializedQ4Q6TextEnabled(), "disable switch");
            check(!KAICudaPrefillAttentionStage2.textEnabled(), "text Stage2 disable switch");

            System.out.println("KAICudaTextPrefillStage2SelfTest PASS v6.42.0 specializedQ4Q6=true failClosed=true");
        } finally {
            for (String key : keys) {
                String value = previous.get(key);
                if (value == null) System.clearProperty(key); else System.setProperty(key, value);
            }
        }
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
