package cl.mc3d.kai;

public final class KAILocalInferenceResponseSelfTest {
    private KAILocalInferenceResponseSelfTest() { }
    public static void main(String[] args) {
        KAILocalInferenceResponse r = new KAILocalInferenceResponse(
                "r1", true, "partial", "", "i", "r", 1L, false, "TRANSACTION_TIMEOUT");
        if (!r.success() || r.complete()) throw new AssertionError("completion metadata mismatch");
        if (!"TRANSACTION_TIMEOUT".equals(r.stopReason())) throw new AssertionError("stop reason mismatch");
        System.out.println("[KAI-LOCAL-INFERENCE-RESPONSE-SELFTEST] PASS v6.53.4 protocol=KAI_LOCAL_TCP_V4 complete=false");
    }
}
