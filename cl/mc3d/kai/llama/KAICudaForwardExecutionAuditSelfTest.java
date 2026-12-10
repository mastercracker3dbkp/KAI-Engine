package cl.mc3d.kai.llama;

/** v6.42.0 classification tests for prompt-local productive CUDA evidence. */
public final class KAICudaForwardExecutionAuditSelfTest {
    private KAICudaForwardExecutionAuditSelfTest() { }

    public static void main(String[] args) {
        check("CERTIFIED", audit(true, true, 168, 29, 120, 100, 20).result(), "mixed q4/q6");
        check("INACTIVE", audit(true, true, 168, 29, 100, 100, 0).result(), "missing expected q6");
        check("CERTIFIED", audit(true, true, 168, 0, 100, 100, 0).result(), "q4-only model");
        check("INACTIVE", audit(true, false, 168, 29, 120, 100, 20).result(), "production disabled");
        check("NO_Q4Q6_TENSORS", audit(true, true, 0, 0, 0, 0, 0).result(), "not applicable");
        check("CPU", audit(false, false, 168, 29, 0, 0, 0).result(), "cpu placement");
        System.out.println("KAICudaForwardExecutionAuditSelfTest PASS v6.42.0 mixed=true missingTypeFails=true q4Only=true");
    }

    private static KAICudaForwardExecutionAudit.Assessment audit(boolean gpu, boolean production,
            long q4Tensors, long q6Tensors, long calls, long q4, long q6) {
        return KAICudaForwardExecutionAudit.assess(gpu, production, q4Tensors, q6Tensors, calls, q4, q6);
    }

    private static void check(String expected, String actual, String label) {
        if (!expected.equals(actual)) throw new AssertionError(label + ": expected=" + expected + " actual=" + actual);
    }
}
