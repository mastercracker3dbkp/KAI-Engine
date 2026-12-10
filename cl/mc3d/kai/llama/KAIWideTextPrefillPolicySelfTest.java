package cl.mc3d.kai.llama;

/** Portable regression test: selection must be identical for Planner and direct LLM. */
public final class KAIWideTextPrefillPolicySelfTest {
    private static int checks;
    private KAIWideTextPrefillPolicySelfTest() { }
    private static void check(boolean success, String scenario) {
        checks++;
        if (!success) throw new AssertionError("Wide text prefill policy: " + scenario);
    }
    public static void main(String[] args) {
        final String legacy = "kai.qwen3.wide.plannerCudaPrefill.enabled";
        final String disabled = "kai.qwen3.wide.cudaAttention.disabled";
        final String planner = "kai.taskbuilder.planner.activeRequest";
        final String previousLegacy = System.getProperty(legacy);
        final String previousDisabled = System.getProperty(disabled);
        final String previousPlanner = System.getProperty(planner);
        try {
            System.clearProperty(legacy);
            System.clearProperty(disabled);
            System.clearProperty(planner);
            check(KAIWideTextPrefillPolicy.enabled(), "direct LLM default eligible");
            System.setProperty(planner, "planner-regression-test");
            check(KAIWideTextPrefillPolicy.enabled(), "Planner default eligible");
            System.setProperty(planner, "other-request");
            check(KAIWideTextPrefillPolicy.enabled(), "arbitrary caller eligible");
            System.setProperty(legacy, "false");
            check(!KAIWideTextPrefillPolicy.enabled(), "legacy opt-out, direct");
            System.setProperty(planner, "planner-regression-test");
            check(!KAIWideTextPrefillPolicy.enabled(), "legacy opt-out, Planner");
            System.setProperty(legacy, "true");
            System.setProperty(disabled, "true");
            check(!KAIWideTextPrefillPolicy.enabled(), "CUDA fail-closed, Planner");
            System.clearProperty(planner);
            check(!KAIWideTextPrefillPolicy.enabled(), "CUDA fail-closed, direct");
            System.setProperty(disabled, "false");
            check(KAIWideTextPrefillPolicy.enabled(), "fresh JVM-style reset");
        } finally {
            restore(legacy, previousLegacy);
            restore(disabled, previousDisabled);
            restore(planner, previousPlanner);
        }
        System.out.println("[KAI-WIDE-TEXT-PREFILL-POLICY-SELFTEST] PASS checks=" + checks);
    }
    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
