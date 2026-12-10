package cl.mc3d.kai.llama;

/** V6.54.24: fail closed, never promote the text GPU path without opt-in. */
public final class KAICudaTextPrefillGateSelfTest {
    public static void main(String[] args) {
        assertTrue(!KAICudaTextPrefillGate.mixedAllQ(false,true,true,"MIXED_ALLQ"));
        assertTrue(!KAICudaTextPrefillGate.mixedAllQ(true,false,true,"MIXED_ALLQ"));
        assertTrue(!KAICudaTextPrefillGate.mixedAllQ(true,true,false,"MIXED_ALLQ"));
        assertTrue(!KAICudaTextPrefillGate.mixedAllQ(true,true,true,"UNSUPPORTED"));
        assertTrue(KAICudaTextPrefillGate.mixedAllQ(true,true,true,"MIXED_ALLQ"));
        assertTrue("ATTENTION_RUNTIME_DISABLED".equals(KAICudaTextPrefillGate.reason(
                true,true,true,true,true,true,false,true,true,"MIXED_ALLQ")));
        // Standalone console opt-in is thread-scoped; certification remains required.
        assertTrue(!cl.mc3d.kai.KAIStandaloneTestScope.active());
        try (cl.mc3d.kai.KAIStandaloneTestScope scope = cl.mc3d.kai.KAIStandaloneTestScope.enter()) {
            assertTrue(KAICudaTextPrefillGate.mixedAllQ(
                    cl.mc3d.kai.KAIStandaloneTestScope.active(), true, true, "MIXED_ALLQ"));
            assertTrue(!KAICudaTextPrefillGate.mixedAllQ(true, false, true, "MIXED_ALLQ"));
            assertTrue(!KAICudaTextPrefillGate.mixedAllQ(true, true, false, "MIXED_ALLQ"));
        }
        assertTrue(!cl.mc3d.kai.KAIStandaloneTestScope.active());
        System.out.println("[KAI-TEST] text-prefill-gate-v6.54.31 PASS");
    }
    private static void assertTrue(boolean ok){if(!ok)throw new AssertionError();}
}
