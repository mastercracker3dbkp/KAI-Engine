package cl.mc3d.kai.llama;

/** Portable regression: no native/GPU access required. */
public final class KAICudaVisionPrefillBoundarySelfTest {
    private KAICudaVisionPrefillBoundarySelfTest() { }
    private static void check(boolean actual, boolean expected, String name) {
        if (actual != expected) throw new AssertionError(name + ": " + actual);
    }
    public static void main(String[] args) {
        String enabled=System.getProperty("kai.cuda.prefill.visionCacheRelease.enabled");
        String min=System.getProperty("kai.cuda.prefill.visionCacheRelease.minTokens");
        try {
            System.clearProperty("kai.cuda.prefill.visionCacheRelease.enabled");
            System.clearProperty("kai.cuda.prefill.visionCacheRelease.minTokens");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,2334,36),true,"six frames");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,false,2334,36),false,"text-only");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(false,true,2334,36),false,"CPU fallback");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,8,36),false,"short visual");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,2334,8),false,"small model");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,256,36),true,"threshold");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,255,36),false,"below threshold");
            System.setProperty("kai.cuda.prefill.visionCacheRelease.enabled","false");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,2334,36),false,"off switch");
            System.setProperty("kai.cuda.prefill.visionCacheRelease.enabled","true");
            System.setProperty("kai.cuda.prefill.visionCacheRelease.minTokens","3000");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,2334,36),false,"configured threshold");
            check(KAICudaVisionPrefillBoundaryPolicy.shouldRelease(true,true,3000,36),true,"configured match");
            System.out.println("KAICudaVisionPrefillBoundarySelfTest PASS: 10 cases");
        } finally {
            if (enabled==null) System.clearProperty("kai.cuda.prefill.visionCacheRelease.enabled");
            else System.setProperty("kai.cuda.prefill.visionCacheRelease.enabled",enabled);
            if (min==null) System.clearProperty("kai.cuda.prefill.visionCacheRelease.minTokens");
            else System.setProperty("kai.cuda.prefill.visionCacheRelease.minTokens",min);
        }
    }
}
