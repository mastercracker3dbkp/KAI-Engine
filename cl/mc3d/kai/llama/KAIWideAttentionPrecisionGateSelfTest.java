package cl.mc3d.kai.llama;

/** Portable CPU tests: rejects real GPU errors while permitting FP16 rounding. */
public final class KAIWideAttentionPrecisionGateSelfTest {
    private KAIWideAttentionPrecisionGateSelfTest() { }

    public static void main(String[] args) {
        int passed = 0;
        passed += assertValue(KAIWideAttentionPrecisionGate.withinAttentionTolerance(4.9e-4, 1.0), true);
        passed += assertValue(KAIWideAttentionPrecisionGate.withinAttentionTolerance(0.01, 4.9e-3), true);
        passed += assertValue(KAIWideAttentionPrecisionGate.withinAttentionTolerance(0.0047, 0.7), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.withinAttentionTolerance(Double.NaN, 0), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.withinAttentionTolerance(0, Double.POSITIVE_INFINITY), false);
        float[] samples = { 0.0f, 0.11f, 1.0f, 7.9f, 15.9f, -16.5f, -0.00017f };
        for (float x : samples) {
            float rounded = Float.float16ToFloat(Float.floatToFloat16(x));
            passed += assertValue(KAIWideAttentionPrecisionGate.fitsFp16Storage(rounded, x), true);
            passed += assertValue(KAIWideAttentionPrecisionGate.fitsFp16Storage(rounded + 0.05f, x), false);
        }
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                true, true, 0.000001, 0.1, 0.000001, 0.1), true);
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                false, true, 0.000001, 0.1, 0.000001, 0.1), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                true, false, 0.000001, 0.1, 0.000001, 0.1), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                true, true, 0.0047, 0.7, 0.000001, 0.1), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                true, true, 0.000001, 0.1, 0.0047, 0.7), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.canPromoteFp16(
                true, true, Double.NaN, 0, 0, 0), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.fitsFp16Storage(Float.NaN, 0f), false);
        passed += assertValue(KAIWideAttentionPrecisionGate.fitsFp16Storage(0f, Float.POSITIVE_INFINITY), false);
        // A first-use reference can differ from FP32 by multiple FP16 rounding
        // steps, but that never authorizes skipping Matrix/oracle verification.
        if (KAIWideAttentionPrecisionGate.withinAttentionTolerance(0.00474470854, 0.7159))
            throw new AssertionError("unverified FP16 result promoted");
        passed++;
        System.out.println("KAIWideAttentionPrecisionGateSelfTest PASS cases=" + passed);
    }

    private static int assertValue(boolean actual, boolean expected) {
        if (actual != expected) throw new AssertionError("expected " + expected + " got " + actual);
        return 1;
    }
}
