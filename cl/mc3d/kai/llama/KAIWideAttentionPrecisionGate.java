package cl.mc3d.kai.llama;

/**
 * v6.54.58 pure CPU policy for the strict Qwen3 Wide first-use FP16 recheck.
 * The attention tolerance is exactly the original FIRST_USE_GATE tolerance.
 * Storage tolerance is separately derived from FP16 representational ULP.
 */
final class KAIWideAttentionPrecisionGate {
    private KAIWideAttentionPrecisionGate() { }

    static boolean withinAttentionTolerance(double maxAbs, double maxRel) {
        return Double.isFinite(maxAbs) && Double.isFinite(maxRel)
                && (maxAbs <= 5.0e-4 || maxRel <= 5.0e-3);
    }

    static boolean canPromoteFp16(boolean actualDeviceFp16, boolean kvConsistent,
            double matrixAbs, double matrixRel, double oracleAbs, double oracleRel) {
        return actualDeviceFp16 && kvConsistent
                && withinAttentionTolerance(matrixAbs, matrixRel)
                && withinAttentionTolerance(oracleAbs, oracleRel);
    }

    static boolean fitsFp16Storage(float deviceHalf, float originalHost) {
        if (!Float.isFinite(deviceHalf) || !Float.isFinite(originalHost)) return false;
        // Rounding a host FP32 element to FP16 introduces <= 0.5 FP16 ULP.
        // Preserve the original 5e-4 allowance for prefill floating-point
        // differences before packing; it is not a wider attention tolerance.
        double magnitude = Math.abs((double) originalHost);
        int exp = magnitude < 0x1.0p-14 ? -14 : Math.getExponent(originalHost);
        double fp16Ulp = Math.scalb(1.0, Math.max(-24, exp - 10));
        return Math.abs((double) deviceHalf - originalHost) <= 0.5 * fp16Ulp + 5.0e-4;
    }
}
