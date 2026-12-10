package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.util.Arrays;

/**
 * V6.32.0 shared llama.cpp-style Q8_K activation scratch used by K-quant GEMV.
 *
 * This is a transient CPU representation only. It is not GGUF model storage
 * and has no relation to Phoenix/AWT GPU routing. One block covers QK_K=256
 * activation values and stores signed int8 quants, the FP32 scale, and V6.32.0 32-value integer sums used by Q4_K minimum terms.
 */
final class KAIQ8_KActivation {

    private byte[] quants = new byte[0];
    private MemorySegment quantsSegment = MemorySegment.ofArray(quants);
    // V6.32.0: keep only the compact signed int8 activation representation.
    // The REPACK8_STRIPE256 kernel broadcasts pairs directly into registers,
    // avoiding the former 8x short expansion and its L1/cache footprint.
    private float[] scales = new float[0];
    private int[] sums32 = new int[0];
    // V6.32.0: 16-value sums mirror the granularity of Q6_K scales.
    // They let the Q6 hot loop apply the -32 zero-point correction once per
    // 16-value scale group instead of subtracting 32 from every quant byte.
    private int[] sums16 = new int[0];
    private int elements;
    private int blocks;

    void quantize(float[] source) {
        if (source == null || source.length == 0
                || source.length % KAIQ6_KCodec.BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q8_K activation length must be positive and aligned to 256");
        }
        elements = source.length;
        blocks = elements / KAIQ6_KCodec.BLOCK_ELEMENTS;
        if (quants.length < elements) {
            quants = new byte[elements];
            quantsSegment = MemorySegment.ofArray(quants);
        }
        if (scales.length < blocks) scales = new float[blocks];
        if (sums32.length < blocks * 8) sums32 = new int[blocks * 8];
        if (sums16.length < blocks * 16) sums16 = new int[blocks * 16];

        for (int block = 0; block < blocks; block++) {
            int sumBase = block * 8;
            int sum16Base = block * 16;
            Arrays.fill(sums32, sumBase, sumBase + 8, 0);
            Arrays.fill(sums16, sum16Base, sum16Base + 16, 0);
            int base = block * KAIQ6_KCodec.BLOCK_ELEMENTS;
            float max = 0.0f;
            float amax = 0.0f;
            for (int i = 0; i < KAIQ6_KCodec.BLOCK_ELEMENTS; i++) {
                float value = source[base + i];
                float abs = Math.abs(value);
                if (abs > amax) {
                    amax = abs;
                    max = value;
                }
            }
            if (amax == 0.0f) {
                scales[block] = 0.0f;
                Arrays.fill(quants, base, base + KAIQ6_KCodec.BLOCK_ELEMENTS, (byte) 0);
                continue;
            }

            // Matches ggml quantize_row_q8_K_ref: signed max determines the
            // orientation, and -127/max keeps the representable endpoint.
            float iscale = -127.0f / max;
            for (int i = 0; i < KAIQ6_KCodec.BLOCK_ELEMENTS; i++) {
                int value = nearestInt(iscale * source[base + i]);
                if (value > 127) value = 127;
                if (value < -128) value = -128; // defensive; ggml range should not reach this
                quants[base + i] = (byte) value;
                sums32[sumBase + (i >>> 5)] += value;
                sums16[sum16Base + (i >>> 4)] += value;
            }
            scales[block] = 1.0f / iscale;
        }
    }

    int elements() { return elements; }
    int blocks() { return blocks; }
    byte quant(int index) { return quants[index]; }
    float scale(int block) { return scales[block]; }
    byte[] quants() { return quants; }
    MemorySegment quantsSegment() { return quantsSegment; }
    float[] scales() { return scales; }
    int sum32(int block, int sub) { return sums32[block * 8 + sub]; }
    int[] sums32() { return sums32; }
    int sum16(int block, int sub16) { return sums16[block * 16 + sub16]; }
    int[] sums16() { return sums16; }

    /** Java equivalent of ggml nearest_int() for the bounded Q8_K range. */
    private static int nearestInt(float value) {
        // ggml relies on the 2^23 float mantissa trick under round-to-nearest.
        float shifted = value + 12_582_912.0f;
        int bits = Float.floatToRawIntBits(shifted);
        return (bits & 0x007f_ffff) - 0x0040_0000;
    }
}
