package cl.mc3d.kai.llama;

import java.util.List;

/**
 * Deterministic attention fixtures. The image/video cases model the textual
 * decoder's already-prepared Q/K/V sequence boundaries, NOT image encoding,
 * video decoding, MMProj, nor complete Qwen3-VL inference.
 * Package-private: no production routing or model-specific heuristics.
 */
final class KAICudaFlashSequenceFixtures {
    private KAICudaFlashSequenceFixtures() { }

    record Scenario(String label, int tokens, int capacity, int qHeads, int kvHeads, int[] chunks, int salt) {
        Scenario {
            if (tokens <= 0 || capacity < tokens || qHeads <= 0 || kvHeads <= 0
                    || qHeads % kvHeads != 0 || chunks == null || chunks.length == 0)
                throw new IllegalArgumentException("scenario geometry");
            int sum = 0;
            for (int chunk : chunks) {
                if (chunk <= 0) throw new IllegalArgumentException("empty chunk");
                sum = Math.addExact(sum, chunk);
            }
            if (sum != tokens) throw new IllegalArgumentException("chunk coverage");
            chunks = chunks.clone();
        }
        @Override public int[] chunks() { return chunks.clone(); }
    }

    static List<Scenario> scenarios() {
        return List.of(
            new Scenario("TEXT", 48, 64, 8, 2, new int[]{8, 8, 16, 1, 1, 14}, 17),
            new Scenario("IMAGE_TOKENS_SYNTHETIC", 96, 128, 8, 2,
                    new int[]{16, 16, 32, 16, 1, 1, 14}, 29),
            new Scenario("VIDEO_FRAMES_SYNTHETIC", 144, 160, 8, 2,
                    new int[]{12, 12, 24, 24, 12, 12, 24, 1, 1, 22}, 47));
    }

    static float[] q(Scenario s, int start, int batch) {
        validate(s, start, batch);
        float[] out = new float[Math.multiplyExact(Math.multiplyExact(batch, s.qHeads()), 128)];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < s.qHeads(); h++)
                for (int d = 0; d < 128; d++) {
                    int idx = (b * s.qHeads() + h) * 128 + d;
                    out[idx] = (float)(0.16 * Math.sin((start + b + 1) * .051 + h * .023
                            + d * .037 + s.salt() * .011));
                }
        return out;
    }

    static float[] kv(Scenario s, int start, int batch, boolean value) {
        validate(s, start, batch);
        float[] out = new float[Math.multiplyExact(Math.multiplyExact(batch, s.kvHeads()), 128)];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < s.kvHeads(); h++)
                for (int d = 0; d < 128; d++) {
                    int idx = (b * s.kvHeads() + h) * 128 + d;
                    double phase = (start + b + 1) * .031 + h * .049 + d * .017 + s.salt() * .019;
                    out[idx] = (float)(value ? 0.14 * Math.cos(phase) : 0.13 * Math.sin(phase));
                }
        return out;
    }

    static void validate(Scenario s, int start, int batch) {
        if (start < 0 || batch <= 0 || (long)start + batch > s.tokens())
            throw new IllegalArgumentException("fixture token range");
    }

    static double maxAbs(float[] expected, float[] actual) {
        if (expected.length != actual.length) throw new AssertionError("mismatched shape");
        double max = 0;
        for (int i = 0; i < actual.length; i++) {
            if (!Float.isFinite(actual[i])) throw new AssertionError("non-finite at " + i);
            max = Math.max(max, Math.abs((double)expected[i] - actual[i]));
        }
        return max;
    }
}
