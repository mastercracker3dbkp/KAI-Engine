package cl.mc3d.kai.llama;

import java.util.Arrays;

/**
 * CPU-only reproducible regression of streaming causal attention. Covers
 * text-length, image-token and multi-frame-token sequence shapes, chunked
 * prefill, decode continuation and FP16 KV layouts. It does NOT run CUDA,
 * a vision encoder, or a real model.
 */
public final class KAICudaFlashSequenceSelfTest {
    private KAICudaFlashSequenceSelfTest() { }

    public static void main(String[] args) {
        int cases = 0;
        for (KAICudaFlashSequenceFixtures.Scenario scenario : KAICudaFlashSequenceFixtures.scenarios()) {
            int kh = scenario.kvHeads(), qh = scenario.qHeads(), n = scenario.tokens();
            int capacity = scenario.capacity(), dim = 128;
            short[] allK = new short[kh * capacity * dim], allV = new short[allK.length];
            short[] chunkK = new short[allK.length], chunkV = new short[allK.length];
            float[] k = KAICudaFlashSequenceFixtures.kv(scenario, 0, n, false);
            float[] v = KAICudaFlashSequenceFixtures.kv(scenario, 0, n, true);
            KAICudaAttentionReference.append(allK, allV, k, v, 0, n, capacity, kh, dim);
            float[] entire = KAICudaAttentionReference.attentionFp16Online(
                    KAICudaFlashSequenceFixtures.q(scenario, 0, n), allK, allV,
                    0, n, capacity, qh, kh, dim);
            int offset = 0;
            float[] reconstructed = new float[entire.length];
            for (int batch : scenario.chunks()) {
                float[] qb = KAICudaFlashSequenceFixtures.q(scenario, offset, batch);
                float[] kb = KAICudaFlashSequenceFixtures.kv(scenario, offset, batch, false);
                float[] vb = KAICudaFlashSequenceFixtures.kv(scenario, offset, batch, true);
                KAICudaAttentionReference.append(chunkK, chunkV, kb, vb,
                        offset, batch, capacity, kh, dim);
                float[] local = KAICudaAttentionReference.attentionFp16Online(qb, chunkK, chunkV,
                        offset, batch, capacity, qh, kh, dim);
                System.arraycopy(local, 0, reconstructed, offset * qh * dim, local.length);
                offset += batch;
                cases++;
            }
            check(offset == n, "all positions consumed"); cases++;
            check(Arrays.equals(allK, chunkK) && Arrays.equals(allV, chunkV),
                    "FP16 K/V stream must be independent of chunk boundaries: " + scenario.label()); cases++;
            double diff = KAICudaFlashSequenceFixtures.maxAbs(entire, reconstructed);
            check(diff <= 1e-6, "causal outputs differ for " + scenario.label() + " diff=" + diff); cases++;
            check(KAICudaFlashPolicy.eligible(true, false, qh, kh, dim), "geometry eligibility"); cases++;
            long bytes = KAICudaFlashPolicy.savedScoreWorkspaceBytes(
                    scenario.chunks()[0], qh, capacity);
            check(bytes > 0, "positive flash scratch reduction"); cases++;
            System.out.println("[KAI-FLASH-SEQUENCE-CPU] PASS scenario=" + scenario.label()
                    + " tokens=" + n + " segments=" + scenario.chunks().length
                    + " streamMaxAbs=" + diff + " avoidsMatrixScratchBytes=" + bytes);
        }
        check(!KAICudaFlashPolicy.eligible(false, false, 8, 2, 128), "default-disabled semantics"); cases++;
        check(!KAICudaFlashPolicy.eligible(true, true, 8, 2, 128), "explicit-disable fallback"); cases++;
        check(!KAICudaFlashPolicy.eligible(true, false, 8, 2, 64), "invalid geometry fallback"); cases++;
        try {
            new KAICudaFlashSequenceFixtures.Scenario("bad", 3, 8, 8, 2, new int[]{2, 2}, 0);
            throw new AssertionError("invalid partition accepted");
        } catch (IllegalArgumentException expected) { cases++; }
        System.out.println("KAICudaFlashSequenceSelfTest PASS cases=" + cases);
    }

    private static void check(boolean valid, String label) {
        if (!valid) throw new AssertionError(label);
    }
}
