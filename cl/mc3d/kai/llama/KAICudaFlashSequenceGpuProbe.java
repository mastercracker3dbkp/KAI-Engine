package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFlashWarp;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import java.util.Locale;

/**
 * Manual physical CUDA/PTX sequence test. Runs Flash, matrix FP16 and CPU
 * reference over the SAME streaming KV, with chunked prefill and subsequent
 * single-token continuations. No production model or vision encoder is used.
 *
 * java -Dkai.cuda.flash.sequenceProbe.enabled=true ...
 *      cl.mc3d.kai.llama.KAICudaFlashSequenceGpuProbe
 */
public final class KAICudaFlashSequenceGpuProbe {
    private KAICudaFlashSequenceGpuProbe() { }

    public static void main(String[] args) {
        if (!Boolean.getBoolean("kai.cuda.flash.sequenceProbe.enabled")) {
            System.out.println("[KAI-FLASH-SEQUENCE-GPU] SKIP: opt-in required");
            return;
        }
        int checks = 0;
        try (PhoenixCudaF32Primitives cuda = PhoenixCudaF32Primitives.open();
             PhoenixCudaFp16KvExperimental half = PhoenixCudaFp16KvExperimental.open(cuda);
             PhoenixCudaFlashWarp flash = PhoenixCudaFlashWarp.open(cuda)) {
            for (KAICudaFlashSequenceFixtures.Scenario s : KAICudaFlashSequenceFixtures.scenarios()) {
                checks += run(cuda, half, flash, s);
            }
        }
        System.out.println("[KAI-FLASH-SEQUENCE-GPU] PASS checks=" + checks + " (physical CUDA)");
    }

    private static int run(PhoenixCudaF32Primitives cuda, PhoenixCudaFp16KvExperimental half,
            PhoenixCudaFlashWarp flash, KAICudaFlashSequenceFixtures.Scenario scenario) {
        int cap = scenario.capacity(), qh = scenario.qHeads(), kh = scenario.kvHeads(), dim = 128;
        int offset = 0, checks = 0;
        short[] referenceK = new short[kh * cap * dim], referenceV = new short[referenceK.length];
        long freeBefore = cuda.deviceMemoryBytes()[0];
        try (PhoenixCudaF32Primitives.Buffer kk = half.allocateKvHalf(kh, cap, dim);
             PhoenixCudaF32Primitives.Buffer vv = half.allocateKvHalf(kh, cap, dim)) {
            for (int batch : scenario.chunks()) {
                float[] q = KAICudaFlashSequenceFixtures.q(scenario, offset, batch);
                float[] k = KAICudaFlashSequenceFixtures.kv(scenario, offset, batch, false);
                float[] v = KAICudaFlashSequenceFixtures.kv(scenario, offset, batch, true);
                KAICudaAttentionReference.append(referenceK, referenceV, k, v,
                        offset, batch, cap, kh, dim);
                float[] expected = KAICudaAttentionReference.attentionFp16Online(q,
                        referenceK, referenceV, offset, batch, cap, qh, kh, dim);
                try (PhoenixCudaF32Primitives.Buffer qd = cuda.upload(q);
                     PhoenixCudaF32Primitives.Buffer kd = cuda.upload(k);
                     PhoenixCudaF32Primitives.Buffer vd = cuda.upload(v);
                     PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(batch*qh*cap);
                     PhoenixCudaF32Primitives.Buffer probs = cuda.allocateFloats(batch*qh*cap);
                     PhoenixCudaF32Primitives.Buffer outMatrix = cuda.allocateFloats(q.length);
                     PhoenixCudaF32Primitives.Buffer outFlash = cuda.allocateFloats(q.length)) {
                    half.appendBatch(kd, vd, kk, vv, offset, batch, cap, kh, dim);
                    half.matrixCausalGqa(qd, kk, vv, scores, probs, outMatrix,
                            offset, batch, cap, qh, kh, dim);
                    flash.causalGqa(qd, kk, vv, outFlash, offset, batch, cap, qh, kh, dim);
                    cuda.synchronize();
                    float[] fm = new float[q.length], ff = new float[q.length];
                    cuda.downloadInto(outMatrix, fm, fm.length);
                    cuda.downloadInto(outFlash, ff, ff.length);
                    double errMatrix = KAICudaFlashSequenceFixtures.maxAbs(expected, fm);
                    double errFlash = KAICudaFlashSequenceFixtures.maxAbs(expected, ff);
                    double delta = KAICudaFlashSequenceFixtures.maxAbs(fm, ff);
                    if (errMatrix > 0.003 || errFlash > 0.003 || delta > 0.003)
                        throw new AssertionError("Flash sequence parity: scenario=" + scenario.label()
                                + " position=" + offset + " batch=" + batch
                                + " matrix=" + errMatrix + " flash=" + errFlash + " delta=" + delta);
                    System.out.printf(Locale.ROOT,
                            "[KAI-FLASH-SEQUENCE-GPU] PASS scenario=%s start=%d batch=%d matrixAbs=%.8f flashAbs=%.8f delta=%.8f%n",
                            scenario.label(), offset, batch, errMatrix, errFlash, delta);
                    checks++;
                }
                offset += batch;
            }
            if (offset != scenario.tokens()) throw new AssertionError("incomplete stream");
        }
        // CUDA caching/context overhead is driver-defined: report free memory,
        // do NOT incorrectly assert exact return of all bytes to the driver.
        cuda.synchronize();
        long freeAfter = cuda.deviceMemoryBytes()[0];
        System.out.printf(Locale.ROOT, "[KAI-FLASH-SEQUENCE-GPU] END scenario=%s checks=%d freeBeforeMiB=%.2f freeAfterMiB=%.2f deltaMiB=%.2f%n",
                scenario.label(), checks, freeBefore / 1048576.0,
                freeAfter / 1048576.0, (freeAfter - freeBefore) / 1048576.0);
        return checks;
    }
}
