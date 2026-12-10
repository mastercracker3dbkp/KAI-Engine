package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFlashWarp;
import java.util.Arrays;
import java.util.Locale;

/**
 * Independent, opt-in physical Flash-vs-matrix certification. No production
 * context, properties or inference state is promoted by this main().
 * Execute on the target NVIDIA GPU with Java 25/native access permitted.
 */
public final class KAICudaFlashWarpProbe {
    private KAICudaFlashWarpProbe() { }

    public static void main(String[] args) {
        if (!Boolean.getBoolean("kai.cuda.flash.probe.enabled")) {
            System.out.println("KAI-FLASH-WARP-PROBE SKIP: -Dkai.cuda.flash.probe.enabled=true required");
            return;
        }
        try (PhoenixCudaF32Primitives cuda = PhoenixCudaF32Primitives.open();
             PhoenixCudaFp16KvExperimental fp16 = PhoenixCudaFp16KvExperimental.open(cuda);
             PhoenixCudaFlashWarp flash = PhoenixCudaFlashWarp.open(cuda)) {
            for (int[] shape : new int[][]{
                    {0, 8, 64, 8, 2},   // causal prefix
                    {63, 1, 128, 32, 8},// nonzero-position decode
                    {96, 16, 256, 32, 8},// prefilling a microbatch
                    {128, 32, 384, 32, 8}}) {
                run(cuda, fp16, flash, shape[0], shape[1], shape[2], shape[3], shape[4]);
            }
            System.out.println("[KAI-FLASH-WARP-PROBE] all causal shapes PASS");
        }
    }

    private static void run(PhoenixCudaF32Primitives cuda, PhoenixCudaFp16KvExperimental fp16,
            PhoenixCudaFlashWarp flash, int start, int batch, int capacity, int qHeads, int kvHeads) {
        final int dim = 128, fill = start + batch;
        float[] k = new float[fill * kvHeads * dim], v = new float[k.length];
        float[] q = new float[batch * qHeads * dim];
        for (int i=0;i<k.length;i++) {
            k[i] = (float)Math.sin((i+1)*.039)*.18f;
            v[i] = (float)Math.cos((i+3)*.053)*.16f;
        }
        for (int i=0;i<q.length;i++) q[i] = (float)Math.sin((i+5)*.027)*.20f;
        short[] hk = new short[capacity*kvHeads*dim], hv = new short[hk.length];
        KAICudaAttentionReference.append(hk, hv, k, v, 0, fill, capacity, kvHeads, dim);
        float[] reference = KAICudaAttentionReference.attentionFp16Online(
                q, hk, hv, start, batch, capacity, qHeads, kvHeads, dim);
        long freeBefore = cuda.deviceMemoryBytes()[0];
        try (PhoenixCudaF32Primitives.Buffer query = cuda.upload(q);
             PhoenixCudaF32Primitives.Buffer keys = cuda.upload(k);
             PhoenixCudaF32Primitives.Buffer values = cuda.upload(v);
             PhoenixCudaF32Primitives.Buffer kk = fp16.allocateKvHalf(kvHeads,capacity,dim);
             PhoenixCudaF32Primitives.Buffer vv = fp16.allocateKvHalf(kvHeads,capacity,dim);
             PhoenixCudaF32Primitives.Buffer outFlash = cuda.allocateFloats(q.length);
             PhoenixCudaF32Primitives.Buffer outMatrix = cuda.allocateFloats(q.length)) {
            fp16.appendBatch(keys, values, kk, vv, 0, fill, capacity, kvHeads, dim);
            cuda.synchronize();
            long flashOnlyFree = cuda.deviceMemoryBytes()[0];
            // Baseline matrices are allocated AFTER Flash's allocation-free attention.
            try (PhoenixCudaF32Primitives.Buffer scores = cuda.allocateFloats(batch*qHeads*capacity);
                 PhoenixCudaF32Primitives.Buffer probs = cuda.allocateFloats(batch*qHeads*capacity)) {
                long matrixFree = cuda.deviceMemoryBytes()[0];
                long[] flashTimes = new long[7], matrixTimes = new long[7];
                for (int iter = 0; iter < 9; iter++) {
                    boolean flashFirst = (iter & 1) == 0;
                    for (int pass = 0; pass < 2; pass++) {
                        boolean isFlash = (pass == 0) == flashFirst;
                        long t = System.nanoTime();
                        if (isFlash) flash.causalGqa(query,kk,vv,outFlash,start,batch,capacity,qHeads,kvHeads,dim);
                        else fp16.matrixCausalGqa(query,kk,vv,scores,probs,outMatrix,
                                start,batch,capacity,qHeads,kvHeads,dim);
                        cuda.synchronize();
                        if (iter >= 2) {
                            if (isFlash) flashTimes[iter-2] = System.nanoTime()-t;
                            else matrixTimes[iter-2] = System.nanoTime()-t;
                        }
                    }
                }
                float[] actualFlash = cuda.download(outFlash,q.length);
                float[] actualMatrix = cuda.download(outMatrix,q.length);
                double flashAbs = maxAbs(reference,actualFlash);
                double matrixAbs = maxAbs(reference,actualMatrix);
                double delta = maxAbs(actualMatrix,actualFlash);
                if (flashAbs > 0.003 || matrixAbs > 0.003 || delta > 0.003)
                    throw new AssertionError("CUDA parity fail: flash="+flashAbs+" matrix="+matrixAbs+" delta="+delta);
                Arrays.sort(flashTimes); Arrays.sort(matrixTimes);
                double ratio = matrixTimes[3] > 0 ? flashTimes[3]/(double)matrixTimes[3] : Double.POSITIVE_INFINITY;
                System.out.printf(Locale.ROOT,
                        "[KAI-FLASH-WARP-AB] PASS start=%d batch=%d capacity=%d qHeads=%d kvHeads=%d "
                        +"flashMs=%.3f matrixMs=%.3f flashOverMatrix=%.4fx flashAbs=%.8f matrixAbs=%.8f "
                        +"savedScratchMiB=%.3f freeBeforeMiB=%.1f freeFlashMiB=%.1f freeMatrixMiB=%.1f selected=NONE_PROBE_ONLY%n",
                        start,batch,capacity,qHeads,kvHeads,flashTimes[3]/1e6,matrixTimes[3]/1e6,ratio,
                        flashAbs,matrixAbs,KAICudaFlashPolicy.savedScoreWorkspaceBytes(batch,qHeads,capacity)/1048576.0,
                        freeBefore/1048576.0,flashOnlyFree/1048576.0,matrixFree/1048576.0);
            }
        }
    }

    private static double maxAbs(float[] expected,float[] got) {
        if (expected.length != got.length) throw new AssertionError("shape mismatch");
        double max = 0.0;
        for (int i=0;i<expected.length;i++) {
            if (!Float.isFinite(got[i])) throw new AssertionError("nonfinite output at " + i);
            max = Math.max(max,Math.abs((double)expected[i] - got[i]));
        }
        return max;
    }
}
