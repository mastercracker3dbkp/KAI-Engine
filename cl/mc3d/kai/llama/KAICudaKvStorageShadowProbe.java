package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 full-model persistent KV GPU storage lifecycle shadow probe. */
public final class KAICudaKvStorageShadowProbe {
    private KAICudaKvStorageShadowProbe() { }

    public static boolean run(KAILlamaModel model) {
        System.setProperty("kai.cuda.kv.storage.shadow.certified", "false");
        if (model == null) return false;
        KAICudaLegacyAttentionDiagnosticGate.Decision architecture =
                KAICudaLegacyAttentionDiagnosticGate.inspect(model);
        if (!architecture.supported()) {
            System.out.println("[KAI-CUDA-KV-STORAGE] RESULT=SKIP reason=" + architecture.reason()
                    + " authority=NONE production=false");
            return false;
        }
        KAILlamaArchitectureConfig config = KAILlamaArchitectureConfig.fromModel(model);
        int width = Math.multiplyExact(config.kvHeadCount(), config.headDim());
        int positions = Math.min(64, Math.max(1, config.contextTrain()));
        int layerStride = Math.multiplyExact(width, positions);
        int elements = Math.multiplyExact(config.layerCount(), layerStride);
        Random random = new Random(0x62257AL);
        float[] k = new float[elements], v = new float[elements];
        for (int i=0;i<elements;i++) { k[i]=(random.nextFloat()-0.5f)*2f; v[i]=(random.nextFloat()-0.5f)*2f; }
        try (PhoenixCudaF32Primitives cuda = PhoenixCudaF32Primitives.open();
             PhoenixCudaF32Primitives.Buffer dk = cuda.allocateFloats(elements);
             PhoenixCudaF32Primitives.Buffer dv = cuda.allocateFloats(elements)) {
            long t = System.nanoTime();
            cuda.copyFrom(k, dk); cuda.copyFrom(v, dv);
            float[] kr = cuda.download(dk, elements); float[] vr = cuda.download(dv, elements);
            double ms=(System.nanoTime()-t)/1e6;
            double maxAbs=0.0;
            for(int i=0;i<elements;i++){maxAbs=Math.max(maxAbs,Math.abs(kr[i]-k[i]));maxAbs=Math.max(maxAbs,Math.abs(vr[i]-v[i]));}
            boolean pass=maxAbs==0.0;
            System.setProperty("kai.cuda.kv.storage.shadow.certified",Boolean.toString(pass));
            System.setProperty("kai.cuda.kv.storage.shadow.width",Integer.toString(width));
            System.setProperty("kai.cuda.kv.storage.shadow.positions",Integer.toString(positions));
            System.setProperty("kai.cuda.kv.storage.shadow.bytes",Long.toString((long)elements*Float.BYTES*2L));
            System.setProperty("kai.cuda.kv.storage.shadow.layerStrideElements",Integer.toString(layerStride));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-KV-STORAGE] scope=FULL_MODEL layers=%d kvHeads=%d headDim=%d width=%d positions=%d layerStride=%d bytes=%d roundTripMs=%.3f maxAbs=%.9g RESULT=%s authority=SHADOW_ONLY%n",
                    config.layerCount(),config.kvHeadCount(),config.headDim(),width,positions,layerStride,
                    (long)elements*Float.BYTES*2L,ms,maxAbs,pass?"PASS":"REJECT");
            return pass;
        } catch(Throwable failure) {
            System.out.println("[KAI-CUDA-KV-STORAGE] RESULT=UNAVAILABLE reason="+rootMessage(failure));
            return false;
        }
    }
    private static String rootMessage(Throwable failure){Throwable r=failure;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
}
