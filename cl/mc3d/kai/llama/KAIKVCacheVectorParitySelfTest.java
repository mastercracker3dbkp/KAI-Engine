package cl.mc3d.kai.llama;

/** Certifies CPU Vector API parity between heap and native KV storage. */
public final class KAIKVCacheVectorParitySelfTest {
    private KAIKVCacheVectorParitySelfTest() { }

    public static void main(String[] args) {
        KAIKVCacheProvider nativeProvider = KAIKVCacheProvider.offHeapF32();
        KAIKVCacheProvider heapProvider = KAIKVCacheProvider.heapF32();
        KAILlamaBlockKVCache nativeCache = new KAILlamaBlockKVCache(4, 1, 4, nativeProvider);
        KAILlamaBlockKVCache heapCache = new KAILlamaBlockKVCache(4, 1, 4, heapProvider);
        try {
            float[][] ks = {{1,0,0,0},{0,1,0,0}};
            float[][] vs = {{1,2,3,4},{4,3,2,1}};
            for (int i=0;i<2;i++) {
                nativeCache.append(i,ks[i],vs[i]);
                heapCache.append(i,ks[i],vs[i]);
            }
            float[][] q = {{1,1,0,0}};
            KAILlamaCausalGqaCpuTensorEngine.Result a =
                    KAILlamaCausalGqaCpuTensorEngine.execute(q, 1, nativeCache, 1, 1, 4);
            KAILlamaCausalGqaCpuTensorEngine.Result b =
                    KAILlamaCausalGqaCpuTensorEngine.execute(q, 1, heapCache, 1, 1, 4);
            float[] av=a.output()[0], bv=b.output()[0];
            for (int i=0;i<av.length;i++) {
                if (Math.abs(av[i]-bv[i]) > 1e-6f) {
                    throw new AssertionError("native/heap vector parity at " + i + ": " + av[i] + " vs " + bv[i]);
                }
            }
            System.out.println("KAIKVCacheVectorParitySelfTest PASS V6.35.0"
                    + " vectorBits=" + KAILlamaCausalGqaCpuTensorEngine.vectorBits());
        } finally {
            nativeCache.close();
            heapCache.close();
            nativeProvider.close();
            heapProvider.close();
        }
    }
}
