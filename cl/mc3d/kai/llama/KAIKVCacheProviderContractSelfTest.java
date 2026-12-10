package cl.mc3d.kai.llama;

/** Verifies optional heap compatibility without making it the production default. */
public final class KAIKVCacheProviderContractSelfTest {
    private KAIKVCacheProviderContractSelfTest() { }
    public static void main(String[] args) {
        KAIKVCacheProvider provider = KAIKVCacheProvider.heapF32();
        KAILlamaDecoderKVCache decoder = new KAILlamaDecoderKVCache(1, 4, 1, 4, provider);
        try {
            require(!decoder.offHeap(), "heap provider expected");
            require(decoder.nativeBytesAllocated() == 0L, "heap provider native bytes");
            require(decoder.heapBytesAllocated() == 4L * 1L * 4L * 2L * Float.BYTES,
                    "heap byte count");
            float[] k = {1,2,3,4};
            float[] v = {5,6,7,8};
            decoder.layer(0).append(0, k, v);
            require(decoder.layer(0).keysInternal() != null, "heap fast path missing");
        } finally {
            decoder.close();
        }
        System.out.println("KAIKVCacheProviderContractSelfTest PASS V6.35.0");
    }
    private static void require(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }
}
