package cl.mc3d.kai.llama;

/**
 * V6.35.0 regression for native/off-heap LLAMA KV storage.
 */
public final class KAIKVCacheOffHeapSelfTest {
    private KAIKVCacheOffHeapSelfTest() { }

    public static void main(String[] args) {
        System.setProperty("kai.llama.kv.storage", "offheap");

        KAIKVCacheProvider.KAIKVCacheEstimate deepSeek =
                KAIKVCacheProvider.estimateF32(28, 32768, 4, 128);
        require(deepSeek.totalBytes() == 3_758_096_384L,
                "DeepSeek 32K estimate must be 3.5 GiB");

        KAIKVCacheProvider provider = KAIKVCacheProvider.systemDefault();
        KAILlamaDecoderKVCache decoder = new KAILlamaDecoderKVCache(2, 8, 2, 4, provider);
        try {
            require(decoder.offHeap(), "production provider must be off-heap");
            require(decoder.heapBytesAllocated() == 0L, "KV must not reserve Java heap arrays");
            require(decoder.nativeBytesAllocated() == 2L * 8L * 2L * 4L * 2L * Float.BYTES,
                    "native allocation mismatch");

            KAILlamaBlockKVCache block0 = decoder.layer(0);
            float[] k = {1,2,3,4,5,6,7,8};
            float[] v = {8,7,6,5,4,3,2,1};
            block0.append(0, k, v);
            require(block0.keysInternal() == null, "off-heap cache exposed heap K array");
            require(block0.valuesInternal() == null, "off-heap cache exposed heap V array");
            require(block0.keysSegmentInternal() != null, "native K segment missing");
            require(block0.valuesSegmentInternal() != null, "native V segment missing");
            require(block0.key(0, 1, 2) == 7.0f, "K round-trip mismatch");
            require(block0.value(0, 0, 3) == 5.0f, "V round-trip mismatch");

            float[] headMajor = new float[2 * 4 * 4];
            block0.copyKeysHeadMajor(1, 4, headMajor);
            require(headMajor[0] == 1.0f && headMajor[1] == 2.0f,
                    "head-major copy mismatch");
            require(headMajor[16] == 5.0f && headMajor[18] == 7.0f,
                    "second head copy mismatch");

            block0.clear();
            require(block0.usedPositions() == 0, "clear did not reset logical positions");
            block0.append(0, k, v);
            require(block0.key(0, 0, 0) == 1.0f, "reuse after clear failed");
        } finally {
            decoder.close();
        }

        System.out.println("KAIKVCacheOffHeapSelfTest PASS V6.35.0"
                + " deepSeek32kBytes=" + deepSeek.totalBytes()
                + " offHeap=true heapBytes=0");
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
