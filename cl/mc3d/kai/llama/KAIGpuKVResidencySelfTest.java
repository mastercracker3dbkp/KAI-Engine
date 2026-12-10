package cl.mc3d.kai.llama;

/**
 * V6.36.0 regression for GPU-primary KV semantics without requiring a CUDA
 * device.  It certifies the host side of the contract: logical device commits
 * reserve no Java/native host K/V pages, and host fallback grows lazily.
 */
public final class KAIGpuKVResidencySelfTest {
    private KAIGpuKVResidencySelfTest() { }

    public static void main(String[] args) {
        KAIKVCacheProvider.KAIKVCacheEstimate deepSeek =
                KAIKVCacheProvider.estimateF32(28, 32768, 4, 128);
        require(deepSeek.totalBytes() == 3_758_096_384L,
                "DeepSeek 32K KV estimate changed");

        KAILlamaDecoderKVCache gpu = KAILlamaDecoderKVCache.gpuPrimary(2, 128, 2, 4);
        try {
            require(gpu.gpuPrimary(), "cache must be GPU-primary");
            require(gpu.nativeBytesAllocated() == 0L,
                    "GPU-primary cache must start with zero host-native bytes");
            require(gpu.heapBytesAllocated() == 0L,
                    "GPU-primary cache must not reserve Java heap K/V");

            for (int p = 0; p < 32; p++) {
                for (int layer = 0; layer < gpu.layerCount(); layer++) {
                    gpu.layer(layer).appendDeviceResident(p);
                }
            }
            require(gpu.usedPositions() == 32, "device logical commits lost");
            require(gpu.hostValidPositions() == 0,
                    "device commits unexpectedly created a host mirror");
            require(gpu.nativeBytesAllocated() == 0L,
                    "device commits unexpectedly reserved host-native memory");

            boolean unavailable = false;
            try {
                gpu.layer(0).key(0, 0, 0);
            } catch (KAIKVHostMirrorUnavailableException expected) {
                unavailable = true;
            }
            require(unavailable, "device-only KV must fail closed on host read");

            gpu.clear();
            require(gpu.usedPositions() == 0 && gpu.hostValidPositions() == 0,
                    "clear did not reset GPU-primary logical state");
        } finally {
            gpu.close();
        }

        KAIKVCacheProvider growable = KAIKVCacheProvider.growableOffHeapF32();
        KAILlamaDecoderKVCache hybrid = new KAILlamaDecoderKVCache(2, 4096, 2, 4, growable, true);
        try {
            float[] k = {1,2,3,4,5,6,7,8};
            float[] v = {8,7,6,5,4,3,2,1};
            for (int layer = 0; layer < hybrid.layerCount(); layer++) {
                hybrid.layer(layer).append(0, k, v);
            }
            require(hybrid.hostValidPositions() == 1, "CPU prefix was not mirrored");
            require(hybrid.nativeBytesAllocated() > 0L,
                    "growable host mirror did not materialize on CPU write");
            require(hybrid.nativeBytesAllocated() < hybrid.estimate().totalBytes(),
                    "growable host mirror allocated full context capacity");

            for (int layer = 0; layer < hybrid.layerCount(); layer++) {
                hybrid.layer(layer).appendDeviceResident(1);
            }
            require(hybrid.usedPositions() == 2 && hybrid.hostValidPositions() == 1,
                    "hybrid CPU->GPU prefix accounting mismatch");

            boolean replayRequired = false;
            try {
                hybrid.layer(0).append(2, k, v);
            } catch (KAIKVHostMirrorUnavailableException expected) {
                replayRequired = true;
            }
            require(replayRequired,
                    "CPU fallback after device-only history must require replay, not corrupt KV");
        } finally {
            hybrid.close();
        }

        System.out.println("KAIGpuKVResidencySelfTest PASS V6.36.0"
                + " deepSeek32kPlannedVramBytes=" + deepSeek.totalBytes()
                + " initialHostBytes=0 hostMirror=LAZY failClosed=true");
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
