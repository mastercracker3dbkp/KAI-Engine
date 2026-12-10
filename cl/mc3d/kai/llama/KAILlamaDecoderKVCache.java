package cl.mc3d.kai.llama;

import java.util.Objects;

/**
 * KV cache multi-layer de un decoder Llama.
 *
 * <p>V6.35.0 introduced shared off-heap host storage. V6.36.0 adds GPU-primary
 * contexts whose CUDA buffers own K/V while the shared host provider remains a
 * lazy, growable failover surface.</p>
 */
public final class KAILlamaDecoderKVCache implements AutoCloseable {

    private final KAILlamaBlockKVCache[] layers;
    private final int capacity;
    private final int kvHeadCount;
    private final int headDim;
    private final KAIKVCacheProvider provider;
    private final KAIKVCacheProvider.KAIKVCacheEstimate estimate;
    private final boolean gpuPrimary;
    private boolean closed;

    public KAILlamaDecoderKVCache(
            int layerCount,
            int capacity,
            int kvHeadCount,
            int headDim) {
        this(layerCount, capacity, kvHeadCount, headDim, KAIKVCacheProvider.systemDefault(), false);
    }

    public KAILlamaDecoderKVCache(
            int layerCount,
            int capacity,
            int kvHeadCount,
            int headDim,
            KAIKVCacheProvider provider) {
        this(layerCount, capacity, kvHeadCount, headDim, provider, false);
    }

    public KAILlamaDecoderKVCache(
            int layerCount,
            int capacity,
            int kvHeadCount,
            int headDim,
            KAIKVCacheProvider provider,
            boolean gpuPrimary) {
        if (layerCount <= 0 || capacity <= 0 || kvHeadCount <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("invalid decoder KV cache dimensions");
        }
        this.capacity = capacity;
        this.kvHeadCount = kvHeadCount;
        this.headDim = headDim;
        this.provider = Objects.requireNonNull(provider, "provider");
        this.gpuPrimary = gpuPrimary;
        this.estimate = KAIKVCacheProvider.estimateF32(layerCount, capacity, kvHeadCount, headDim);
        this.layers = new KAILlamaBlockKVCache[layerCount];
        int allocated = 0;
        try {
            for (; allocated < layerCount; allocated++) {
                layers[allocated] = new KAILlamaBlockKVCache(
                        capacity, kvHeadCount, headDim, provider, gpuPrimary);
            }
        } catch (Throwable failure) {
            for (int i = 0; i < allocated; i++) {
                try { layers[i].close(); } catch (Throwable ignored) { }
            }
            try { provider.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }

    public static KAILlamaDecoderKVCache forWeights(
            KAILlamaDecoderWeights weights,
            int capacity) {
        Objects.requireNonNull(weights, "weights");
        return new KAILlamaDecoderKVCache(
                weights.layerCount(), capacity,
                weights.kvHeadCount(), weights.headDim());
    }

    /** GPU-primary decoder cache: CUDA owns K/V; host storage grows only on CPU use. */
    public static KAILlamaDecoderKVCache gpuPrimary(
            int layerCount, int capacity, int kvHeadCount, int headDim) {
        return new KAILlamaDecoderKVCache(
                layerCount, capacity, kvHeadCount, headDim,
                KAIKVCacheProvider.growableOffHeapF32(), true);
    }

    public int layerCount() { ensureOpen(); return layers.length; }
    public int capacity() { ensureOpen(); return capacity; }
    public int kvHeadCount() { ensureOpen(); return kvHeadCount; }
    public int headDim() { ensureOpen(); return headDim; }
    public String storageProvider() { ensureOpen(); return provider.name(); }
    public boolean offHeap() { ensureOpen(); return provider.offHeap(); }
    public boolean gpuPrimary() { ensureOpen(); return gpuPrimary; }
    public boolean hostMirrorComplete() {
        ensureOpen();
        for (KAILlamaBlockKVCache layer : layers) if (!layer.hostMirrorComplete()) return false;
        return true;
    }
    public int hostValidPositions() {
        ensureOpen();
        int valid = layers[0].hostValidPositions();
        for (int i=1;i<layers.length;i++) valid=Math.min(valid,layers[i].hostValidPositions());
        return valid;
    }
    public long nativeBytesAllocated() { ensureOpen(); return provider.nativeBytesAllocated(); }
    public long heapBytesAllocated() { ensureOpen(); return provider.heapBytesAllocated(); }
    public KAIKVCacheProvider.KAIKVCacheEstimate estimate() { ensureOpen(); return estimate; }

    public KAILlamaBlockKVCache layer(int index) {
        ensureOpen();
        return layers[index];
    }

    /** Posición lógica comprometida por todas las capas. */
    public int usedPositions() {
        ensureOpen();
        int used = layers[0].usedPositions();
        for (int i = 1; i < layers.length; i++) {
            if (layers[i].usedPositions() != used) {
                throw new IllegalStateException(
                        "per-layer KV cache desynchronized: layer0=" + used
                        + " layer" + i + "=" + layers[i].usedPositions());
            }
        }
        return used;
    }

    public int[] usedPositionsByLayer() {
        ensureOpen();
        int[] out = new int[layers.length];
        for (int i = 0; i < layers.length; i++) out[i] = layers[i].usedPositions();
        return out;
    }

    public void clear() {
        ensureOpen();
        for (KAILlamaBlockKVCache layer : layers) layer.clear();
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (KAILlamaBlockKVCache layer : layers) {
            if (layer != null) {
                try { layer.close(); } catch (Throwable ignored) { }
            }
        }
        provider.close();
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("decoder KV cache is closed");
    }
}
