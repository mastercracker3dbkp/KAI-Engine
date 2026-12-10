package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.util.Objects;

/**
 * KV cache de un bloque Transformer.
 *
 * <p>V6.35.0 moved host K/V outside the Java heap. V6.36.0 allows a block to
 * advance logical positions with CUDA-resident K/V while host storage stays
 * lazy; CPU reads are rejected unless the corresponding host prefix exists.</p>
 */
public final class KAILlamaBlockKVCache implements AutoCloseable {

    private final int capacity;
    private final int kvHeadCount;
    private final int headDim;
    private final int kvSize;
    private final KAIKVCacheProvider provider;
    private final boolean ownsProvider;
    private final KAIKVCacheProvider.FloatStorage keys;
    private final KAIKVCacheProvider.FloatStorage values;
    private int usedPositions;
    /** Prefix that is actually available in host storage. */
    private int hostValidPositions;
    /** True when CUDA/device KV is the preferred authority for this context. */
    private final boolean gpuPrimary;
    private boolean closed;

    public KAILlamaBlockKVCache(int capacity, int kvHeadCount, int headDim) {
        this(capacity, kvHeadCount, headDim, KAIKVCacheProvider.systemDefault(), true, false);
    }

    KAILlamaBlockKVCache(
            int capacity,
            int kvHeadCount,
            int headDim,
            KAIKVCacheProvider provider) {
        this(capacity, kvHeadCount, headDim, provider, false, false);
    }

    KAILlamaBlockKVCache(
            int capacity,
            int kvHeadCount,
            int headDim,
            KAIKVCacheProvider provider,
            boolean gpuPrimary) {
        this(capacity, kvHeadCount, headDim, provider, false, gpuPrimary);
    }

    private KAILlamaBlockKVCache(
            int capacity,
            int kvHeadCount,
            int headDim,
            KAIKVCacheProvider provider,
            boolean ownsProvider,
            boolean gpuPrimary) {
        if (capacity <= 0 || kvHeadCount <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("invalid KV cache dimensions");
        }
        this.capacity = capacity;
        this.kvHeadCount = kvHeadCount;
        this.headDim = headDim;
        this.kvSize = Math.multiplyExact(kvHeadCount, headDim);
        this.provider = Objects.requireNonNull(provider, "provider");
        this.ownsProvider = ownsProvider;
        this.gpuPrimary = gpuPrimary;
        long elements = Math.multiplyExact((long) capacity, (long) kvSize);
        try {
            this.keys = provider.allocateFloats(elements);
            this.values = provider.allocateFloats(elements);
        } catch (Throwable failure) {
            if (ownsProvider) {
                try { provider.close(); } catch (Throwable ignored) { }
            }
            throw failure;
        }
    }

    public int capacity() { ensureOpen(); return capacity; }
    public int kvHeadCount() { ensureOpen(); return kvHeadCount; }
    public int headDim() { ensureOpen(); return headDim; }
    public int usedPositions() { ensureOpen(); return usedPositions; }
    public int hostValidPositions() { ensureOpen(); return hostValidPositions; }
    public boolean hostMirrorComplete() { ensureOpen(); return hostValidPositions == usedPositions; }
    public boolean hostStorageMaterialized() { ensureOpen(); return keys.materialized() || values.materialized(); }
    public boolean gpuPrimary() { ensureOpen(); return gpuPrimary; }
    public boolean offHeap() { ensureOpen(); return provider.offHeap(); }
    public String storageProvider() { return provider.name(); }

    public void append(int position, float[] key, float[] value) {
        ensureOpen();
        if (position != usedPositions) {
            throw new IllegalArgumentException(
                    "KV cache requires contiguous position " + usedPositions + ", got " + position);
        }
        if (position >= capacity) {
            throw new IllegalStateException("KV cache capacity exceeded");
        }
        if (key.length != kvSize || value.length != kvSize) {
            throw new IllegalArgumentException("K/V vector length mismatch");
        }
        if (hostValidPositions != position) {
            throw new KAIKVHostMirrorUnavailableException(
                    "Cannot append CPU KV at position " + position
                    + " because host mirror is valid only through " + hostValidPositions
                    + "; device-resident history must be replayed/restored first");
        }
        long base = Math.multiplyExact((long) position, (long) kvSize);
        keys.copyFrom(key, 0, base, kvSize);
        values.copyFrom(value, 0, base, kvSize);
        usedPositions++;
        hostValidPositions++;
    }

    /**
     * Commit a token whose authoritative K/V was appended directly to CUDA
     * device memory.  No host K/V allocation or D2H mirror is performed.
     */
    void appendDeviceResident(int position) {
        ensureOpen();
        if (position != usedPositions) {
            throw new IllegalArgumentException(
                    "device KV commit requires contiguous position " + usedPositions + ", got " + position);
        }
        if (position >= capacity) throw new IllegalStateException("KV cache capacity exceeded");
        usedPositions++;
    }

    /** Token-end checkpoint append from one packed host staging buffer. */
    void appendPacked(int position, float[] packed, int keyOffset, int valueOffset) {
        ensureOpen();
        if (position != usedPositions) {
            throw new IllegalArgumentException(
                    "KV checkpoint requires contiguous position " + usedPositions + ", got " + position);
        }
        if (position >= capacity || packed == null || keyOffset < 0 || valueOffset < 0
                || keyOffset + kvSize > packed.length || valueOffset + kvSize > packed.length) {
            throw new IllegalArgumentException("invalid packed KV checkpoint geometry");
        }
        if (hostValidPositions != position) {
            throw new KAIKVHostMirrorUnavailableException(
                    "Cannot append packed host KV at position " + position
                    + " because host mirror is valid only through " + hostValidPositions);
        }
        long base = Math.multiplyExact((long) position, (long) kvSize);
        keys.copyFrom(packed, keyOffset, base, kvSize);
        values.copyFrom(packed, valueOffset, base, kvSize);
        usedPositions++;
        hostValidPositions++;
    }

    int kvSize() { ensureOpen(); return kvSize; }

    void requireHostMirrorThrough(int positions) {
        ensureOpen();
        if (positions < 0 || positions > hostValidPositions) {
            throw new KAIKVHostMirrorUnavailableException(
                    "CPU attention requires host KV through " + positions
                    + " but host mirror is valid only through " + hostValidPositions
                    + " (deviceUsed=" + usedPositions + ")");
        }
    }

    /** Heap fast-path used by the vector CPU engine when explicitly selected. */
    float[] keysInternal() { ensureOpen(); return keys.heapArrayOrNull(); }
    float[] valuesInternal() { ensureOpen(); return values.heapArrayOrNull(); }

    /** Native/off-heap fast-path used by the vector CPU engine. */
    MemorySegment keysSegmentInternal() { ensureOpen(); return keys.segmentOrNull(); }
    MemorySegment valuesSegmentInternal() { ensureOpen(); return values.segmentOrNull(); }

    float key(int position, int kvHead, int component) {
        ensureOpen();
        requireHostPosition(position);
        return keys.get(index(position, kvHead, component));
    }

    float value(int position, int kvHead, int component) {
        ensureOpen();
        requireHostPosition(position);
        return values.get(index(position, kvHead, component));
    }

    void copyKeysHeadMajor(int positions, int capacityStride, float[] destination) {
        copyHeadMajor(keys, positions, capacityStride, destination);
    }

    void copyValuesHeadMajor(int positions, int capacityStride, float[] destination) {
        copyHeadMajor(values, positions, capacityStride, destination);
    }

    private void copyHeadMajor(
            KAIKVCacheProvider.FloatStorage source,
            int positions,
            int capacityStride,
            float[] destination) {
        ensureOpen();
        if (positions < 0 || positions > usedPositions || capacityStride < positions) {
            throw new IllegalArgumentException("invalid KV snapshot geometry");
        }
        if (positions > hostValidPositions) {
            throw new KAIKVHostMirrorUnavailableException(
                    "Host KV snapshot requested through " + positions
                    + " but mirror is valid only through " + hostValidPositions);
        }
        int needed = Math.multiplyExact(Math.multiplyExact(kvHeadCount, capacityStride), headDim);
        if (destination == null || destination.length < needed) {
            throw new IllegalArgumentException("KV snapshot destination too small");
        }
        java.util.Arrays.fill(destination, 0.0f);
        for (int h = 0; h < kvHeadCount; h++) {
            for (int t = 0; t < positions; t++) {
                long src = Math.addExact(
                        Math.multiplyExact((long) t, (long) kvSize),
                        Math.multiplyExact((long) h, (long) headDim));
                int dst = (h * capacityStride + t) * headDim;
                source.copyTo(src, destination, dst, headDim);
            }
        }
    }

    /**
     * Reset only memory that has actually been committed by this conversation.
     * This avoids touching a multi-gigabyte 32K cache after a short prompt.
     */
    public void clear() {
        ensureOpen();
        if (hostValidPositions > 0) {
            long elements = Math.multiplyExact((long) hostValidPositions, (long) kvSize);
            keys.clear(0L, elements);
            values.clear(0L, elements);
        }
        usedPositions = 0;
        hostValidPositions = 0;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        usedPositions = 0;
        hostValidPositions = 0;
        if (ownsProvider) {
            provider.close();
        }
    }

    private long index(int position, int kvHead, int component) {
        if (position < 0 || position >= usedPositions) {
            throw new IndexOutOfBoundsException("KV position=" + position);
        }
        if (kvHead < 0 || kvHead >= kvHeadCount) {
            throw new IndexOutOfBoundsException("KV head=" + kvHead);
        }
        if (component < 0 || component >= headDim) {
            throw new IndexOutOfBoundsException("KV component=" + component);
        }
        return Math.addExact(
                Math.addExact(
                        Math.multiplyExact((long) position, (long) kvSize),
                        Math.multiplyExact((long) kvHead, (long) headDim)),
                (long) component);
    }

    private void requireHostPosition(int position) {
        if (position < 0 || position >= hostValidPositions) {
            throw new KAIKVHostMirrorUnavailableException(
                    "KV position " + position + " is device-resident only; host mirror validThrough="
                    + hostValidPositions + " used=" + usedPositions);
        }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("KV block cache is closed");
    }
}
