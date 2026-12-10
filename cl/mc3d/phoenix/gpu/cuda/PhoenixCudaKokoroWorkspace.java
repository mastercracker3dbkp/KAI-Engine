package cl.mc3d.phoenix.gpu.cuda;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Resident VRAM workspace for one Kokoro CUDA session.
 *
 * <p>v6.46.0 separates immutable weights, legacy persistent activations, and
 * liveness-managed pooled activations. AVVA owns graph liveness and calls
 * {@link #acquireActivation(String, int)} / {@link #releaseActivation(String)}
 * at last-consumer boundaries. Released buffers remain resident in a best-fit
 * pool and are reused by later tensors, so physical VRAM tracks peak live
 * workspace rather than the historical number of graph activations.</p>
 */
public final class PhoenixCudaKokoroWorkspace implements AutoCloseable {
    public enum Kind { WEIGHT, LEGACY_ACTIVATION, POOLED_ACTIVATION }

    private static final String PREFIX = "[KAI-KOKORO-CUDA-WORKSPACE]";

    private static final class Entry {
        final Kind kind;
        final String name;
        PhoenixCudaBuffer buffer;
        int elements;

        Entry(Kind kind, String name, PhoenixCudaBuffer buffer, int elements) {
            this.kind = kind;
            this.name = name;
            this.buffer = buffer;
            this.elements = elements;
        }
    }

    private static final class Slot {
        final long id;
        PhoenixCudaBuffer buffer;
        int capacityElements;
        String liveKey;
        int requestedElements;

        Slot(long id, PhoenixCudaBuffer buffer, int capacityElements) {
            this.id = id;
            this.buffer = buffer;
            this.capacityElements = capacityElements;
        }

        boolean live() { return liveKey != null; }
        long capacityBytes() { return buffer == null ? 0L : buffer.byteSize(); }
        long liveBytes() { return live() ? (long) requestedElements * Float.BYTES : 0L; }
    }

    private final PhoenixCudaKokoroOps ops;
    private final LinkedHashMap<String, Entry> persistent = new LinkedHashMap<>();
    private final LinkedHashMap<String, Slot> live = new LinkedHashMap<>();
    private final List<Slot> pool = new ArrayList<>();

    private long nextSlotId = 1L;
    private long pooledAllocations;
    private long pooledGrows;
    private long pooledReuses;
    private long pooledReleases;
    private long pooledTrims;
    private int peakLiveActivations;
    private long peakLiveBytes;
    private long peakPooledResidentBytes;

    private long requestAllocations;
    private long requestGrows;
    private long requestReuses;
    private long requestReleases;
    private int requestPeakLiveActivations;
    private long requestPeakLiveBytes;
    private long requestPeakPooledResidentBytes;
    private String requestId = "none";

    private boolean closed;

    PhoenixCudaKokoroWorkspace(PhoenixCudaKokoroOps ops) {
        this.ops = ops;
    }

    /** Uploads an immutable model weight once and reuses it by tensor key. */
    public synchronized PhoenixCudaBuffer residentWeight(String key, float[] values) {
        ensureOpen();
        String name = normalize(key);
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException("Kokoro resident weight is empty: " + name);
        }
        Entry existing = persistent.get(name);
        if (existing != null) {
            if (existing.kind != Kind.WEIGHT || existing.elements != values.length) {
                throw new IllegalStateException("Kokoro resident weight key collision: " + name);
            }
            return existing.buffer;
        }
        PhoenixCudaBuffer buffer = ops.upload(values);
        persistent.put(name, new Entry(Kind.WEIGHT, name, buffer, values.length));
        PhoenixCudaKokoroTrace.log(PREFIX, "WEIGHT_ALLOC",
                "key", name, "elements", values.length, "bytes", buffer.byteSize(),
                "weightMiB", mib(weightBytes()));
        return buffer;
    }

    /**
     * Legacy persistent activation API retained for v6.43/v6.44/v6.35 AVVA
     * compatibility. These buffers are intentionally not pooled; new graph
     * code must use acquire/release below.
     */
    public synchronized PhoenixCudaBuffer activation(String key, int elements) {
        ensureOpen();
        String name = normalize(key);
        requireElements(elements);
        Entry existing = persistent.get(name);
        if (existing != null) {
            if (existing.kind != Kind.LEGACY_ACTIVATION) {
                throw new IllegalStateException("Kokoro activation/weight key collision: " + name);
            }
            if (existing.elements >= elements && existing.buffer.resident()) return existing.buffer;
            long before = existing.buffer.byteSize();
            existing.buffer.close();
            existing.buffer = ops.allocateFloats(elements);
            existing.elements = elements;
            PhoenixCudaKokoroTrace.log(PREFIX, "LEGACY_GROW",
                    "key", name, "beforeBytes", before, "afterBytes", existing.buffer.byteSize());
            return existing.buffer;
        }
        PhoenixCudaBuffer buffer = ops.allocateFloats(elements);
        persistent.put(name, new Entry(Kind.LEGACY_ACTIVATION, name, buffer, elements));
        PhoenixCudaKokoroTrace.log(PREFIX, "LEGACY_ALLOC",
                "key", name, "elements", elements, "bytes", buffer.byteSize());
        return buffer;
    }

    /** Starts per-request workspace accounting. No live pooled tensor may leak across requests. */
    public synchronized void beginRequest(String id) {
        ensureOpen();
        if (!live.isEmpty()) {
            throw new IllegalStateException("Kokoro CUDA pooled activations still live at request begin: " + live.keySet());
        }
        requestId = id == null || id.isBlank() ? "none" : id.trim();
        requestAllocations = 0L;
        requestGrows = 0L;
        requestReuses = 0L;
        requestReleases = 0L;
        requestPeakLiveActivations = 0;
        requestPeakLiveBytes = 0L;
        requestPeakPooledResidentBytes = pooledResidentBytes();
        PhoenixCudaKokoroTrace.log(PREFIX, "REQUEST_BEGIN",
                "request", requestId, "pooledBuffers", pool.size(),
                "pooledResidentMiB", mib(pooledResidentBytes()), "weightMiB", mib(weightBytes()));
    }

    /**
     * Acquires a liveness-managed activation buffer. The pool uses best-fit
     * reuse; when no fitting slot exists it grows one free slot before adding
     * another physical allocation. This bounds buffer count to peak liveness.
     */
    public synchronized PhoenixCudaBuffer acquireActivation(String key, int elements) {
        ensureOpen();
        String name = normalize(key);
        requireElements(elements);
        if (live.containsKey(name)) {
            throw new IllegalStateException("Kokoro CUDA activation already live: " + name);
        }
        if (persistent.containsKey(name)) {
            throw new IllegalStateException("Kokoro CUDA pooled/persistent key collision: " + name);
        }

        Slot selected = null;
        for (Slot slot : pool) {
            if (!slot.live() && slot.buffer != null && slot.buffer.resident()
                    && slot.capacityElements >= elements
                    && (selected == null || slot.capacityElements < selected.capacityElements)) {
                selected = slot;
            }
        }

        if (selected != null) {
            pooledReuses++;
            requestReuses++;
            PhoenixCudaKokoroTrace.detail(PREFIX, "REUSE",
                    "request", requestId, "key", name, "slot", selected.id,
                    "requested", elements, "capacity", selected.capacityElements);
        } else {
            Slot grow = null;
            for (Slot slot : pool) {
                if (!slot.live() && slot.buffer != null && slot.buffer.resident()
                        && (grow == null || slot.capacityElements > grow.capacityElements)) {
                    grow = slot;
                }
            }
            if (grow != null) {
                long before = grow.capacityBytes();
                try { grow.buffer.close(); } catch (Throwable ignored) { }
                grow.buffer = null;
                grow.capacityElements = 0;
                try {
                    grow.buffer = ops.allocateFloats(elements);
                    grow.capacityElements = elements;
                } catch (Throwable failure) {
                    pool.remove(grow);
                    throw failure;
                }
                selected = grow;
                pooledGrows++;
                requestGrows++;
                PhoenixCudaKokoroTrace.log(PREFIX, "GROW",
                        "request", requestId, "slot", grow.id, "key", name,
                        "beforeBytes", before, "afterBytes", grow.capacityBytes());
            } else {
                PhoenixCudaBuffer buffer = ops.allocateFloats(elements);
                selected = new Slot(nextSlotId++, buffer, elements);
                pool.add(selected);
                pooledAllocations++;
                requestAllocations++;
                PhoenixCudaKokoroTrace.log(PREFIX, "ALLOC",
                        "request", requestId, "slot", selected.id, "key", name,
                        "elements", elements, "bytes", buffer.byteSize(), "poolBuffers", pool.size());
            }
        }

        selected.liveKey = name;
        selected.requestedElements = elements;
        live.put(name, selected);
        updatePeaks();
        return selected.buffer;
    }

    /** Releases the logical activation at its last consumer; VRAM stays pooled for reuse. */
    public synchronized void releaseActivation(String key) {
        ensureOpen();
        String name = normalize(key);
        Slot slot = live.remove(name);
        if (slot == null) {
            throw new IllegalStateException("Kokoro CUDA activation is not live: " + name);
        }
        slot.liveKey = null;
        slot.requestedElements = 0;
        pooledReleases++;
        requestReleases++;
        PhoenixCudaKokoroTrace.detail(PREFIX, "RELEASE",
                "request", requestId, "key", name, "slot", slot.id,
                "live", live.size(), "free", freePooledBuffers());
    }

    /** Fallback/error cleanup: releases all logical leases without freeing pooled VRAM. */
    public synchronized void releaseAllActivations() {
        ensureOpen();
        if (live.isEmpty()) return;
        int released = live.size();
        for (Slot slot : live.values()) {
            slot.liveKey = null;
            slot.requestedElements = 0;
        }
        live.clear();
        pooledReleases += released;
        requestReleases += released;
        PhoenixCudaKokoroTrace.log(PREFIX, "RELEASE_ALL",
                "request", requestId, "released", released, "pooledBuffers", pool.size());
    }

    /**
     * Closes free pooled allocations until retained pooled VRAM is <= limit.
     * Live buffers are never touched. Returns bytes actually freed.
     */
    public synchronized long trimFreeActivations(long maxRetainedBytes) {
        ensureOpen();
        long limit = Math.max(0L, maxRetainedBytes);
        long before = pooledResidentBytes();
        if (before <= limit) return 0L;
        List<Slot> free = new ArrayList<>();
        for (Slot slot : pool) if (!slot.live()) free.add(slot);
        free.sort(Comparator.comparingLong(Slot::capacityBytes).reversed());
        long resident = before;
        for (Slot slot : free) {
            if (resident <= limit) break;
            long bytes = slot.capacityBytes();
            try { slot.buffer.close(); } catch (Throwable ignored) { }
            pool.remove(slot);
            resident -= bytes;
            pooledTrims++;
        }
        long freed = before - resident;
        PhoenixCudaKokoroTrace.log(PREFIX, "TRIM",
                "request", requestId, "freedBytes", freed,
                "beforeMiB", mib(before), "afterMiB", mib(resident), "poolBuffers", pool.size());
        return freed;
    }

    /** Ends accounting and verifies that AVVA released every pooled activation. */
    public synchronized void endRequest(String id) {
        ensureOpen();
        String ending = id == null || id.isBlank() ? requestId : id.trim();
        PhoenixCudaKokoroTrace.log(PREFIX, "REQUEST_END",
                "request", ending,
                "live", live.size(), "peakLive", requestPeakLiveActivations,
                "peakLiveMiB", mib(requestPeakLiveBytes),
                "poolBuffers", pool.size(), "poolMiB", mib(pooledResidentBytes()),
                "peakPoolMiB", mib(requestPeakPooledResidentBytes),
                "allocations", requestAllocations, "grows", requestGrows,
                "reuses", requestReuses, "releases", requestReleases,
                "weightMiB", mib(weightBytes()));
        if (!live.isEmpty()) {
            throw new IllegalStateException("Kokoro CUDA pooled activation leak at request end: " + live.keySet());
        }
    }

    public synchronized PhoenixCudaBuffer get(String key) {
        ensureOpen();
        String name = normalize(key);
        Entry e = persistent.get(name);
        if (e != null) return e.buffer;
        Slot s = live.get(name);
        return s == null ? null : s.buffer;
    }

    public synchronized long residentBytes() { return persistentBytes() + pooledResidentBytes(); }
    public synchronized long weightBytes() {
        long total = 0L;
        for (Entry e : persistent.values()) if (e.kind == Kind.WEIGHT && e.buffer.resident()) total += e.buffer.byteSize();
        return total;
    }
    public synchronized long legacyActivationBytes() {
        long total = 0L;
        for (Entry e : persistent.values()) if (e.kind == Kind.LEGACY_ACTIVATION && e.buffer.resident()) total += e.buffer.byteSize();
        return total;
    }
    public synchronized long pooledResidentBytes() {
        long total = 0L;
        for (Slot s : pool) if (s.buffer != null && s.buffer.resident()) total += s.buffer.byteSize();
        return total;
    }
    public synchronized long liveActivationBytes() {
        long total = 0L;
        for (Slot s : live.values()) total += s.liveBytes();
        return total;
    }
    public synchronized int residentWeights() {
        int n = 0;
        for (Entry e : persistent.values()) if (e.kind == Kind.WEIGHT) n++;
        return n;
    }
    /** Legacy + physical pooled buffers currently resident. */
    public synchronized int residentActivations() {
        int n = pool.size();
        for (Entry e : persistent.values()) if (e.kind == Kind.LEGACY_ACTIVATION) n++;
        return n;
    }
    public synchronized int liveActivations() { return live.size(); }
    public synchronized int pooledBuffers() { return pool.size(); }
    public synchronized int freePooledBuffers() { return pool.size() - live.size(); }
    public synchronized long pooledAllocations() { return pooledAllocations; }
    public synchronized long pooledGrows() { return pooledGrows; }
    public synchronized long pooledReuses() { return pooledReuses; }
    public synchronized long pooledReleases() { return pooledReleases; }
    public synchronized long pooledTrims() { return pooledTrims; }
    public synchronized int peakLiveActivations() { return peakLiveActivations; }
    public synchronized long peakLiveBytes() { return peakLiveBytes; }
    public synchronized long peakPooledResidentBytes() { return peakPooledResidentBytes; }
    public synchronized int requestPeakLiveActivations() { return requestPeakLiveActivations; }
    public synchronized long requestPeakLiveBytes() { return requestPeakLiveBytes; }
    public synchronized long requestPeakPooledResidentBytes() { return requestPeakPooledResidentBytes; }

    public synchronized Map<String, Long> residentLayout() {
        LinkedHashMap<String, Long> out = new LinkedHashMap<>();
        for (Entry e : persistent.values()) out.put(e.name, e.buffer.byteSize());
        for (Slot s : pool) out.put("pool#" + s.id + (s.live() ? ":" + s.liveKey : ":FREE"), s.buffer.byteSize());
        return Map.copyOf(out);
    }

    private long persistentBytes() {
        long total = 0L;
        for (Entry e : persistent.values()) if (e.buffer != null && e.buffer.resident()) total += e.buffer.byteSize();
        return total;
    }

    private void updatePeaks() {
        int liveCount = live.size();
        long liveBytes = liveActivationBytes();
        long poolBytes = pooledResidentBytes();
        peakLiveActivations = Math.max(peakLiveActivations, liveCount);
        peakLiveBytes = Math.max(peakLiveBytes, liveBytes);
        peakPooledResidentBytes = Math.max(peakPooledResidentBytes, poolBytes);
        requestPeakLiveActivations = Math.max(requestPeakLiveActivations, liveCount);
        requestPeakLiveBytes = Math.max(requestPeakLiveBytes, liveBytes);
        requestPeakPooledResidentBytes = Math.max(requestPeakPooledResidentBytes, poolBytes);
    }

    private static String normalize(String key) {
        if (key == null || key.isBlank()) throw new IllegalArgumentException("Kokoro CUDA buffer key is blank");
        return key.trim();
    }

    private static void requireElements(int elements) {
        if (elements <= 0) throw new IllegalArgumentException("Kokoro activation elements must be > 0");
    }

    private static String mib(long bytes) {
        return String.format(java.util.Locale.ROOT, "%.1f", bytes / 1048576.0);
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Kokoro CUDA workspace is closed");
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        long before = residentBytes();
        List<Entry> reverse = new ArrayList<>(persistent.values());
        for (int i = reverse.size() - 1; i >= 0; i--) {
            try { reverse.get(i).buffer.close(); } catch (Throwable ignored) { }
        }
        persistent.clear();
        for (int i = pool.size() - 1; i >= 0; i--) {
            try { pool.get(i).buffer.close(); } catch (Throwable ignored) { }
        }
        pool.clear();
        live.clear();
        PhoenixCudaKokoroTrace.log(PREFIX, "CLOSE", "freedMiB", mib(before));
    }
}
