package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * V6.54.16-17. Identity-based? KAILlamaWeightMatrix uses object identity.
 * A pure accounting/LRU admission policy; it never allocates device memory.
 * The owning CUDA runtime serializes reservations, buffer uploads and evictions.
 * Evicted GPU weights remain readable from the model-owned GGUF CPU storage.
 */
final class KAIMoEExpertCacheBudget<K> {
    private final LinkedHashMap<K, Long> sizes = new LinkedHashMap<>(16, .75f, true);
    private long usedBytes;
    private long hits, misses, evictions;

    synchronized List<K> admit(K key, long bytes, long limit) {
        Objects.requireNonNull(key, "key");
        if (bytes <= 0 || limit <= 0 || bytes > limit)
            throw new IllegalArgumentException("Expert cannot fit within device cache budget");
        Long current = sizes.get(key);
        if (current != null) {
            if (current != bytes) throw new IllegalStateException("Expert cache size changed");
            hits++;
        } else {
            misses++;
        }
        ArrayList<K> removed = new ArrayList<>();
        // Selected expert must not be evicted even when the budget is lowered.
        for (var it = sizes.entrySet().iterator(); usedBytes + (current == null ? bytes : 0) > limit;) {
            if (!it.hasNext()) throw new IllegalStateException("MoE cache accounting mismatch");
            Map.Entry<K, Long> eldest = it.next();
            if (eldest.getKey() == key) continue;
            removed.add(eldest.getKey());
            usedBytes -= eldest.getValue();
            it.remove();
            evictions++;
        }
        if (current == null) { sizes.put(key, bytes); usedBytes += bytes; }
        return removed;
    }

    synchronized void forget(K key) {
        Long old = sizes.remove(key);
        if (old != null) usedBytes -= old;
    }
    synchronized void clear() { sizes.clear(); usedBytes = 0; }
    synchronized long bytes() { return usedBytes; }
    synchronized int count() { return sizes.size(); }
    synchronized long hits() { return hits; }
    synchronized long misses() { return misses; }
    synchronized long evictions() { return evictions; }
}
