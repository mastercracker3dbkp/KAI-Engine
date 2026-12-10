package cl.mc3d.kai.llama;

import java.util.List;

/** V6.54.16-17: device-free regression of the same LRU budget used for CUDA. */
public final class KAIMoEResidencySelfTest {
    private KAIMoEResidencySelfTest() { }
    public static void main(String[] ignored) {
        KAIMoEExpertCacheBudget<Object> cache = new KAIMoEExpertCacheBudget<>();
        Object dense = new Object(), a = new Object(), b = new Object(), c = new Object();
        check(cache.admit(a, 100, 200).isEmpty(), "initial upload");
        check(cache.admit(b, 100, 200).isEmpty(), "second upload");
        check(cache.admit(a, 100, 200).isEmpty(), "refresh LRU");
        check(cache.admit(c, 100, 200).equals(List.of(b)), "evict least recently used");
        check(cache.bytes() == 200 && cache.count() == 2, "bounded accounting");
        check(cache.hits() == 1 && cache.misses() == 3 && cache.evictions() == 1,
                "cache telemetry");
        check(cache.admit(dense, 150, 150).size() == 2, "smaller VRAM budget evicts others");
        check(cache.bytes() == 150 && cache.count() == 1, "budget shrink");
        cache.forget(dense);
        check(cache.bytes() == 0, "failed upload rollback");
        reject(() -> cache.admit(a, 128, 100));
        reject(() -> cache.admit(a, 128, 0));
        check(cache.count() == 0, "rejected entry must not be tracked");
        cache.admit(a, 10, 100);
        cache.clear();
        check(cache.count() == 0 && cache.bytes() == 0, "model close flushes cache");
        System.out.println("PASS MoE V6.54.16-17: bounded expert LRU and RAM fallback plan");
    }
    private static void check(boolean ok, String message) { if (!ok) throw new AssertionError(message); }
    private static void reject(Runnable r) {
        try { r.run(); } catch (IllegalArgumentException expected) { return; }
        throw new AssertionError("Expected fail-closed GPU cache admission");
    }
}
