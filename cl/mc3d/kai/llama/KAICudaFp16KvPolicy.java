package cl.mc3d.kai.llama;

/**
 * v6.54.48: CPU-testable eligibility and physical KV size contract.
 * The sidecar's physical CUDA numerical gate is independent and mandatory.
 */
final class KAICudaFp16KvPolicy {
    private KAICudaFp16KvPolicy() { }

    static boolean eligible(boolean prefill, boolean gpuPrimary, boolean hostMirror,
            boolean enabled, boolean gridEnabled, int qHeads, int kvHeads, int dim) {
        return prefill && gpuPrimary && !hostMirror && enabled && gridEnabled
                && dim == 128 && qHeads > 0 && kvHeads > 0 && qHeads % kvHeads == 0;
    }

    static long deviceBytes(int layers, int capacity, int kvHeads, int dim, boolean half) {
        if (layers <= 0 || capacity <= 0 || kvHeads <= 0 || dim <= 0)
            throw new IllegalArgumentException("invalid KV cache dimensions");
        long elements = Math.multiplyExact(
                Math.multiplyExact(Math.multiplyExact((long)layers, capacity), kvHeads), dim);
        return Math.multiplyExact(elements, 2L * (half ? Short.BYTES : Float.BYTES));
    }
}
