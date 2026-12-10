package cl.mc3d.kai.llama;

/**
 * v6.54.41: narrow the initial GPU-primary prefill KV allocation.
 * Legacy capacity growth is retained for other (CPU/fallback/short) paths.
 * A bounded decode headroom avoids growing just after the prompt.
 */
final class KAICudaPrefillKvCapacity {
    private KAICudaPrefillKvCapacity() { }

    static int choose(int needed, int previousCapacity, boolean gpuPrimaryPrefill) {
        if (needed <= 0 || previousCapacity < 0) throw new IllegalArgumentException("KV capacity");
        if (previousCapacity >= needed) return previousCapacity;
        int legacy = Math.max(64, previousCapacity);
        while (legacy < needed) legacy = Math.multiplyExact(legacy, 2);
        // An already-compact GPU state must never jump to twice its size at
        // the first decode overflow; that would exceed the old 4K budget.
        if (!gpuPrimaryPrefill && previousCapacity >= 1024
                && (previousCapacity & (previousCapacity - 1)) != 0
                && Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.kv.compact.enabled", "true"))) {
            int spare = Math.max(0,Math.min(1024,Integer.getInteger("kai.cuda.prefill.kv.decodeHeadroom",256)));
            long target = Math.max((long)needed + spare,(long)previousCapacity + 256L);
            if (target <= Integer.MAX_VALUE - 63L) return (int)((target + 63L) / 64L * 64L);
        }
        if (!gpuPrimaryPrefill || needed < 1024 || !Boolean.parseBoolean(
                System.getProperty("kai.cuda.prefill.kv.compact.enabled", "true"))) return legacy;
        // Never reduce a live state: this affects only a new/undersized GPU
        // context. Configured headroom is bounded to protect against OOM.
        int spare = Math.max(0,Math.min(1024,Integer.getInteger("kai.cuda.prefill.kv.decodeHeadroom",256)));
        long desired = (long)needed + spare;
        if (desired > Integer.MAX_VALUE-63L) return legacy;
        int compact = (int)((desired + 63L) / 64L * 64L);
        // When a very large prompt nearly fills the legacy block, keep the
        // existing capacity. Never allocate more than the proven legacy path.
        return Math.max(needed,Math.max(previousCapacity,Math.min(legacy,compact)));
    }
}
