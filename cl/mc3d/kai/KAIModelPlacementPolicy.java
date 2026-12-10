package cl.mc3d.kai;

/**
 * Node-local model placement policy.
 *
 * <p>Stage 1 selects GPU only when the CUDA driver reports enough currently
 * free VRAM for immutable model bytes plus generic runtime overhead and a
 * safety margin. Once GGUF topology is known, V6.37.0 performs stage-2 exact
 * KV/context admission in KAILlamaMemoryPlanner before creating a context.</p>
 *
 * <p>The CUDA memory probe is invoked reflectively so the placement policy and
 * its self-test remain runnable on the JDK 21 validation environment while the
 * real probe itself uses the Java 25 FFM CUDA binding.</p>
 */
public final class KAIModelPlacementPolicy {
    public static final long MIB = 1024L * 1024L;
    private static final long DEFAULT_MIN_RUNTIME_OVERHEAD = 512L * MIB;
    private static final long DEFAULT_SAFETY_MARGIN = 256L * MIB;
    private static final double DEFAULT_RUNTIME_OVERHEAD_RATIO = 0.12d;

    private KAIModelPlacementPolicy() { }

    public static KAIModelPlacementDecision decide(KAIModelKey key, int deviceOrdinal) {
        if (key == null) throw new IllegalArgumentException("model key is null");
        long modelBytes = Math.max(0L, key.size());
        long ratioOverhead = (long) Math.ceil(modelBytes * doubleProperty(
                "kai.model.vram.runtimeOverheadRatio", DEFAULT_RUNTIME_OVERHEAD_RATIO));
        long minOverhead = longProperty("kai.model.vram.minRuntimeOverheadBytes",
                DEFAULT_MIN_RUNTIME_OVERHEAD);
        long runtimeOverhead = Math.max(minOverhead, ratioOverhead);
        long safety = longProperty("kai.model.vram.safetyMarginBytes", DEFAULT_SAFETY_MARGIN);
        long required = saturatingAdd(saturatingAdd(modelBytes, runtimeOverhead), safety);

        String forced = System.getProperty("kai.model.placement.force", "").trim();
        KAIVramInfo memory = KAIVramInfo.query(deviceOrdinal);
        if ("CPU".equalsIgnoreCase(forced)) {
            return decision(KAIModelPlacement.CPU, deviceOrdinal, memory, modelBytes,
                    required, runtimeOverhead, safety, "FORCED_CPU");
        }
        if (!memory.available()) {
            return decision(KAIModelPlacement.CPU, deviceOrdinal, memory, modelBytes,
                    required, runtimeOverhead, safety, "CUDA_MEMORY_UNAVAILABLE:" + memory.reason());
        }
        if (modelBytes <= 0L) {
            return decision(KAIModelPlacement.CPU, deviceOrdinal, memory, modelBytes,
                    required, runtimeOverhead, safety, "MODEL_SIZE_UNKNOWN");
        }
        if (memory.freeBytes() < required) {
            return decision(KAIModelPlacement.CPU, deviceOrdinal, memory, modelBytes,
                    required, runtimeOverhead, safety, "INSUFFICIENT_VRAM");
        }
        return decision(KAIModelPlacement.GPU, deviceOrdinal, memory, modelBytes,
                required, runtimeOverhead, safety, "VRAM_AVAILABLE");
    }

    private static KAIModelPlacementDecision decision(KAIModelPlacement placement,
            int deviceOrdinal, KAIVramInfo memory, long modelBytes, long required,
            long runtimeOverhead, long safety, String reason) {
        return new KAIModelPlacementDecision(placement, deviceOrdinal, memory.deviceName(),
                modelBytes, required, memory.freeBytes(), memory.totalBytes(),
                runtimeOverhead, safety, reason);
    }

    public static long requiredVramBytes(KAIModelKey key) {
        if (key == null) throw new IllegalArgumentException("model key is null");
        return requiredVramBytes(Math.max(0L, key.size()));
    }

    /** Conservative stage-1 VRAM estimate usable before a model has a node-local KAIModelKey. */
    public static long requiredVramBytes(long modelBytes) {
        modelBytes = Math.max(0L, modelBytes);
        if (modelBytes == 0L) return 0L;
        long ratioOverhead = (long) Math.ceil(modelBytes * doubleProperty(
                "kai.model.vram.runtimeOverheadRatio", DEFAULT_RUNTIME_OVERHEAD_RATIO));
        long minOverhead = longProperty("kai.model.vram.minRuntimeOverheadBytes",
                DEFAULT_MIN_RUNTIME_OVERHEAD);
        long runtimeOverhead = Math.max(minOverhead, ratioOverhead);
        long safety = longProperty("kai.model.vram.safetyMarginBytes", DEFAULT_SAFETY_MARGIN);
        return saturatingAdd(saturatingAdd(modelBytes, runtimeOverhead), safety);
    }

    public static KAIModelPlacementDecision cpuFallback(KAIModelKey key, int deviceOrdinal, String reason) {
        KAIVramInfo memory = KAIVramInfo.query(deviceOrdinal);
        long modelBytes = Math.max(0L, key == null ? 0L : key.size());
        long required = key == null ? 0L : requiredVramBytes(key);
        long runtimeOverhead = Math.max(0L, required - modelBytes - longProperty(
                "kai.model.vram.safetyMarginBytes", DEFAULT_SAFETY_MARGIN));
        long safety = longProperty("kai.model.vram.safetyMarginBytes", DEFAULT_SAFETY_MARGIN);
        return new KAIModelPlacementDecision(KAIModelPlacement.CPU, deviceOrdinal, memory.deviceName(),
                modelBytes, required, memory.freeBytes(), memory.totalBytes(), runtimeOverhead, safety,
                reason == null ? "CPU_FALLBACK" : reason);
    }

    public static KAIModelPlacementDecision gpuAfterReclaim(KAIModelKey key, int deviceOrdinal,
            long reclaimedBytes, String reason) {
        KAIVramInfo memory = KAIVramInfo.query(deviceOrdinal);
        long modelBytes = Math.max(0L, key == null ? 0L : key.size());
        long required = key == null ? 0L : requiredVramBytes(key);
        long safety = longProperty("kai.model.vram.safetyMarginBytes", DEFAULT_SAFETY_MARGIN);
        long runtimeOverhead = Math.max(0L, required - modelBytes - safety);
        long effectiveFree = saturatingAdd(memory.freeBytes(), Math.max(0L, reclaimedBytes));
        return new KAIModelPlacementDecision(KAIModelPlacement.GPU, deviceOrdinal, memory.deviceName(),
                modelBytes, required, effectiveFree, memory.totalBytes(), runtimeOverhead, safety,
                reason == null ? "VRAM_RECLAIMED" : reason);
    }

    private static long longProperty(String key, long defaultValue) {
        return Math.max(0L, parseLong(System.getProperty(key), defaultValue));
    }

    private static double doubleProperty(String key, double defaultValue) {
        try {
            double value = Double.parseDouble(System.getProperty(key, Double.toString(defaultValue)));
            return Double.isFinite(value) && value >= 0.0d ? value : defaultValue;
        } catch (RuntimeException e) {
            return defaultValue;
        }
    }

    private static long parseLong(String text, long defaultValue) {
        if (text == null || text.isBlank()) return defaultValue;
        try { return Long.parseLong(text.trim()); }
        catch (RuntimeException e) { return defaultValue; }
    }

    private static long saturatingAdd(long a, long b) {
        if (a > Long.MAX_VALUE - b) return Long.MAX_VALUE;
        return a + b;
    }

}
