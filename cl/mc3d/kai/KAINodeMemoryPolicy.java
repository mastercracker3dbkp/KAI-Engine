package cl.mc3d.kai;

/**
 * Node-local safe host-memory budget used by model admission.
 *
 * <p>Model residency is opportunistic: model mappings/pages may use only the
 * memory left after the node keeps explicit reserves for the operating system,
 * JVM/CSF/KAI runtime work, request working sets and an emergency floor.</p>
 */
public record KAINodeMemoryPolicy(
        long totalBytes,
        long systemReserveBytes,
        long operationalReserveBytes,
        long emergencyReserveBytes,
        long admissionSafetyBytes,
        long totalReserveBytes,
        long modelBudgetBytes) {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;

    public KAINodeMemoryPolicy {
        totalBytes = Math.max(0L, totalBytes);
        systemReserveBytes = Math.max(0L, systemReserveBytes);
        operationalReserveBytes = Math.max(0L, operationalReserveBytes);
        emergencyReserveBytes = Math.max(0L, emergencyReserveBytes);
        admissionSafetyBytes = Math.max(0L, admissionSafetyBytes);
        totalReserveBytes = Math.max(0L, totalReserveBytes);
        modelBudgetBytes = Math.max(0L, modelBudgetBytes);
    }

    public static KAINodeMemoryPolicy forRam(KAIRamInfo ram) {
        long total = ram == null ? 0L : Math.max(0L, ram.totalBytes());
        return forTotalBytes(total);
    }

    /** Builds the same safe-node policy for a remote node total without probing local RAM. */
    public static KAINodeMemoryPolicy forTotalBytes(long totalBytes) {
        long total = Math.max(0L, totalBytes);

        long systemDefault = defaultReserve(total, 0.10d, 1L * GIB);
        long operationalDefault = defaultReserve(total, 0.10d, 1L * GIB);
        long emergencyDefault = defaultReserve(total, 0.05d, 512L * MIB);

        long system = bytesProperty("kai.model.ram.systemReserveBytes", systemDefault);
        long operational = bytesProperty("kai.model.ram.operationalReserveBytes", operationalDefault);
        long emergency = bytesProperty("kai.model.ram.emergencyReserveBytes", emergencyDefault);
        // Compatibility with the previous admission contract. It now becomes an
        // additional admission cushion rather than the node's only reserve.
        long safety = bytesProperty("kai.model.ram.safetyMarginBytes", 256L * MIB);

        long reserve = saturatingAdd(system, operational);
        reserve = saturatingAdd(reserve, emergency);
        reserve = saturatingAdd(reserve, safety);
        long budget = total <= 0L ? 0L : Math.max(0L, total - Math.min(total, reserve));
        return new KAINodeMemoryPolicy(total, system, operational, emergency,
                safety, reserve, budget);
    }

    /** Minimum physical free memory that must remain after admitting cacheable model pages. */
    public long protectedFreeBytes() {
        return totalReserveBytes;
    }

    /**
     * Hard floor used for one-shot/transient execution. Unlike cache admission,
     * it does not require the entire file-backed model to be physically resident.
     * Operational + emergency + safety memory remains protected so KAI/CSF/JVM
     * can continue operating while mmap pages are demand-paged.
     */
    public long transientExecutionFloorBytes() {
        long configured = bytesProperty("kai.model.ram.transientExecutionReserveBytes", -1L);
        if (configured >= 0L) return configured;
        long floor = saturatingAdd(operationalReserveBytes, emergencyReserveBytes);
        return saturatingAdd(floor, admissionSafetyBytes);
    }

    /**
     * Reduced host execution floor for a model whose primary execution path is
     * certified CUDA and whose immutable weights fit the selected GPU. The GGUF
     * remains file-backed/mmap on the host, so the full model size is not a RAM
     * residency requirement. Operational JVM/KAI headroom plus the admission
     * cushion remain protected; model-specific working-set measurement is added
     * in the next adaptive iteration.
     */
    public long gpuPrimaryTransientExecutionFloorBytes() {
        long configured = bytesProperty("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes", -1L);
        if (configured >= 0L) return configured;
        return saturatingAdd(operationalReserveBytes, admissionSafetyBytes);
    }

    public long admissionTargetBytes(long modelHostBytes) {
        return saturatingAdd(Math.max(0L, modelHostBytes), protectedFreeBytes());
    }

    private static long defaultReserve(long total, double ratio, long floor) {
        if (total <= 0L) return floor;
        long proportional = (long) Math.ceil(total * ratio);
        return Math.max(floor, proportional);
    }

    private static long bytesProperty(String key, long defaultValue) {
        String text = System.getProperty(key);
        if (text == null || text.isBlank()) return defaultValue < 0L ? defaultValue : Math.max(0L, defaultValue);
        try {
            long parsed = Long.parseLong(text.trim());
            return defaultValue < 0L ? parsed : Math.max(0L, parsed);
        }
        catch (RuntimeException ignored) { return defaultValue < 0L ? defaultValue : Math.max(0L, defaultValue); }
    }

    private static long saturatingAdd(long a, long b) {
        a = Math.max(0L, a); b = Math.max(0L, b);
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
