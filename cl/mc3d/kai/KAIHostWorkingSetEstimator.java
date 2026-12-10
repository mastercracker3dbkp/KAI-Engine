package cl.mc3d.kai;

import java.lang.management.BufferPoolMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;
import java.util.concurrent.ConcurrentHashMap;

/**
 * v6.54.3 adaptive host working-set estimator for GPU-primary model execution.
 *
 * <p>The estimator deliberately separates file-backed GGUF residency from the
 * incremental private/native memory needed to execute one request.  It combines
 * a conservative first-run estimate with a process-local learned high-watermark
 * collected from successful executions.  Mapped GGUF capacity is observed for
 * diagnostics but is not treated as private execution memory.</p>
 */
public final class KAIHostWorkingSetEstimator {
    private static final long MIB = 1024L * 1024L;
    private static final long DEFAULT_MIN_FLOOR = 768L * MIB;
    private static final long DEFAULT_MIN_HEAP_BURST = 128L * MIB;
    private static final long DEFAULT_MAX_HEAP_BURST = 384L * MIB;
    private static final long DEFAULT_MIN_NATIVE_BURST = 64L * MIB;
    private static final long DEFAULT_MAX_NATIVE_BURST = 192L * MIB;
    private static final long DEFAULT_MIN_STAGING = 128L * MIB;
    private static final long DEFAULT_MAX_STAGING = 256L * MIB;
    private static final long DEFAULT_LEARNED_MARGIN = 128L * MIB;

    private static final ConcurrentHashMap<String, LearnedPeak> LEARNED = new ConcurrentHashMap<>();

    private KAIHostWorkingSetEstimator() { }

    public record RuntimeSnapshot(
            long heapUsedBytes,
            long heapCommittedBytes,
            long heapMaxBytes,
            long nonHeapUsedBytes,
            long directBufferBytes,
            long mappedBufferBytes,
            long mappedBufferCapacityBytes,
            long processCommittedVirtualBytes,
            long freeSwapBytes,
            long totalSwapBytes) { }

    public record Estimate(
            long executionFloorBytes,
            long protectedBaseBytes,
            long bootstrapIncrementalBytes,
            long learnedPeakBytes,
            long learnedWithMarginBytes,
            long hostWorkingSetEstimateBytes,
            long heapBurstReserveBytes,
            long nativeBurstReserveBytes,
            long stagingReserveBytes,
            long commitHeadroomBytes,
            long processCommittedVirtualBytes,
            long vramRequiredBytes,
            long vramFreeBytes,
            String source) { }

    public record LearnedPeak(long peakBytes, long observations, String peakStage) { }

    /**
     * Estimates the physical free-memory floor for GPU-primary execution.
     * Existing v6.54.2 fixed-floor configuration remains an authoritative
     * override through kai.model.ram.gpuPrimaryTransientExecutionReserveBytes.
     */
    public static Estimate estimateGpuPrimary(KAIModelKey model,
            KAINodeMemoryPolicy policy, long vramRequiredBytes, long vramFreeBytes) {
        return estimateGpuPrimary(model, policy, Math.max(0L, model == null ? 0L : model.size()),
                vramRequiredBytes, vramFreeBytes);
    }

    public static Estimate estimateGpuPrimary(KAIModelKey model,
            KAINodeMemoryPolicy policy, long modelBytes,
            long vramRequiredBytes, long vramFreeBytes) {
        if (model == null) throw new IllegalArgumentException("model is null");
        if (policy == null) throw new IllegalArgumentException("policy is null");

        RuntimeSnapshot runtime = captureRuntime();
        KAIRamInfo ram = KAIRamInfo.query();
        long explicit = property("kai.model.ram.gpuPrimaryTransientExecutionReserveBytes", -1L);
        long commitHeadroom = commitHeadroom(ram, runtime);

        long protectedBase = add(policy.emergencyReserveBytes(), policy.admissionSafetyBytes());
        long heapBurst = heapBurst(runtime);
        long nativeBurst = nativeBurst(runtime);
        long staging = stagingReserve(Math.max(Math.max(0L, model.size()), Math.max(0L, modelBytes)));
        long bootstrapIncremental = add(add(heapBurst, nativeBurst), staging);

        LearnedPeak learned = LEARNED.get(model.id());
        long learnedPeak = learned == null ? 0L : Math.max(0L, learned.peakBytes());
        long learnedWithMargin = learnedPeak == 0L ? 0L
                : add(scaleCeil(learnedPeak, doubleProperty("kai.model.ram.gpuPrimaryLearnedMultiplier", 1.25d)),
                        property("kai.model.ram.gpuPrimaryLearnedMarginBytes", DEFAULT_LEARNED_MARGIN));

        long workingSet = Math.max(bootstrapIncremental, learnedWithMargin);
        long adaptiveFloor = add(protectedBase, workingSet);
        adaptiveFloor = Math.max(property("kai.model.ram.gpuPrimaryMinExecutionFloorBytes", DEFAULT_MIN_FLOOR), adaptiveFloor);
        // GPU-primary must never become more restrictive than the generic
        // transient path.  If it does, use the already established generic floor.
        adaptiveFloor = Math.min(adaptiveFloor, policy.transientExecutionFloorBytes());

        final long floor;
        final String source;
        if (explicit >= 0L) {
            floor = Math.min(policy.transientExecutionFloorBytes(), Math.max(0L, explicit));
            source = "CONFIGURED_OVERRIDE";
        } else if (learnedPeak > 0L) {
            floor = adaptiveFloor;
            source = "LEARNED_HIGH_WATERMARK";
        } else {
            floor = adaptiveFloor;
            source = "BOOTSTRAP_ADAPTIVE";
        }

        return new Estimate(floor, protectedBase, bootstrapIncremental,
                learnedPeak, learnedWithMargin, workingSet,
                heapBurst, nativeBurst, staging, commitHeadroom,
                runtime.processCommittedVirtualBytes(),
                Math.max(0L, vramRequiredBytes), Math.max(0L, vramFreeBytes), source);
    }

    /** Starts one measurement window. Querying/sampling never triggers GC. */
    public static ExecutionTracker beginExecution(String modelId) {
        return new ExecutionTracker(modelId == null ? "" : modelId);
    }

    public static LearnedPeak learnedPeak(String modelId) {
        LearnedPeak value = LEARNED.get(modelId == null ? "" : modelId);
        return value == null ? new LearnedPeak(0L, 0L, "NONE") : value;
    }

    static void resetLearnedForTests(String modelId) {
        LEARNED.remove(modelId == null ? "" : modelId);
    }

    public static final class ExecutionTracker implements AutoCloseable {
        private final String modelId;
        private final KAIRamInfo baselineRam;
        private final RuntimeSnapshot baselineRuntime;
        private long minFreeBytes;
        private long maxRuntimePrivateGrowthBytes;
        private long maxMappedGrowthBytes;
        private String peakStage = "BEGIN";
        private int samples;
        private boolean finished;

        private ExecutionTracker(String modelId) {
            this.modelId = modelId;
            this.baselineRam = KAIRamInfo.query();
            this.baselineRuntime = captureRuntime();
            this.minFreeBytes = baselineRam.available() ? baselineRam.freeBytes() : Long.MAX_VALUE;
        }

        public synchronized void sample(String stage) {
            if (finished) return;
            samples++;
            KAIRamInfo nowRam = KAIRamInfo.query();
            RuntimeSnapshot now = captureRuntime();
            if (nowRam.available()) {
                long beforeMin = minFreeBytes;
                minFreeBytes = Math.min(minFreeBytes, nowRam.freeBytes());
                if (minFreeBytes < beforeMin) peakStage = normalizeStage(stage);
            }

            long heapCommittedGrowth = positiveDelta(now.heapCommittedBytes(), baselineRuntime.heapCommittedBytes());
            long nonHeapGrowth = positiveDelta(now.nonHeapUsedBytes(), baselineRuntime.nonHeapUsedBytes());
            long directGrowth = positiveDelta(now.directBufferBytes(), baselineRuntime.directBufferBytes());
            long runtimePrivate = add(add(heapCommittedGrowth, nonHeapGrowth), directGrowth);
            if (runtimePrivate > maxRuntimePrivateGrowthBytes) {
                maxRuntimePrivateGrowthBytes = runtimePrivate;
                if (!(baselineRam.available() && minFreeBytes < baselineRam.freeBytes())) {
                    peakStage = normalizeStage(stage);
                }
            }
            long mappedGrowth = positiveDelta(now.mappedBufferBytes(), baselineRuntime.mappedBufferBytes());
            maxMappedGrowthBytes = Math.max(maxMappedGrowthBytes, mappedGrowth);
        }

        public synchronized LearnedPeak finish(String stage) {
            if (finished) return learnedPeak(modelId);
            sample(stage);
            finished = true;
            long physicalPeak = baselineRam.available() && minFreeBytes != Long.MAX_VALUE
                    ? Math.max(0L, baselineRam.freeBytes() - minFreeBytes) : 0L;
            long observedPeak = Math.max(physicalPeak, maxRuntimePrivateGrowthBytes);
            LearnedPeak learned = LEARNED.compute(modelId, (ignored, previous) -> {
                long oldPeak = previous == null ? 0L : previous.peakBytes();
                long count = previous == null ? 0L : previous.observations();
                if (observedPeak >= oldPeak) {
                    return new LearnedPeak(observedPeak, count + 1L, peakStage);
                }
                return new LearnedPeak(oldPeak, count + 1L, previous.peakStage());
            });
            System.out.println("[KAI-HOST-WORKING-SET] stage=OBSERVED"
                    + " model=" + modelId
                    + " physicalPeakBytes=" + physicalPeak
                    + " runtimePrivatePeakBytes=" + maxRuntimePrivateGrowthBytes
                    + " mappedGrowthBytes=" + maxMappedGrowthBytes
                    + " observedPeakBytes=" + observedPeak
                    + " learnedPeakBytes=" + learned.peakBytes()
                    + " observations=" + learned.observations()
                    + " peakStage=" + learned.peakStage()
                    + " samples=" + samples);
            return learned;
        }

        @Override public void close() { finish("CLOSE"); }
    }

    private static RuntimeSnapshot captureRuntime() {
        long heapUsed = 0L, heapCommitted = 0L, heapMax = 0L, nonHeap = 0L;
        long direct = 0L, mapped = 0L, mappedCapacity = 0L;
        long processCommitted = 0L, freeSwap = 0L, totalSwap = 0L;
        try {
            MemoryUsage heap = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage();
            MemoryUsage nh = ManagementFactory.getMemoryMXBean().getNonHeapMemoryUsage();
            heapUsed = override("kai.hostws.heap.usedBytes.override", heap.getUsed());
            heapCommitted = override("kai.hostws.heap.committedBytes.override", heap.getCommitted());
            heapMax = override("kai.hostws.heap.maxBytes.override", heap.getMax());
            nonHeap = override("kai.hostws.nonHeap.usedBytes.override", nh.getUsed());
        } catch (Throwable ignored) { }
        try {
            for (BufferPoolMXBean pool : ManagementFactory.getPlatformMXBeans(BufferPoolMXBean.class)) {
                if ("direct".equalsIgnoreCase(pool.getName())) direct += Math.max(0L, pool.getMemoryUsed());
                if ("mapped".equalsIgnoreCase(pool.getName())) {
                    mapped += Math.max(0L, pool.getMemoryUsed());
                    mappedCapacity += Math.max(0L, pool.getTotalCapacity());
                }
            }
            direct = override("kai.hostws.direct.bytes.override", direct);
            mapped = override("kai.hostws.mapped.bytes.override", mapped);
            mappedCapacity = override("kai.hostws.mapped.capacityBytes.override", mappedCapacity);
        } catch (Throwable ignored) { }
        try {
            java.lang.management.OperatingSystemMXBean base = ManagementFactory.getOperatingSystemMXBean();
            if (base instanceof com.sun.management.OperatingSystemMXBean os) {
                processCommitted = Math.max(0L, os.getCommittedVirtualMemorySize());
                freeSwap = Math.max(0L, os.getFreeSwapSpaceSize());
                totalSwap = Math.max(0L, os.getTotalSwapSpaceSize());
            }
        } catch (Throwable ignored) { }
        processCommitted = override("kai.hostws.processCommittedVirtualBytes.override", processCommitted);
        freeSwap = override("kai.hostws.freeSwapBytes.override", freeSwap);
        totalSwap = override("kai.hostws.totalSwapBytes.override", totalSwap);
        return new RuntimeSnapshot(nonNegative(heapUsed), nonNegative(heapCommitted), nonNegative(heapMax),
                nonNegative(nonHeap), nonNegative(direct), nonNegative(mapped), nonNegative(mappedCapacity),
                nonNegative(processCommitted), nonNegative(freeSwap), nonNegative(totalSwap));
    }

    private static long heapBurst(RuntimeSnapshot snapshot) {
        long configured = property("kai.model.ram.gpuPrimaryHeapBurstReserveBytes", -1L);
        if (configured >= 0L) return configured;
        long uncommitted = Math.max(0L, snapshot.heapMaxBytes() - snapshot.heapCommittedBytes());
        long candidate = Math.max(DEFAULT_MIN_HEAP_BURST, uncommitted / 16L);
        return clamp(candidate, DEFAULT_MIN_HEAP_BURST, DEFAULT_MAX_HEAP_BURST);
    }

    private static long nativeBurst(RuntimeSnapshot snapshot) {
        long configured = property("kai.model.ram.gpuPrimaryNativeBurstReserveBytes", -1L);
        if (configured >= 0L) return configured;
        long candidate = Math.max(DEFAULT_MIN_NATIVE_BURST, snapshot.directBufferBytes() / 8L);
        return clamp(candidate, DEFAULT_MIN_NATIVE_BURST, DEFAULT_MAX_NATIVE_BURST);
    }

    private static long stagingReserve(long modelBytes) {
        long configured = property("kai.model.ram.gpuPrimaryHostStagingReserveBytes", -1L);
        if (configured >= 0L) return configured;
        long candidate = modelBytes <= 0L ? DEFAULT_MIN_STAGING : modelBytes / 32L;
        return clamp(candidate, DEFAULT_MIN_STAGING, DEFAULT_MAX_STAGING);
    }

    private static long commitHeadroom(KAIRamInfo ram, RuntimeSnapshot runtime) {
        long configured = property("kai.commit.headroomBytes.override", -1L);
        if (configured >= 0L) return configured;
        long physical = ram != null && ram.available() ? ram.freeBytes() : 0L;
        return add(physical, runtime.freeSwapBytes());
    }

    private static long positiveDelta(long current, long baseline) {
        return Math.max(0L, current - baseline);
    }

    private static String normalizeStage(String stage) {
        return stage == null || stage.isBlank() ? "UNKNOWN" : stage.trim();
    }

    private static long clamp(long value, long min, long max) {
        return Math.max(min, Math.min(max, value));
    }

    private static long property(String key, long fallback) {
        String value = System.getProperty(key);
        if (value == null || value.isBlank()) return fallback;
        try { return Long.parseLong(value.trim()); }
        catch (RuntimeException failure) { return fallback; }
    }

    private static double doubleProperty(String key, double fallback) {
        String value = System.getProperty(key);
        if (value == null || value.isBlank()) return fallback;
        try {
            double parsed = Double.parseDouble(value.trim());
            return Double.isFinite(parsed) && parsed >= 1.0d ? parsed : fallback;
        } catch (RuntimeException failure) { return fallback; }
    }

    private static long override(String key, long fallback) {
        long value = property(key, Long.MIN_VALUE);
        return value == Long.MIN_VALUE ? fallback : value;
    }

    private static long nonNegative(long value) { return Math.max(0L, value); }

    private static long scaleCeil(long value, double multiplier) {
        if (value <= 0L) return 0L;
        double scaled = Math.ceil(value * multiplier);
        return scaled >= Long.MAX_VALUE ? Long.MAX_VALUE : Math.max(0L, (long) scaled);
    }

    private static long add(long a, long b) {
        a = Math.max(0L, a);
        b = Math.max(0L, b);
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
