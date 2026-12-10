package cl.mc3d.kai.llama;

import com.sun.management.ThreadMXBean;
import java.lang.management.ManagementFactory;

/**
 * V6.32.0 outer-dispatch allocation diagnostics for CPU decode.
 *
 * IMPORTANT: no allocation-counter call lives inside any Q4/Q6 kernel.
 * Counters are sampled from KAILlamaWeightMatrix immediately before/after
 * a complete persistent-worker dispatch. This keeps the hot dotRows/dotRow
 * methods byte-for-byte identical to V6.32.0 so C2 inlining/escape-analysis
 * decisions inside the Vector API kernels are not perturbed by diagnostics.
 *
 * Uses only the public JDK management extension
 * com.sun.management.ThreadMXBean. No Unsafe/JNI/JNA/native Linker/sun.*.
 */
public final class KAICpuAllocationDiagnostics {
    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.allocDiagnostics", "true"));
    private static final ThreadMXBean MX = initBean();
    private static final boolean AVAILABLE = MX != null
            && MX.isThreadAllocatedMemorySupported();

    private static long q4BoundaryBytes;
    private static long q6BoundaryBytes;
    private static long mixedBoundaryBytes;
    private static long q4Rows;
    private static long q6Rows;
    private static long mixedRows;

    private static long tokenTrackedBytes;
    private static long tokenQ4Bytes;
    private static long tokenQ6Bytes;
    private static long tokenMixedBytes;
    private static long tokenOtherBytes;
    private static int recordedTokens;

    private KAICpuAllocationDiagnostics() { }

    private static ThreadMXBean initBean() {
        if (!ENABLED) return null;
        try {
            java.lang.management.ThreadMXBean base = ManagementFactory.getThreadMXBean();
            if (!(base instanceof ThreadMXBean bean)) return null;
            if (bean.isThreadAllocatedMemorySupported()
                    && !bean.isThreadAllocatedMemoryEnabled()) {
                bean.setThreadAllocatedMemoryEnabled(true);
            }
            return bean;
        } catch (Throwable ignored) {
            return null;
        }
    }

    public static boolean enabled() { return ENABLED; }
    public static boolean available() {
        return ENABLED && AVAILABLE && MX.isThreadAllocatedMemoryEnabled();
    }
    public static String status() {
        if (!ENABLED) return "DISABLED_BY_PROPERTY";
        if (MX == null) return "THREAD_MXBEAN_EXTENSION_UNAVAILABLE";
        if (!MX.isThreadAllocatedMemorySupported()) return "THREAD_ALLOCATED_MEMORY_UNSUPPORTED";
        return MX.isThreadAllocatedMemoryEnabled()
                ? "READY_JDK_THREAD_ALLOCATED_BYTES_OUTER_DISPATCH"
                : "THREAD_ALLOCATED_MEMORY_DISABLED";
    }

    /** Current-thread counter, used only by the startup probe. */
    static long markCurrentThreadForProbe() {
        if (!available()) return -1L;
        return Math.max(-1L, MX.getCurrentThreadAllocatedBytes());
    }

    /**
     * Sum allocated bytes for the inference thread plus all persistent CPU
     * workers. Called only while the worker team is quiescent, at dispatch
     * boundaries. No arrays/collections are created here.
     */
    public static long markTrackedThreads() {
        if (!available()) return -1L;
        long total = Math.max(0L, MX.getCurrentThreadAllocatedBytes());
        for (int i = 0; i < KAICpuParallelExecutor.poolThreads(); i++) {
            long id = KAICpuParallelExecutor.workerThreadId(i);
            if (id > 0L) {
                long value = MX.getThreadAllocatedBytes(id);
                if (value > 0L) total += value;
            }
        }
        return total;
    }

    /** Attribute one non-grouped matrix dispatch to Q4 or Q6. */
    static void recordMatrixBoundary(long before, KAITensorType type, long rows) {
        if (before < 0L || !available()) return;
        long delta = boundaryDelta(before);
        if (type == KAITensorType.Q4_K) {
            q4BoundaryBytes += delta;
            q4Rows += Math.max(0L, rows);
        } else if (type == KAITensorType.Q6_K) {
            q6BoundaryBytes += delta;
            q6Rows += Math.max(0L, rows);
        }
    }

    /** Attribute a 2-matrix grouped dispatch without instrumenting workers. */
    static void recordGroup2Boundary(
            long before,
            KAITensorType a, long rowsA,
            KAITensorType b, long rowsB) {
        if (before < 0L || !available()) return;
        long delta = boundaryDelta(before);
        long rows = Math.max(0L, rowsA) + Math.max(0L, rowsB);
        recordPureOrMixed(delta, rows, a, b, null);
    }

    /** Attribute a 3-matrix grouped dispatch without instrumenting workers. */
    static void recordGroup3Boundary(
            long before,
            KAITensorType a, long rowsA,
            KAITensorType b, long rowsB,
            KAITensorType c, long rowsC) {
        if (before < 0L || !available()) return;
        long delta = boundaryDelta(before);
        long rows = Math.max(0L, rowsA) + Math.max(0L, rowsB) + Math.max(0L, rowsC);
        recordPureOrMixed(delta, rows, a, b, c);
    }

    private static long boundaryDelta(long before) {
        long after = markTrackedThreads();
        return after < 0L ? 0L : Math.max(0L, after - before);
    }

    private static void recordPureOrMixed(
            long delta, long rows,
            KAITensorType a, KAITensorType b, KAITensorType c) {
        boolean q4 = a == KAITensorType.Q4_K
                && b == KAITensorType.Q4_K
                && (c == null || c == KAITensorType.Q4_K);
        boolean q6 = a == KAITensorType.Q6_K
                && b == KAITensorType.Q6_K
                && (c == null || c == KAITensorType.Q6_K);
        if (q4) {
            q4BoundaryBytes += delta;
            q4Rows += rows;
        } else if (q6) {
            q6BoundaryBytes += delta;
            q6Rows += rows;
        } else {
            mixedBoundaryBytes += delta;
            mixedRows += rows;
        }
    }

    public static void resetDecode() {
        q4BoundaryBytes = 0L;
        q6BoundaryBytes = 0L;
        mixedBoundaryBytes = 0L;
        q4Rows = 0L;
        q6Rows = 0L;
        mixedRows = 0L;
        tokenTrackedBytes = 0L;
        tokenQ4Bytes = 0L;
        tokenQ6Bytes = 0L;
        tokenMixedBytes = 0L;
        tokenOtherBytes = 0L;
        recordedTokens = 0;
    }

    /** Record one token after llama.decode() has completed. */
    public static void recordToken(
            int tokenIndex,
            long trackedBefore,
            long q4Before,
            long q6Before,
            long mixedBefore) {
        if (!available() || trackedBefore < 0L) return;
        long trackedAfter = markTrackedThreads();
        long tracked = Math.max(0L, trackedAfter - trackedBefore);
        long q4 = Math.max(0L, q4BoundaryBytes - q4Before);
        long q6 = Math.max(0L, q6BoundaryBytes - q6Before);
        long mixed = Math.max(0L, mixedBoundaryBytes - mixedBefore);
        long other = Math.max(0L, tracked - q4 - q6 - mixed);
        tokenTrackedBytes += tracked;
        tokenQ4Bytes += q4;
        tokenQ6Bytes += q6;
        tokenMixedBytes += mixed;
        tokenOtherBytes += other;
        recordedTokens++;
        System.out.printf(
                java.util.Locale.ROOT,
                "[KAI-ALLOC] token=%d tracked=%s q4=%s q6=%s mixed=%s other=%s q4Pct=%.2f q6Pct=%.2f%n",
                tokenIndex,
                humanBytes(tracked), humanBytes(q4), humanBytes(q6),
                humanBytes(mixed), humanBytes(other),
                tracked > 0L ? 100.0 * q4 / tracked : 0.0,
                tracked > 0L ? 100.0 * q6 / tracked : 0.0);
    }

    public static long q4AllocatedBytes() { return q4BoundaryBytes; }
    public static long q6AllocatedBytes() { return q6BoundaryBytes; }
    public static long mixedAllocatedBytes() { return mixedBoundaryBytes; }
    public static long q4Rows() { return q4Rows; }
    public static long q6Rows() { return q6Rows; }
    public static long mixedRows() { return mixedRows; }
    public static long tokenTrackedBytes() { return tokenTrackedBytes; }
    public static long tokenQ4Bytes() { return tokenQ4Bytes; }
    public static long tokenQ6Bytes() { return tokenQ6Bytes; }
    public static long tokenMixedBytes() { return tokenMixedBytes; }
    public static long tokenOtherBytes() { return tokenOtherBytes; }
    public static int recordedTokens() { return recordedTokens; }
    public static double q4BytesPerRow() {
        return q4Rows > 0L ? (double) q4BoundaryBytes / q4Rows : 0.0;
    }
    public static double q6BytesPerRow() {
        return q6Rows > 0L ? (double) q6BoundaryBytes / q6Rows : 0.0;
    }
    public static double mixedBytesPerRow() {
        return mixedRows > 0L ? (double) mixedBoundaryBytes / mixedRows : 0.0;
    }

    private static String humanBytes(long bytes) {
        if (bytes < 1024L) return bytes + " B";
        double kib = bytes / 1024.0;
        if (kib < 1024.0) return String.format(java.util.Locale.ROOT, "%.1f KiB", kib);
        double mib = kib / 1024.0;
        if (mib < 1024.0) return String.format(java.util.Locale.ROOT, "%.2f MiB", mib);
        return String.format(java.util.Locale.ROOT, "%.3f GiB", mib / 1024.0);
    }
}
