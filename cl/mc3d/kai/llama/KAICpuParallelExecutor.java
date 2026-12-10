package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Shared CPU row-parallel executor for KAI tensor fallbacks.
 *
 * V6.32.0 replaces per-MATVEC Callable/Future/List creation with one
 * persistent worker team synchronized by two reusable Phasers. The hot
 * dispatch itself therefore creates no job/future objects. The physical team
 * remains sized to the logical CPUs while the autotuner can select a smaller
 * active subset when that is actually faster.
 *
 * Worker priority is deliberately below the normal Swing/AWT control threads;
 * this protects EDT/Java2D scheduling without throwing away mathematical
 * workers. V6.32.0 treats both full saturation and the near-saturated
 * N-1-worker regime as fairness-sensitive. This is required because the
 * inference/control thread itself consumes CPU in addition to the worker team.
 * A sparse cooperative yield at projection boundaries gives EDT/Java2D and the
 * OS another scheduling opportunity without changing tensor mathematics.
 *
 * CPU only: this class does not alter Phoenix/AWT/OpenGL routing.
 */
public final class KAICpuParallelExecutor {

    private static final int AVAILABLE_PROCESSORS =
            Math.max(1, Runtime.getRuntime().availableProcessors());

    private static final boolean ENABLED =
            Boolean.parseBoolean(System.getProperty("kai.cpu.parallel", "true"));

    private static final int POOL_THREADS = AVAILABLE_PROCESSORS;

    private static final boolean THREAD_OVERRIDE =
            System.getProperty("kai.cpu.threads") != null;

    /**
     * V6.32.0: start conservatively at four active workers. The persistent
     * daemon team remains full-size so changing the measured active subset
     * never rebuilds threads, but startup/JIT/AWT no longer begins by occupying
     * every logical processor. An explicit -Dkai.cpu.threads still wins.
     */
    private static final int DEFAULT_ACTIVE_THREADS = Math.min(4, AVAILABLE_PROCESSORS);

    private static final AtomicInteger ACTIVE_THREADS = new AtomicInteger(clamp(
            Integer.getInteger("kai.cpu.threads", DEFAULT_ACTIVE_THREADS),
            1,
            AVAILABLE_PROCESSORS));

    private static final int MIN_ROWS = Math.max(
            1,
            Integer.getInteger("kai.cpu.parallel.minRows", 128));

    private static final long MIN_OPS = Math.max(
            1L,
            Long.getLong("kai.cpu.parallel.minOps", 262_144L));

    private static final int WORKER_PRIORITY = clamp(
            Integer.getInteger("kai.cpu.workerPriority", Thread.NORM_PRIORITY - 1),
            Thread.MIN_PRIORITY,
            Thread.MAX_PRIORITY);

    private static final boolean COOPERATIVE_YIELD = Boolean.parseBoolean(
            System.getProperty("kai.cpu.cooperativeYield", "true"));

    private static final int YIELD_EVERY = Math.max(1,
            Integer.getInteger("kai.cpu.yieldEvery", 8));

    /**
     * V6.32.0 fairness threshold. With 16 logical processors this defaults to
     * 15 workers. The inference/control thread is outside the worker team, so
     * 15 workers can still saturate the scheduler enough to starve Swing EDT
     * and Java2D Queue Flusher even though one worker slot is nominally free.
     */
    private static final int YIELD_MIN_WORKERS = clamp(
            Integer.getInteger(
                    "kai.cpu.yieldMinWorkers",
                    Math.max(1, AVAILABLE_PROCESSORS - 1)),
            1,
            AVAILABLE_PROCESSORS);

    private static final AtomicLong PARALLEL_INVOCATIONS = new AtomicLong();
    private static final AtomicLong PARALLEL_LOGICAL_PROJECTIONS = new AtomicLong();
    private static final AtomicLong GROUPED_INVOCATIONS = new AtomicLong();
    private static final AtomicLong GROUPED_LOGICAL_PROJECTIONS = new AtomicLong();
    private static final AtomicLong WORKER_TASKS = new AtomicLong();
    private static final AtomicLong COOPERATIVE_YIELDS = new AtomicLong();

    // V6.32.0: cumulative dispatch/barrier profiler. Worker timing is written
    // into one slot per persistent worker, avoiding atomics in the hot task.
    private static final AtomicLong DISPATCH_START_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong DISPATCH_DONE_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong DISPATCH_WORKER_TOTAL_NANOS = new AtomicLong();
    private static final AtomicLong DISPATCH_WORKER_CRITICAL_NANOS = new AtomicLong();
    private static final AtomicInteger RUNNING_WORKERS = new AtomicInteger();
    private static final AtomicInteger PEAK_ACTIVE_WORKERS = new AtomicInteger();
    private static final ThreadLocal<Boolean> WORKER =
            ThreadLocal.withInitial(() -> Boolean.FALSE);
    // V6.32.0: stable worker identity for allocation diagnostics. The value is
    // assigned once at daemon startup; no per-dispatch object is created.
    private static final ThreadLocal<Integer> WORKER_INDEX =
            ThreadLocal.withInitial(() -> -1);
    private static final long[] WORKER_THREAD_IDS = new long[POOL_THREADS];

    private static final Object DISPATCH_LOCK = new Object();
    private static final Phaser START = new Phaser(POOL_THREADS + 1);
    private static final Phaser DONE = new Phaser(POOL_THREADS + 1);
    private static final AtomicReference<Throwable> WORKER_FAILURE = new AtomicReference<>();

    private static volatile RowRangeTask CURRENT_TASK;
    private static volatile IndexedWorkerTask CURRENT_INDEXED_TASK;
    private static volatile int CURRENT_ROWS;
    private static volatile int CURRENT_WORKERS;
    private static final long[] CURRENT_WORKER_NANOS = new long[POOL_THREADS];

    static {
        for (int index = 0; index < POOL_THREADS; index++) {
            final int workerIndex = index;
            Thread thread = new Thread(
                    () -> workerLoop(workerIndex),
                    "KAI-CPU-" + (workerIndex + 1));
            thread.setDaemon(true);
            thread.setPriority(WORKER_PRIORITY);
            thread.start();
        }
    }

    private KAICpuParallelExecutor() { }

    public static boolean enabled() {
        return ENABLED && ACTIVE_THREADS.get() > 1;
    }

    /** Effective worker count currently selected for one MATVEC. */
    public static int threads() { return ACTIVE_THREADS.get(); }

    /** Physical size of the persistent daemon team. */
    public static int poolThreads() { return POOL_THREADS; }

    public static boolean hasExplicitThreadOverride() { return THREAD_OVERRIDE; }
    public static int defaultActiveThreads() { return DEFAULT_ACTIVE_THREADS; }
    public static int availableProcessors() { return AVAILABLE_PROCESSORS; }
    public static int minRows() { return MIN_ROWS; }
    public static long minOps() { return MIN_OPS; }
    public static int workerPriority() { return WORKER_PRIORITY; }
    public static boolean cooperativeYieldEnabled() { return COOPERATIVE_YIELD; }
    public static int yieldEvery() { return YIELD_EVERY; }
    public static int yieldMinWorkers() { return YIELD_MIN_WORKERS; }
    public static long cooperativeYields() { return COOPERATIVE_YIELDS.get(); }

    /** True when the selected worker count is in the scheduler saturation band. */
    public static boolean fairnessSensitiveWorkerCount(int workers) {
        return workers >= YIELD_MIN_WORKERS;
    }

    /** Pure diagnostic form of the runtime cooperative-yield decision. */
    public static boolean cooperativeYieldDue(int workers, long invocation) {
        return COOPERATIVE_YIELD
                && fairnessSensitiveWorkerCount(workers)
                && invocation > 0L
                && invocation % YIELD_EVERY == 0L;
    }

    public static boolean isWorkerThread() {
        return Boolean.TRUE.equals(WORKER.get());
    }

    /** V6.32.0 allocation-diagnostic worker index, or -1 for non-worker threads. */
    public static int currentWorkerIndex() { return WORKER_INDEX.get(); }

    /** Stable platform-thread id for one persistent worker; 0 until started. */
    public static long workerThreadId(int workerIndex) {
        return workerIndex >= 0 && workerIndex < WORKER_THREAD_IDS.length
                ? WORKER_THREAD_IDS[workerIndex] : 0L;
    }

    public static long parallelInvocations() { return PARALLEL_INVOCATIONS.get(); }
    public static long parallelLogicalProjections() { return PARALLEL_LOGICAL_PROJECTIONS.get(); }
    public static long groupedInvocations() { return GROUPED_INVOCATIONS.get(); }
    public static long groupedLogicalProjections() { return GROUPED_LOGICAL_PROJECTIONS.get(); }
    public static long workerTasks() { return WORKER_TASKS.get(); }
    public static int activeWorkers() { return RUNNING_WORKERS.get(); }
    public static int peakActiveWorkers() { return PEAK_ACTIVE_WORKERS.get(); }

    public static void resetPeakActiveWorkers() {
        PEAK_ACTIVE_WORKERS.set(RUNNING_WORKERS.get());
    }

    /** Runtime worker selection; the persistent team itself is never rebuilt. */
    public static int setThreads(int threads) {
        int selected = clamp(threads, 1, AVAILABLE_PROCESSORS);
        ACTIVE_THREADS.set(selected);
        return selected;
    }

    /** True when a rows x cols MATVEC is large enough to amortize dispatch. */
    public static boolean willParallelize(int rows, int cols) {
        if (rows <= 0 || cols <= 0) return false;
        long ops;
        try {
            ops = Math.multiplyExact((long) rows, (long) cols);
        } catch (ArithmeticException overflow) {
            ops = Long.MAX_VALUE;
        }
        return enabled()
                && !isWorkerThread()
                && rows >= MIN_ROWS
                && ops >= MIN_OPS;
    }

    /**
     * Executes one callback over contiguous row ranges. The worker team is
     * persistent, so there are no per-dispatch jobs, futures or lists.
     */
    public static boolean forRows(int rows, int cols, RowRangeTask task) {
        Objects.requireNonNull(task, "task");
        if (rows < 0) throw new IllegalArgumentException("rows must be >= 0");
        if (rows == 0) return false;

        if (!willParallelize(rows, cols)) {
            task.run(0, rows);
            return false;
        }

        final int workers = Math.min(ACTIVE_THREADS.get(), rows);
        return dispatch(rows, workers, 1, false, task, null);
    }

    /**
     * V6.32.0 grouped projection dispatch. One persistent-team wakeup can
     * execute several logically independent MATVEC projections that share an
     * activation (Q/K/V or FFN gate/up). The callback receives a stable worker
     * index and the active worker count and partitions each matrix itself.
     *
     * {@code rowsHint} is the largest output row count in the group and
     * {@code operations} is the sum of logical rows*cols across projections.
     */
    public static boolean forWorkerGroup(
            int rowsHint,
            long operations,
            int logicalProjections,
            IndexedWorkerTask task) {
        Objects.requireNonNull(task, "task");
        if (rowsHint <= 0) throw new IllegalArgumentException("rowsHint must be > 0");
        if (operations <= 0L) throw new IllegalArgumentException("operations must be > 0");
        if (logicalProjections < 2) {
            throw new IllegalArgumentException("grouped dispatch requires >= 2 logical projections");
        }

        boolean parallel = enabled()
                && !isWorkerThread()
                && rowsHint >= MIN_ROWS
                && operations >= MIN_OPS;
        if (!parallel) {
            task.run(0, 1);
            return false;
        }
        final int workers = Math.min(ACTIVE_THREADS.get(), rowsHint);
        return dispatch(rowsHint, workers, logicalProjections, true, null, task);
    }

    private static boolean dispatch(
            int rows,
            int workers,
            int logicalProjections,
            boolean grouped,
            RowRangeTask rowTask,
            IndexedWorkerTask indexedTask) {

        final long logicalBefore;
        synchronized (DISPATCH_LOCK) {
            WORKER_FAILURE.set(null);
            CURRENT_TASK = rowTask;
            CURRENT_INDEXED_TASK = indexedTask;
            CURRENT_ROWS = rows;
            CURRENT_WORKERS = workers;
            Arrays.fill(CURRENT_WORKER_NANOS, 0L);

            PARALLEL_INVOCATIONS.incrementAndGet();
            logicalBefore = PARALLEL_LOGICAL_PROJECTIONS.getAndAdd(logicalProjections);
            if (grouped) {
                GROUPED_INVOCATIONS.incrementAndGet();
                GROUPED_LOGICAL_PROJECTIONS.addAndGet(logicalProjections);
            }
            WORKER_TASKS.addAndGet(workers);

            long startWaitBegin = System.nanoTime();
            START.arriveAndAwaitAdvance();
            DISPATCH_START_WAIT_NANOS.addAndGet(System.nanoTime() - startWaitBegin);

            long doneWaitBegin = System.nanoTime();
            DONE.arriveAndAwaitAdvance();
            DISPATCH_DONE_WAIT_NANOS.addAndGet(System.nanoTime() - doneWaitBegin);

            long workerTotal = 0L;
            long workerCritical = 0L;
            for (int i = 0; i < workers; i++) {
                long nanos = CURRENT_WORKER_NANOS[i];
                workerTotal += nanos;
                workerCritical = Math.max(workerCritical, nanos);
            }
            DISPATCH_WORKER_TOTAL_NANOS.addAndGet(workerTotal);
            DISPATCH_WORKER_CRITICAL_NANOS.addAndGet(workerCritical);

            CURRENT_TASK = null;
            CURRENT_INDEXED_TASK = null;
            Throwable failure = WORKER_FAILURE.getAndSet(null);
            if (failure != null) rethrowWorkerFailure(failure);
        }

        // Preserve V6.32.0 fairness cadence in logical-projection space.
        // Grouping therefore removes barriers without silently reducing the
        // scheduling opportunities previously provided every YIELD_EVERY
        // projections.
        long logicalAfter = logicalBefore + logicalProjections;
        boolean crossedYieldBoundary = logicalBefore / YIELD_EVERY
                != logicalAfter / YIELD_EVERY;
        if (COOPERATIVE_YIELD
                && fairnessSensitiveWorkerCount(workers)
                && crossedYieldBoundary) {
            COOPERATIVE_YIELDS.incrementAndGet();
            Thread.yield();
        }
        return true;
    }

    /** Reset only the V6.32.0 dispatch timing/group counters. */
    public static void resetDispatchProfile() {
        DISPATCH_START_WAIT_NANOS.set(0L);
        DISPATCH_DONE_WAIT_NANOS.set(0L);
        DISPATCH_WORKER_TOTAL_NANOS.set(0L);
        DISPATCH_WORKER_CRITICAL_NANOS.set(0L);
        GROUPED_INVOCATIONS.set(0L);
        GROUPED_LOGICAL_PROJECTIONS.set(0L);
    }

    public static DispatchProfile dispatchProfile() {
        long done = DISPATCH_DONE_WAIT_NANOS.get();
        long critical = DISPATCH_WORKER_CRITICAL_NANOS.get();
        return new DispatchProfile(
                DISPATCH_START_WAIT_NANOS.get(),
                done,
                DISPATCH_WORKER_TOTAL_NANOS.get(),
                critical,
                Math.max(0L, done - critical),
                GROUPED_INVOCATIONS.get(),
                GROUPED_LOGICAL_PROJECTIONS.get());
    }

    private static void workerLoop(int workerIndex) {
        WORKER.set(Boolean.TRUE);
        WORKER_INDEX.set(workerIndex);
        WORKER_THREAD_IDS[workerIndex] = Thread.currentThread().threadId();
        for (;;) {
            START.arriveAndAwaitAdvance();
            RowRangeTask task = CURRENT_TASK;
            IndexedWorkerTask indexedTask = CURRENT_INDEXED_TASK;
            int workers = CURRENT_WORKERS;
            int rows = CURRENT_ROWS;
            if ((task != null || indexedTask != null) && workerIndex < workers) {
                int active = RUNNING_WORKERS.incrementAndGet();
                PEAK_ACTIVE_WORKERS.accumulateAndGet(active, Math::max);
                long workerStart = System.nanoTime();
                try {
                    if (indexedTask != null) {
                        indexedTask.run(workerIndex, workers);
                    } else {
                        int chunk = (rows + workers - 1) / workers;
                        int from = workerIndex * chunk;
                        int to = Math.min(rows, from + chunk);
                        if (from < to) task.run(from, to);
                    }
                } catch (Throwable failure) {
                    WORKER_FAILURE.compareAndSet(null, failure);
                } finally {
                    CURRENT_WORKER_NANOS[workerIndex] = System.nanoTime() - workerStart;
                    RUNNING_WORKERS.decrementAndGet();
                }
            }
            DONE.arriveAndAwaitAdvance();
        }
    }

    private static void rethrowWorkerFailure(Throwable cause) {
        if (cause instanceof RuntimeException runtime) throw runtime;
        if (cause instanceof Error error) throw error;
        throw new IllegalStateException("KAI CPU parallel MATVEC worker failed", cause);
    }

    @FunctionalInterface
    public interface RowRangeTask {
        void run(int startInclusive, int endExclusive);
    }

    @FunctionalInterface
    public interface IndexedWorkerTask {
        void run(int workerIndex, int workerCount);
    }

    public record DispatchProfile(
            long startWaitNanos,
            long doneWaitNanos,
            long workerTotalNanos,
            long workerCriticalNanos,
            long completionTailNanos,
            long groupedDispatches,
            long groupedLogicalProjections) {
        public double startWaitMillis() { return startWaitNanos / 1_000_000.0; }
        public double doneWaitMillis() { return doneWaitNanos / 1_000_000.0; }
        public double workerTotalMillis() { return workerTotalNanos / 1_000_000.0; }
        public double workerCriticalMillis() { return workerCriticalNanos / 1_000_000.0; }
        public double completionTailMillis() { return completionTailNanos / 1_000_000.0; }
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }
}
