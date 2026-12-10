package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

/**
 * V6.32.0 production K-quant warmup immediately before a real prompt.
 *
 * <p>Q4 is intentionally unchanged from the V6.32.0/V6.32.0 path. Q6 now
 * uses an adaptive C2-stabilization ladder instead of repeating the same full
 * matrix ten times after HotSpot has already settled into a materializing
 * graph. The production Q6 kernel remains the regular
 * {@link KAIQ6KMemorySegmentF32RowKernel}; no production selector is changed.
 * If regular Q6 is still allocating after the initial pass, the probe varies
 * only the execution stimulus (worker-count ladder plus the historical V6.32.0
 * B2F diagnostic class) and then re-verifies the regular production class.
 * The B2F class is never promoted to production.</p>
 */
public final class KAIQ4Q6WarmupV62126Probe {

    private static final int Q6_INITIAL_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Stabilize.initialPasses", 3));
    private static final int Q6_LADDER_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Stabilize.ladderPassesPerThread", 1));
    private static final int Q6_STIMULUS_ROUNDS = Math.max(0, Math.min(4,
            Integer.getInteger("kai.cpu.q6Stabilize.stimulusRounds", 2)));
    private static final int Q6_VERIFY_PASSES = Math.max(2,
            Integer.getInteger("kai.cpu.q6Stabilize.verifyPasses", 6));
    private static final int Q6_REQUIRED_GOOD_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Stabilize.requiredGoodPasses", 2));
    private static final double Q6_GOOD_BYTES_PER_ROW = Math.max(0.0,
            Double.parseDouble(System.getProperty(
                    "kai.cpu.q6Stabilize.goodBytesPerRow", "1.0")));
    private static final double Q6_STABLE_TIME_PERCENT = Math.max(0.1,
            Double.parseDouble(System.getProperty(
                    "kai.cpu.q6Stabilize.stableTimePct", "5.0")));
    private static final int Q6_INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q6Stabilize.interPassSleepMs", 50)));
    private static final int Q6_COMPILER_POLL_MS = Math.max(10, Math.min(500,
            Integer.getInteger("kai.cpu.q6Stabilize.compilerPollMs", 50)));
    private static final int Q6_COMPILER_QUIET_POLLS = Math.max(1, Math.min(10,
            Integer.getInteger("kai.cpu.q6Stabilize.compilerQuietPolls", 2)));
    private static final int Q6_COMPILER_MAX_WAIT_MS = Math.max(Q6_COMPILER_POLL_MS,
            Math.min(5000, Integer.getInteger(
                    "kai.cpu.q6Stabilize.compilerMaxWaitMs", 1500)));

    private static volatile CombinedResult LAST_RESULT;
    private static volatile long LAST_COMPLETED_NANOS = -1L;

    private KAIQ4Q6WarmupV62126Probe() { }

    public static int q6InitialPasses() { return Q6_INITIAL_PASSES; }
    public static int q6LadderPassesPerThread() { return Q6_LADDER_PASSES; }
    public static int q6StimulusRounds() { return Q6_STIMULUS_ROUNDS; }
    public static int q6VerifyPasses() { return Q6_VERIFY_PASSES; }
    public static int q6RequiredGoodPasses() { return Q6_REQUIRED_GOOD_PASSES; }
    public static double q6GoodBytesPerRow() { return Q6_GOOD_BYTES_PER_ROW; }
    public static double q6StableTimePercent() { return Q6_STABLE_TIME_PERCENT; }
    public static int q6InterPassSleepMs() { return Q6_INTER_PASS_SETTLE_MS; }
    public static int q6CompilerPollMs() { return Q6_COMPILER_POLL_MS; }
    public static int q6CompilerQuietPolls() { return Q6_COMPILER_QUIET_POLLS; }
    public static int q6CompilerMaxWaitMs() { return Q6_COMPILER_MAX_WAIT_MS; }
    public static CombinedResult lastResult() { return LAST_RESULT; }

    public static double millisSinceLastWarmup() {
        long completed = LAST_COMPLETED_NANOS;
        return completed > 0L
                ? (System.nanoTime() - completed) / 1_000_000.0
                : Double.NaN;
    }

    /** Q6 first, Q4 last so the already-good Q4 body remains hot for prompt. */
    public static CombinedResult run(KAILlamaModel model, PhoenixGpuCompute compute) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(compute, "compute");
        if (compute.supportsCompute() && compute.supportsStorageBuffers()) {
            throw new IllegalStateException(
                    "V6.32.0 Q4+Q6 warmup targets CPU fallback; GPU compute is active");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            throw new IllegalStateException(
                    "V6.32.0 Q4+Q6 warmup requires allocation diagnostics: "
                            + KAICpuAllocationDiagnostics.status());
        }

        long totalStart = System.nanoTime();
        System.out.println("============================================================");
        System.out.println(" KAI Q4 + Q6 PRODUCTION WARMUP V6.32.0");
        System.out.println("============================================================");
        System.out.println("[KAI-KQUANT-WARMUP] order=Q6_ADAPTIVE_C2_STABILIZE_THEN_Q4_V4 context.profileWarmup=false fullTopology=false autotune=false q6Failover=false productionQ6Switch=false");

        Q6Result q6 = runQ6(model);
        // Do not alter the proven Q4 warmup implementation.
        KAIQ4WarmupV62122Probe.Result q4 = KAIQ4WarmupV62122Probe.run(model, compute);

        boolean q6Ready = q6.productionReady();
        boolean q4Ready = Double.isFinite(q4.finalBytesPerRow())
                && q4.finalBytesPerRow() <= KAIQ4WarmupV62122Probe.goodBytesPerRow();
        boolean ready = q6Ready && q4Ready;
        String status;
        if (ready) status = "READY_Q4_Q6_ALLOCATION_GOOD";
        else if (!q6Ready && q4Ready) status = "PARTIAL_Q6_BAD_Q4_GOOD";
        else if (q6Ready) status = "PARTIAL_Q6_GOOD_Q4_BAD";
        else status = "PARTIAL_Q6_BAD_Q4_BAD";

        long totalNanos = System.nanoTime() - totalStart;
        CombinedResult result = new CombinedResult(
                ready, status, q6Ready, q4Ready, q6, q4, totalNanos);
        LAST_RESULT = result;
        LAST_COMPLETED_NANOS = System.nanoTime();

        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-WARMUP] RESULT status=%s total.ms=%.3f threads=%d q6.alloc=%s q6.stop=%s q6.measurements=%d q6.final.B/row=%.6f q6.final.B/block=%.6f q4.alloc=%s q4.stop=%s q4.passes=%d q4.final.B/row=%.6f q4.final.B/block=%.6f%n",
                status, totalNanos / 1_000_000.0, q4.warmupThreads(),
                q6Ready ? "GOOD" : "BAD", q6.stopReason(), q6.measurements(),
                q6.finalBytesPerRow(), q6.finalBytesPerBlock(),
                q4Ready ? "GOOD" : "BAD", q4.stopReason(), q4.passes(),
                q4.finalBytesPerRow(), q4.finalBytesPerBlock());
        System.out.println("============================================================");
        return result;
    }

    private static Q6Result runQ6(KAILlamaModel model) {
        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ6(weights);
        if (matrix == null) {
            throw new IllegalStateException("No real Q6_K matrix found in loaded model");
        }
        if (!KAIQ6KMemorySegmentF32RowKernel.available()) {
            throw new IllegalStateException("Production Q6 regular F32-row unavailable: "
                    + KAIQ6KMemorySegmentF32RowKernel.status());
        }

        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];
        float[] stimulusOutput = new float[matrix.rows()];
        int blocksPerRow = matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS;
        int originalThreads = KAICpuParallelExecutor.threads();
        int requestedThreads = effectiveDecodeThreads(originalThreads);
        int selectedThreads = Math.max(1, Math.min(requestedThreads,
                KAICpuParallelExecutor.availableProcessors()));
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();

        int measurements = 0;
        int goodPasses = 0;
        int stimulusRuns = 0;
        int compilerQuietWaitMs = 0;
        double previousMs = Double.NaN;
        double bestMs = Double.POSITIVE_INFINITY;
        double bestBytesPerRow = Double.POSITIVE_INFINITY;
        double bestBytesPerBlock = Double.POSITIVE_INFINITY;
        Measure last = Measure.unmeasured();
        long totalCompilerDeltaMs = 0L;
        long totalGcDelta = 0L;
        long totalStart = System.nanoTime();
        String stopReason = "Q6_REGULAR_ALLOCATION_STILL_BAD";
        List<String> phases = new ArrayList<>();

        System.out.println("------------------------------------------------------------");
        System.out.println(" KAI Q6 ADAPTIVE C2 STABILIZATION V6.32.0");
        System.out.println("------------------------------------------------------------");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-STABILIZE] matrix=%s type=%s rows=%d cols=%d blocksPerRow=%d production.kernel=Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), blocksPerRow);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-STABILIZE] threads.requested=%d threads.effective=%d threads.original=%d uiOverride=%s initialPasses=%d ladder=%s ladderPasses=%d stimulusRounds=%d verifyPasses=%d requiredGood=%d good.B/row<=%.3f compilerPoll=%dms quietPolls=%d maxWait=%dms%n",
                requestedThreads, selectedThreads, originalThreads,
                KAICpuThreadAutotuner.uiThreadOverrideEnabled(),
                Q6_INITIAL_PASSES, threadLadder(selectedThreads), Q6_LADDER_PASSES,
                Q6_STIMULUS_ROUNDS, Q6_VERIFY_PASSES, Q6_REQUIRED_GOOD_PASSES,
                Q6_GOOD_BYTES_PER_ROW, Q6_COMPILER_POLL_MS,
                Q6_COMPILER_QUIET_POLLS, Q6_COMPILER_MAX_WAIT_MS);
        System.out.println("[KAI-Q6-STABILIZE] B2F is a JIT stimulus only; production remains REGULAR before/during/after this probe.");

        try {
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();

            // Phase 1: exact production worker count. If the regular class is
            // already allocation-free, do not perturb the JIT any further.
            phases.add("INITIAL");
            KAICpuParallelExecutor.setThreads(selectedThreads);
            for (int pass = 1; pass <= Q6_INITIAL_PASSES; pass++) {
                MeasureResult measured = measureRegular(
                        matrix, input, output, blocksPerRow, compiler,
                        "INITIAL", pass, selectedThreads, previousMs);
                measurements++;
                previousMs = measured.measure().ms();
                last = measured.measure();
                totalCompilerDeltaMs += nonNegative(measured.compilerDeltaMs());
                totalGcDelta += nonNegative(measured.gcDelta());
                bestMs = Math.min(bestMs, last.ms());
                bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                goodPasses = measured.allocationGood() ? goodPasses + 1 : 0;
                if (goodPasses >= Q6_REQUIRED_GOOD_PASSES) {
                    stopReason = "REGULAR_GOOD_INITIAL";
                    break;
                }
                settleQ6();
            }

            // Phase 2: reproduce the low-cost worker ladder that preceded the
            // historical V6.32.0 allocation-free Q6 state. The hot body is the
            // same regular class throughout; only outer dispatch concurrency changes.
            // We deliberately run the entire ladder, then verify at the selected
            // production count; good passes from different worker counts are not
            // combined into a false READY decision.
            if (goodPasses < Q6_REQUIRED_GOOD_PASSES) {
                phases.add("THREAD_LADDER");
                for (int ladderThreads : threadLadderValues(selectedThreads)) {
                    KAICpuParallelExecutor.setThreads(ladderThreads);
                    previousMs = Double.NaN;
                    for (int pass = 1; pass <= Q6_LADDER_PASSES; pass++) {
                        MeasureResult measured = measureRegular(
                                matrix, input, output, blocksPerRow, compiler,
                                "LADDER", pass, ladderThreads, previousMs);
                        measurements++;
                        previousMs = measured.measure().ms();
                        last = measured.measure();
                        totalCompilerDeltaMs += nonNegative(measured.compilerDeltaMs());
                        totalGcDelta += nonNegative(measured.gcDelta());
                        bestMs = Math.min(bestMs, last.ms());
                        bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                        bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                        settleQ6();
                    }
                }

                KAICpuParallelExecutor.setThreads(selectedThreads);
                previousMs = Double.NaN;
                goodPasses = 0;
                for (int pass = 1; pass <= Q6_REQUIRED_GOOD_PASSES; pass++) {
                    MeasureResult measured = measureRegular(
                            matrix, input, output, blocksPerRow, compiler,
                            "POST_LADDER", pass, selectedThreads, previousMs);
                    measurements++;
                    previousMs = measured.measure().ms();
                    last = measured.measure();
                    totalCompilerDeltaMs += nonNegative(measured.compilerDeltaMs());
                    totalGcDelta += nonNegative(measured.gcDelta());
                    bestMs = Math.min(bestMs, last.ms());
                    bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                    bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                    goodPasses = measured.allocationGood() ? goodPasses + 1 : 0;
                    settleQ6();
                }
                if (goodPasses >= Q6_REQUIRED_GOOD_PASSES) {
                    stopReason = "REGULAR_GOOD_THREAD_LADDER";
                }
            }

            // Phase 3: if C2 is still materializing Vector API values, use the
            // already-certified V6.32.0 B2F class only to create an alternate
            // compilation stimulus / compiler-queue interval. Then re-measure
            // the ORIGINAL regular class. We never switch production to B2F.
            if (goodPasses < Q6_REQUIRED_GOOD_PASSES
                    && Q6_STIMULUS_ROUNDS > 0
                    && KAIQ6KMemorySegmentF32RowB2FV62119Kernel.available()) {
                phases.add("B2F_STIMULUS");
                int stimulusThreads = Math.max(1,
                        Math.min(4, KAICpuParallelExecutor.availableProcessors()));
                for (int round = 1; round <= Q6_STIMULUS_ROUNDS
                        && goodPasses < Q6_REQUIRED_GOOD_PASSES; round++) {
                    KAICpuParallelExecutor.setThreads(stimulusThreads);
                    long compilerBefore = compilerMillis(compiler);
                    long gcBefore = gcCount();
                    long allocBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
                    long start = System.nanoTime();
                    matrix.q6IsolationB2FScalarV62119Into(input, stimulusOutput);
                    long elapsed = System.nanoTime() - start;
                    long allocAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
                    long compilerAfter = compilerMillis(compiler);
                    long gcAfter = gcCount();
                    long allocated = allocBefore >= 0L && allocAfter >= 0L
                            ? Math.max(0L, allocAfter - allocBefore) : -1L;
                    double bpr = allocated >= 0L
                            ? (double) allocated / matrix.rows() : Double.NaN;
                    double bpb = Double.isFinite(bpr) && blocksPerRow > 0
                            ? bpr / blocksPerRow : Double.NaN;
                    long compilerDelta = delta(compilerBefore, compilerAfter);
                    long gcDelta = delta(gcBefore, gcAfter);
                    stimulusRuns++;
                    totalCompilerDeltaMs += nonNegative(compilerDelta);
                    totalGcDelta += nonNegative(gcDelta);
                    System.out.printf(Locale.ROOT,
                            "[KAI-Q6-STABILIZE] stimulus.round=%d kind=B2F_DIAGNOSTIC threads=%d ms=%.3f B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f maxAbsVsRegular=%.9g production.switch=false%n",
                            round, stimulusThreads, elapsed / 1_000_000.0,
                            bpr, bpb, compilerDelta, gcDelta,
                            checksum(stimulusOutput), maxAbs(output, stimulusOutput));

                    int waited = waitForCompilerQuiet(compiler);
                    compilerQuietWaitMs += waited;
                    System.out.printf(Locale.ROOT,
                            "[KAI-Q6-STABILIZE] compiler.quiet.wait.ms=%d round=%d%n",
                            waited, round);

                    KAICpuParallelExecutor.setThreads(selectedThreads);
                    previousMs = Double.NaN;
                    // Immediate recheck of the exact regular production class.
                    MeasureResult measured = measureRegular(
                            matrix, input, output, blocksPerRow, compiler,
                            "POST_STIMULUS", round, selectedThreads, previousMs);
                    measurements++;
                    last = measured.measure();
                    previousMs = last.ms();
                    totalCompilerDeltaMs += nonNegative(measured.compilerDeltaMs());
                    totalGcDelta += nonNegative(measured.gcDelta());
                    bestMs = Math.min(bestMs, last.ms());
                    bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                    bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                    goodPasses = measured.allocationGood() ? 1 : 0;
                    settleQ6();
                }
            }

            // Phase 4: final selected-thread verification. This is the metric
            // that must map to production decode. Two allocation-good passes are
            // enough; timing stability is reported but does not veto a good C2
            // allocation state (the Q4 run proved timing jitter can be unrelated).
            KAICpuParallelExecutor.setThreads(selectedThreads);
            phases.add("FINAL_VERIFY");
            previousMs = Double.NaN;
            goodPasses = 0;
            for (int pass = 1; pass <= Q6_VERIFY_PASSES; pass++) {
                MeasureResult measured = measureRegular(
                        matrix, input, output, blocksPerRow, compiler,
                        "VERIFY", pass, selectedThreads, previousMs);
                measurements++;
                previousMs = measured.measure().ms();
                last = measured.measure();
                totalCompilerDeltaMs += nonNegative(measured.compilerDeltaMs());
                totalGcDelta += nonNegative(measured.gcDelta());
                bestMs = Math.min(bestMs, last.ms());
                bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                goodPasses = measured.allocationGood() ? goodPasses + 1 : 0;
                if (goodPasses >= Q6_REQUIRED_GOOD_PASSES) {
                    stopReason = "REGULAR_GOOD_FINAL_VERIFY";
                    break;
                }
                settleQ6();
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        boolean productionReady = Double.isFinite(last.bytesPerRow())
                && last.bytesPerRow() <= Q6_GOOD_BYTES_PER_ROW
                && goodPasses >= Q6_REQUIRED_GOOD_PASSES;
        if (!productionReady && stopReason.startsWith("REGULAR_GOOD_")) {
            stopReason = "Q6_REGULAR_ALLOCATION_STILL_BAD";
        }

        long totalNanos = System.nanoTime() - totalStart;
        Q6Result result = new Q6Result(
                productionReady, stopReason, matrix.name(), matrix.rows(), matrix.cols(),
                blocksPerRow, measurements, stimulusRuns, selectedThreads,
                originalThreads, totalNanos, bestMs, last.ms(), bestBytesPerRow,
                last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                last.checksum(), totalCompilerDeltaMs, totalGcDelta,
                compilerQuietWaitMs, String.join("->", phases));

        System.out.printf(Locale.ROOT,
                "[KAI-Q6-STABILIZE] RESULT ready=%s stop=%s measurements=%d stimulusRuns=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f best.B/block=%.6f final.B/block=%.6f compilerDelta.total.ms=%d compilerQuietWait.ms=%d gcDelta.total=%d phases=%s restored.threads=%d production.kernel=REGULAR%n",
                productionReady, stopReason, measurements, stimulusRuns,
                totalNanos / 1_000_000.0, bestMs, last.ms(), bestBytesPerRow,
                last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                totalCompilerDeltaMs, compilerQuietWaitMs, totalGcDelta,
                result.phases(), KAICpuParallelExecutor.threads());
        return result;
    }

    private static MeasureResult measureRegular(
            KAILlamaWeightMatrix matrix, float[] input, float[] output,
            int blocksPerRow, CompilationMXBean compiler,
            String phase, int pass, int threads, double previousMs) {
        long compilerBefore = compilerMillis(compiler);
        long gcBefore = gcCount();
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRegularV62120Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
        long compilerAfter = compilerMillis(compiler);
        long gcAfter = gcCount();

        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore) : -1L;
        double bytesPerRow = allocated >= 0L
                ? (double) allocated / matrix.rows() : Double.NaN;
        double bytesPerBlock = Double.isFinite(bytesPerRow) && blocksPerRow > 0
                ? bytesPerRow / blocksPerRow : Double.NaN;
        Measure measure = new Measure(elapsed / 1_000_000.0, allocated,
                bytesPerRow, bytesPerBlock, checksum(output));
        long compilerDelta = delta(compilerBefore, compilerAfter);
        long gcDelta = delta(gcBefore, gcAfter);
        double deltaPct = Double.isFinite(previousMs) && previousMs > 0.0
                ? Math.abs(measure.ms() - previousMs) * 100.0 / previousMs
                : Double.NaN;
        boolean allocationGood = Double.isFinite(bytesPerRow)
                && bytesPerRow <= Q6_GOOD_BYTES_PER_ROW;
        boolean timeStable = Double.isFinite(deltaPct)
                && deltaPct <= Q6_STABLE_TIME_PERCENT;

        System.out.printf(Locale.ROOT,
                "[KAI-Q6-STABILIZE] phase=%s pass=%02d threads=%d ms=%.3f deltaPct=%s B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f alloc.good=%s time.stable=%s%n",
                phase, pass, threads, measure.ms(),
                Double.isFinite(deltaPct)
                        ? String.format(Locale.ROOT, "%.3f", deltaPct) : "N/A",
                bytesPerRow, bytesPerBlock, compilerDelta, gcDelta,
                measure.checksum(), allocationGood, timeStable);
        return new MeasureResult(measure, compilerDelta, gcDelta,
                allocationGood, timeStable);
    }

    private static List<Integer> threadLadderValues(int selectedThreads) {
        Set<Integer> unique = new LinkedHashSet<>();
        int max = KAICpuParallelExecutor.availableProcessors();
        unique.add(Math.min(4, max));
        unique.add(Math.min(6, max));
        unique.add(Math.min(8, max));
        unique.add(Math.min(selectedThreads, max));
        unique.removeIf(v -> v == null || v < 1);
        return List.copyOf(unique);
    }

    private static String threadLadder(int selectedThreads) {
        return threadLadderValues(selectedThreads).toString();
    }

    private static int waitForCompilerQuiet(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) {
            settleMillis(Math.min(Q6_COMPILER_MAX_WAIT_MS, 250));
            return Math.min(Q6_COMPILER_MAX_WAIT_MS, 250);
        }
        int waited = 0;
        int quiet = 0;
        long previous = compilerMillis(compiler);
        while (waited < Q6_COMPILER_MAX_WAIT_MS && quiet < Q6_COMPILER_QUIET_POLLS) {
            settleMillis(Q6_COMPILER_POLL_MS);
            waited += Q6_COMPILER_POLL_MS;
            long current = compilerMillis(compiler);
            if (previous >= 0L && current >= 0L && current == previous) quiet++;
            else quiet = 0;
            previous = current;
        }
        return waited;
    }

    private static void settleQ6() {
        settleMillis(Q6_INTER_PASS_SETTLE_MS);
    }

    private static void settleMillis(int millis) {
        if (millis <= 0) return;
        try { Thread.sleep(millis); }
        catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); }
    }

    private static int effectiveDecodeThreads(int fallback) {
        if (KAICpuThreadAutotuner.uiThreadOverrideEnabled()) {
            return KAICpuThreadAutotuner.uiThreadOverrideThreads();
        }
        KAICpuThreadAutotuner.Result result = KAICpuThreadAutotuner.lastResult();
        if (result != null && result.decodeThreads() > 0) return result.decodeThreads();
        return fallback;
    }

    private static long compilerMillis(CompilationMXBean compiler) {
        if (compiler == null || !compiler.isCompilationTimeMonitoringSupported()) return -1L;
        try { return compiler.getTotalCompilationTime(); }
        catch (Throwable ignored) { return -1L; }
    }

    private static long gcCount() {
        long total = 0L;
        boolean available = false;
        for (GarbageCollectorMXBean gc : ManagementFactory.getGarbageCollectorMXBeans()) {
            long count = gc.getCollectionCount();
            if (count >= 0L) {
                total += count;
                available = true;
            }
        }
        return available ? total : -1L;
    }

    private static long delta(long before, long after) {
        return before >= 0L && after >= 0L ? Math.max(0L, after - before) : -1L;
    }

    private static long nonNegative(long value) {
        return value >= 0L ? value : 0L;
    }

    private static double checksum(float[] output) {
        double sum = 0.0;
        for (int i = 0; i < output.length; i++) {
            sum += output[i] * (1.0 + (i & 15) * 0.0001);
        }
        return sum;
    }

    private static double maxAbs(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        double max = 0.0;
        for (int i = 0; i < n; i++) {
            max = Math.max(max, Math.abs((double) a[i] - b[i]));
        }
        return max;
    }

    private static float[] deterministicVector(int size) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            int signed = ((i * 17 + 13) & 255) - 128;
            out[i] = signed / 128.0f;
        }
        return out;
    }

    /** Middle-layer FFN down is representative of the dominant Q6 decode role. */
    private static KAILlamaWeightMatrix representativeQ6(KAILlamaForwardWeights weights) {
        KAILlamaDecoderWeights decoder = weights.decoder();
        int count = decoder.layerCount();
        int middle = count / 2;
        for (int offset = 0; offset < count; offset++) {
            int layerIndex = (middle + offset) % count;
            KAILlamaWeightMatrix down = decoder.layer(layerIndex).ffnDown();
            if (down.type() == KAITensorType.Q6_K) return down;
        }
        if (weights.output().type() == KAITensorType.Q6_K) return weights.output();
        for (int layerIndex = 0; layerIndex < count; layerIndex++) {
            KAILlamaTransformerBlockWeights layer = decoder.layer(layerIndex);
            KAILlamaWeightMatrix[] candidates = {
                    layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                    layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix candidate : candidates) {
                if (candidate.type() == KAITensorType.Q6_K) return candidate;
            }
        }
        return null;
    }

    private record Measure(double ms, long allocatedBytes, double bytesPerRow,
                           double bytesPerBlock, double checksum) {
        static Measure unmeasured() {
            return new Measure(Double.NaN, -1L, Double.NaN, Double.NaN, Double.NaN);
        }
    }

    private record MeasureResult(Measure measure, long compilerDeltaMs,
                                 long gcDelta, boolean allocationGood,
                                 boolean timeStable) { }

    public record Q6Result(boolean productionReady, String stopReason,
                           String matrix, int rows, int cols, int blocksPerRow,
                           int measurements, int stimulusRuns,
                           int warmupThreads, int restoredThreads, long totalNanos,
                           double bestMs, double finalMs,
                           double bestBytesPerRow, double finalBytesPerRow,
                           double bestBytesPerBlock, double finalBytesPerBlock,
                           double checksum, long compilerDeltaMillis, long gcDelta,
                           int compilerQuietWaitMillis, String phases) { }

    public record CombinedResult(boolean stable, String status,
                                 boolean q6AllocationReady,
                                 boolean q4AllocationReady,
                                 Q6Result q6,
                                 KAIQ4WarmupV62122Probe.Result q4,
                                 long totalNanos) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q4+Q6 warmup complete: status=%s threads=%d total=%.3f ms | Q6 alloc=%s stop=%s measurements=%d stimulus=%d final=%.3f ms %.6f B/row %.6f B/block phases=%s | Q4 alloc=%s stop=%s passes=%d final=%.3f ms %.6f B/row %.6f B/block; production Q6 remains regular",
                    status, q4.warmupThreads(), totalNanos / 1_000_000.0,
                    q6AllocationReady ? "GOOD" : "BAD", q6.stopReason(),
                    q6.measurements(), q6.stimulusRuns(), q6.finalMs(),
                    q6.finalBytesPerRow(), q6.finalBytesPerBlock(), q6.phases(),
                    q4AllocationReady ? "GOOD" : "BAD", q4.stopReason(), q4.passes(),
                    q4.finalMs(), q4.finalBytesPerRow(), q4.finalBytesPerBlock());
        }
    }
}
