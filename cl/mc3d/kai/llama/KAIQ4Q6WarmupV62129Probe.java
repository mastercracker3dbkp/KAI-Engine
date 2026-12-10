package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.management.CompilationMXBean;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 production K-quant warmup driven by the explicit Q4+Q6 Warmup button.
 *
 * <p>The warmup is deliberately not an autotuner. It executes the already
 * selected/known production kernels only: regular Q6 F32-row first, then Q4
 * V4 last. Both use real GGUF matrices and the same effective decode worker
 * count from the explicit UI override when present, otherwise the current executor.
 * V6.32.0 added deterministic button-local Q6 failover. V6.32.0 added the symmetric Q4 FMA2 path. V6.32.0 made Q4 promotion
 * multi-objective. V6.32.0 adds the already-certified V3 castShape/broadcast
 * kernel ahead of V2/FMA2 so the explicit button can determine whether a
 * different Vector API topology escapes the Java 25 allocation regression.
 * V6.32.0 adds a late isolated-class V3 recovery identity. It runs only after
 * the regular V3/V2/FMA2 sequence failed promotion, giving C2 a fresh method
 * identity without changing the V3 math. Every candidate must pass the
 * allocation gate, checksum validation, and a warmup-time slowdown guard. This
 * prevents a low-allocation but dramatically slower fallback from becoming the
 * production decode kernel. No
 * persistent profile or measured autotune path is consulted.</p>
 */
public final class KAIQ4Q6WarmupV62129Probe {

    private static final int Q6_MIN_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Warmup.minPasses", 3));
    private static final int Q6_MAX_PASSES = Math.max(Q6_MIN_PASSES,
            Integer.getInteger("kai.cpu.q6Warmup.maxPasses", 10));
    private static final int Q6_REQUIRED_STABLE_PASSES = Math.max(1,
            Integer.getInteger("kai.cpu.q6Warmup.requiredStablePasses", 2));
    private static final double Q6_GOOD_BYTES_PER_ROW = Math.max(0.0,
            Double.parseDouble(System.getProperty("kai.cpu.q6Warmup.goodBytesPerRow", "1.0")));
    private static final double Q6_STABLE_TIME_PERCENT = Math.max(0.1,
            Double.parseDouble(System.getProperty("kai.cpu.q6Warmup.stableTimePct", "3.0")));
    private static final int Q6_INTER_PASS_SETTLE_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.q6Warmup.interPassSleepMs", 50)));
    private static final boolean Q6_FAILOVER_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q6Warmup.fma4Failover", "true"));
    private static final int Q6_FAILOVER_MAX_PASSES = Math.max(Q6_MIN_PASSES,
            Integer.getInteger("kai.cpu.q6Warmup.fma4MaxPasses", 6));
    private static final boolean Q4_V3_FAILOVER_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4Warmup.v3Failover", "true"));
    private static final int Q4_V3_FAILOVER_MAX_PASSES = Math.max(3,
            Integer.getInteger("kai.cpu.q4Warmup.v3MaxPasses", 6));
    private static final boolean Q4_V3_RECOVERY_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4Warmup.v3Recovery", "true"));
    private static final int Q4_V3_RECOVERY_MAX_PASSES = Math.max(3,
            Integer.getInteger("kai.cpu.q4Warmup.v3RecoveryMaxPasses", 6));
    private static final boolean Q4_V2_FAILOVER_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4Warmup.v2Failover", "true"));
    private static final int Q4_V2_FAILOVER_MAX_PASSES = Math.max(3,
            Integer.getInteger("kai.cpu.q4Warmup.v2MaxPasses", 6));
    private static final double Q4_FAILOVER_MAX_SLOWDOWN = Math.max(1.0,
            Double.parseDouble(System.getProperty("kai.cpu.q4Warmup.failoverMaxSlowdown", "1.75")));
    private static final boolean Q4_FAILOVER_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4Warmup.fma2Failover", "true"));
    private static final int Q4_FAILOVER_MAX_PASSES = Math.max(3,
            Integer.getInteger("kai.cpu.q4Warmup.fma2MaxPasses", 6));

    private static final String Q4_V4_KERNEL =
            "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
    private static final String Q4_V3_KERNEL =
            "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V3_CASTSHAPE_BROADCAST_FMA_1RED";
    private static final String Q4_V3_RECOVERY_KERNEL =
            "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V3_RECOVERY_CASTSHAPE_BROADCAST_FMA_1RED";
    private static final String Q4_V2_KERNEL =
            "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V2_B2F_SCALAR_FMA_1RED";
    private static final String Q4_FMA2_KERNEL = "Q4_K_PACKED_DUAL_NIBBLE_2ACC_FMA";
    private static final String Q6_REGULAR_KERNEL =
            "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
    private static final String Q6_FMA4_KERNEL = "Q6_K_PACKED_4ACC_FMA";

    private static volatile CombinedResult LAST_RESULT;
    private static volatile long LAST_COMPLETED_NANOS = -1L;

    private KAIQ4Q6WarmupV62129Probe() { }

    public static int q6MinPasses() { return Q6_MIN_PASSES; }
    public static int q6MaxPasses() { return Q6_MAX_PASSES; }
    public static int q6RequiredStablePasses() { return Q6_REQUIRED_STABLE_PASSES; }
    public static double q6GoodBytesPerRow() { return Q6_GOOD_BYTES_PER_ROW; }
    public static double q6StableTimePercent() { return Q6_STABLE_TIME_PERCENT; }
    public static int q6InterPassSleepMs() { return Q6_INTER_PASS_SETTLE_MS; }
    public static boolean q6Fma4FailoverEnabled() { return Q6_FAILOVER_ENABLED; }
    public static int q6Fma4MaxPasses() { return Q6_FAILOVER_MAX_PASSES; }
    public static boolean q4V3FailoverEnabled() { return Q4_V3_FAILOVER_ENABLED; }
    public static int q4V3MaxPasses() { return Q4_V3_FAILOVER_MAX_PASSES; }
    public static boolean q4V3RecoveryEnabled() { return Q4_V3_RECOVERY_ENABLED; }
    public static int q4V3RecoveryMaxPasses() { return Q4_V3_RECOVERY_MAX_PASSES; }
    public static boolean q4V2FailoverEnabled() { return Q4_V2_FAILOVER_ENABLED; }
    public static int q4V2MaxPasses() { return Q4_V2_FAILOVER_MAX_PASSES; }
    public static double q4FailoverMaxSlowdown() { return Q4_FAILOVER_MAX_SLOWDOWN; }
    public static boolean q4Fma2FailoverEnabled() { return Q4_FAILOVER_ENABLED; }
    public static int q4Fma2MaxPasses() { return Q4_FAILOVER_MAX_PASSES; }
    public static CombinedResult lastResult() { return LAST_RESULT; }

    public static double millisSinceLastWarmup() {
        long completed = LAST_COMPLETED_NANOS;
        return completed > 0L ? (System.nanoTime() - completed) / 1_000_000.0 : Double.NaN;
    }

    /** Q6 first, Q4 last so Q4 remains the final intensely exercised hot body. */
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
        KAICpuThreadAutotuner.clearWarmupNoAutotuneQ4Override();
        KAICpuThreadAutotuner.clearWarmupNoAutotuneQ6Override();
        System.out.println("============================================================");
        System.out.println(" KAI Q4 + Q6 PRODUCTION WARMUP V6.32.0");
        System.out.println("============================================================");
        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-WARMUP] order=Q6_REGULAR_THEN_OPTIONAL_FMA4_FAILOVER_THEN_Q4_V4_THEN_V3_THEN_V2_THEN_FMA2_THEN_V3_RECOVERY context.profileLookup=false context.profileWarmup=false fullTopology=false autotune=false q6Failover=%s q6Failover.maxPasses=%d q4V3=%s q4V3.maxPasses=%d q4V2=%s q4V2.maxPasses=%d q4Fma2=%s q4Fma2.maxPasses=%d q4.maxSlowdown=%.2fx threadSource=UI_OVERRIDE_OR_CURRENT_EXECUTOR%n",
                Q6_FAILOVER_ENABLED, Q6_FAILOVER_MAX_PASSES,
                Q4_V3_FAILOVER_ENABLED, Q4_V3_FAILOVER_MAX_PASSES,
                Q4_V2_FAILOVER_ENABLED, Q4_V2_FAILOVER_MAX_PASSES,
                Q4_FAILOVER_ENABLED, Q4_FAILOVER_MAX_PASSES, Q4_FAILOVER_MAX_SLOWDOWN);

        Q6Result q6 = runQ6(model);
        // Run the historical production V4 warmup first; if it stays allocation
        // degraded, V6.32.0 challenges it with the already-certified FMA2 path.
        KAIQ4WarmupV62122Probe.Result q4 = KAIQ4WarmupV62122Probe.run(model, compute);
        Q4Result q4Selection = selectQ4(model, q4);

        boolean q6AllocationGood = q6.stable();
        boolean q4AllocationGood = q4Selection.stable();
        boolean stable = q6AllocationGood && q4AllocationGood;
        if (!q6AllocationGood) {
            KAICpuThreadAutotuner.clearWarmupNoAutotuneQ6Override();
        }
        if (!q4AllocationGood) {
            KAICpuThreadAutotuner.clearWarmupNoAutotuneQ4Override();
        }
        String status;
        if (stable) status = "READY_Q4_Q6_ALLOCATION_GOOD";
        else if (!q6AllocationGood && !q4AllocationGood) status = "PARTIAL_Q6_BAD_Q4_BAD";
        else if (!q6AllocationGood) status = "PARTIAL_Q6_BAD_Q4_GOOD";
        else status = "PARTIAL_Q6_GOOD_Q4_BAD";

        long totalNanos = System.nanoTime() - totalStart;
        CombinedResult result = new CombinedResult(stable, status, q6, q4, q4Selection, totalNanos);
        LAST_RESULT = result;
        LAST_COMPLETED_NANOS = System.nanoTime();

        System.out.printf(Locale.ROOT,
                "[KAI-KQUANT-WARMUP] RESULT status=%s total.ms=%.3f threads=%d q6.status=%s q6.passes=%d q6.final.B/row=%.6f q6.final.B/block=%.6f q4.status=%s q4.passes=%d q4.final.B/row=%.6f q4.final.B/block=%.6f%n",
                status, totalNanos / 1_000_000.0, q4.warmupThreads(),
                q6.stopReason(), q6.passes(), q6.finalBytesPerRow(), q6.finalBytesPerBlock(),
                q4Selection.stopReason(), q4Selection.passes(), q4Selection.finalBytesPerRow(), q4Selection.finalBytesPerBlock());
        System.out.println("============================================================");
        return result;
    }

    private static Q4Result selectQ4(
            KAILlamaModel model, KAIQ4WarmupV62122Probe.Result primary) {
        boolean primaryGood = Double.isFinite(primary.finalBytesPerRow())
                && primary.finalBytesPerRow() <= KAIQ4WarmupV62122Probe.goodBytesPerRow();
        CandidateResult v3 = CandidateResult.notRun(Q4_V3_KERNEL);
        CandidateResult v2 = CandidateResult.notRun(Q4_V2_KERNEL);
        CandidateResult fma2 = CandidateResult.notRun(Q4_FMA2_KERNEL);
        CandidateResult v3Recovery = CandidateResult.notRun(Q4_V3_RECOVERY_KERNEL);
        CandidateResult chosen = null;
        boolean failoverRan = false;
        boolean checksumMatch = true;
        double primaryBestMs = primary.bestMs();

        if (!primaryGood && KAIQ4_KCodec.autoDecodeMode()) {
            if (Q4_V3_FAILOVER_ENABLED) {
                failoverRan = true;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] FAILOVER begin primary.status=%s primary.B/row=%.6f primary.best.ms=%.3f candidate=%s maxPasses=%d maxSlowdown=%.2fx%n",
                        primary.stopReason(), primary.finalBytesPerRow(), primaryBestMs,
                        Q4_V3_KERNEL, Q4_V3_FAILOVER_MAX_PASSES, Q4_FAILOVER_MAX_SLOWDOWN);
                v3 = runQ4V3Candidate(model, primary.warmupThreads());
                boolean ck = checksumsMatch(primary.checksum(), v3.checksum());
                boolean timeOk = Double.isFinite(v3.bestMs()) && Double.isFinite(primaryBestMs)
                        && v3.bestMs() <= primaryBestMs * Q4_FAILOVER_MAX_SLOWDOWN;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] candidate.GATE kernel=%s alloc=%s checksum=%s time=%s slowdown=%.3fx limit=%.3fx%n",
                        Q4_V3_KERNEL, v3.stable(), ck, timeOk,
                        v3.bestMs() / Math.max(1.0e-9, primaryBestMs), Q4_FAILOVER_MAX_SLOWDOWN);
                if (v3.stable() && ck && timeOk) chosen = v3;
            }
            if (chosen == null && Q4_V2_FAILOVER_ENABLED) {
                failoverRan = true;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] FAILOVER begin primary.status=%s primary.B/row=%.6f primary.best.ms=%.3f candidate=%s maxPasses=%d maxSlowdown=%.2fx%n",
                        primary.stopReason(), primary.finalBytesPerRow(), primaryBestMs,
                        Q4_V2_KERNEL, Q4_V2_FAILOVER_MAX_PASSES, Q4_FAILOVER_MAX_SLOWDOWN);
                v2 = runQ4V2Candidate(model, primary.warmupThreads());
                boolean ck = checksumsMatch(primary.checksum(), v2.checksum());
                boolean timeOk = Double.isFinite(v2.bestMs()) && Double.isFinite(primaryBestMs)
                        && v2.bestMs() <= primaryBestMs * Q4_FAILOVER_MAX_SLOWDOWN;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] candidate.GATE kernel=%s alloc=%s checksum=%s time=%s slowdown=%.3fx limit=%.3fx%n",
                        Q4_V2_KERNEL, v2.stable(), ck, timeOk,
                        v2.bestMs() / Math.max(1.0e-9, primaryBestMs), Q4_FAILOVER_MAX_SLOWDOWN);
                if (v2.stable() && ck && timeOk) chosen = v2;
            }
            if (chosen == null && Q4_FAILOVER_ENABLED) {
                failoverRan = true;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] FAILOVER continue candidate=%s maxPasses=%d maxSlowdown=%.2fx%n",
                        Q4_FMA2_KERNEL, Q4_FAILOVER_MAX_PASSES, Q4_FAILOVER_MAX_SLOWDOWN);
                fma2 = runQ4Fma2Candidate(model, primary.warmupThreads());
                boolean ck = checksumsMatch(primary.checksum(), fma2.checksum());
                boolean timeOk = Double.isFinite(fma2.bestMs()) && Double.isFinite(primaryBestMs)
                        && fma2.bestMs() <= primaryBestMs * Q4_FAILOVER_MAX_SLOWDOWN;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] candidate.GATE kernel=%s alloc=%s checksum=%s time=%s slowdown=%.3fx limit=%.3fx%n",
                        Q4_FMA2_KERNEL, fma2.stable(), ck, timeOk,
                        fma2.bestMs() / Math.max(1.0e-9, primaryBestMs), Q4_FAILOVER_MAX_SLOWDOWN);
                if (fma2.stable() && ck && timeOk) chosen = fma2;
            }
            // V6.32.0: if the original V3 identity compiled into an
            // allocation-escaping C2 state, retry the exact V3 math under a
            // fresh class identity after the other candidates have exercised
            // the compiler. Promotion still requires the same three gates.
            if (chosen == null && Q4_V3_RECOVERY_ENABLED) {
                failoverRan = true;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] RECOVERY begin candidate=%s maxPasses=%d maxSlowdown=%.2fx previousV3.B/row=%.6f fma2.B/row=%.6f%n",
                        Q4_V3_RECOVERY_KERNEL, Q4_V3_RECOVERY_MAX_PASSES,
                        Q4_FAILOVER_MAX_SLOWDOWN, v3.finalBytesPerRow(), fma2.finalBytesPerRow());
                v3Recovery = runQ4V3RecoveryCandidate(model, primary.warmupThreads());
                boolean ck = checksumsMatch(primary.checksum(), v3Recovery.checksum());
                boolean timeOk = Double.isFinite(v3Recovery.bestMs()) && Double.isFinite(primaryBestMs)
                        && v3Recovery.bestMs() <= primaryBestMs * Q4_FAILOVER_MAX_SLOWDOWN;
                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] candidate.GATE kernel=%s alloc=%s checksum=%s time=%s slowdown=%.3fx limit=%.3fx%n",
                        Q4_V3_RECOVERY_KERNEL, v3Recovery.stable(), ck, timeOk,
                        v3Recovery.bestMs() / Math.max(1.0e-9, primaryBestMs), Q4_FAILOVER_MAX_SLOWDOWN);
                if (v3Recovery.stable() && ck && timeOk) chosen = v3Recovery;
            }
        }

        boolean failoverSelected = chosen != null;
        String selectedKernel = failoverSelected ? chosen.kernel() : Q4_V4_KERNEL;
        boolean selectedGood = failoverSelected || primaryGood;
        checksumMatch = !failoverSelected || checksumsMatch(primary.checksum(), chosen.checksum());
        String stopReason = failoverSelected ? chosen.stopReason() : primary.stopReason();
        int passes = failoverSelected ? chosen.passes() : primary.passes();
        double bestMs = failoverSelected ? chosen.bestMs() : primary.bestMs();
        double finalMs = failoverSelected ? chosen.finalMs() : primary.finalMs();
        double bestBytesPerRow = failoverSelected ? chosen.bestBytesPerRow() : primary.bestBytesPerRow();
        double finalBytesPerRow = failoverSelected ? chosen.finalBytesPerRow() : primary.finalBytesPerRow();
        double bestBytesPerBlock = failoverSelected ? chosen.bestBytesPerBlock() : primary.bestBytesPerBlock();
        double finalBytesPerBlock = failoverSelected ? chosen.finalBytesPerBlock() : primary.finalBytesPerBlock();
        double checksum = failoverSelected ? chosen.checksum() : primary.checksum();

        if (selectedGood) KAICpuThreadAutotuner.setWarmupNoAutotuneQ4Override(selectedKernel);
        else KAICpuThreadAutotuner.clearWarmupNoAutotuneQ4Override();

        CandidateResult report = chosen != null ? chosen
                : (v3Recovery.passes() > 0 ? v3Recovery
                : (fma2.passes() > 0 ? fma2 : (v2.passes() > 0 ? v2 : v3)));
        Q4Result result = new Q4Result(
                selectedGood && checksumMatch, stopReason, selectedKernel, passes,
                primary.warmupThreads(), bestMs, finalMs, bestBytesPerRow,
                finalBytesPerRow, bestBytesPerBlock, finalBytesPerBlock, checksum,
                failoverRan, failoverSelected, checksumMatch, primary.stopReason(),
                primary.passes(), primary.finalBytesPerRow(), report.stopReason(),
                report.passes(), report.finalBytesPerRow());
        System.out.printf(Locale.ROOT,
                "[KAI-Q4-WARMUP] SELECTED status=%s kernel=%s failover.ran=%s failover.selected=%s primary.best.ms=%.3f selected.best.ms=%.3f selected.B/row=%.6f override=%s%n",
                result.stopReason(), selectedKernel, failoverRan, failoverSelected,
                primaryBestMs, bestMs, finalBytesPerRow, KAICpuThreadAutotuner.warmupNoAutotuneQ4Override());
        return result;
    }

    private static CandidateResult runQ4V3Candidate(
            KAILlamaModel model, int selectedThreads) {
        return runQ4F32Candidate(model, selectedThreads, Q4_V3_KERNEL,
                Q4_V3_FAILOVER_MAX_PASSES, 3);
    }

    private static CandidateResult runQ4V3RecoveryCandidate(
            KAILlamaModel model, int selectedThreads) {
        return runQ4F32Candidate(model, selectedThreads, Q4_V3_RECOVERY_KERNEL,
                Q4_V3_RECOVERY_MAX_PASSES, 39);
    }

    private static CandidateResult runQ4V2Candidate(
            KAILlamaModel model, int selectedThreads) {
        return runQ4F32Candidate(model, selectedThreads, Q4_V2_KERNEL,
                Q4_V2_FAILOVER_MAX_PASSES, 2);
    }

    private static CandidateResult runQ4F32Candidate(
            KAILlamaModel model, int selectedThreads, String kernel, int maxPasses, int variant) {
        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ4(weights);
        if (matrix == null) throw new IllegalStateException("No real Q4_K matrix found in loaded model");
        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];
        int blocksPerRow = matrix.cols() / KAIQ4_KCodec.BLOCK_ELEMENTS;
        int originalThreads = KAICpuParallelExecutor.threads();
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();
        int passes = 0, goodPasses = 0;
        double bestMs = Double.POSITIVE_INFINITY, bestBpr = Double.POSITIVE_INFINITY, bestBpb = Double.POSITIVE_INFINITY;
        Measure last = Measure.unmeasured();
        long totalStart = System.nanoTime(), compilerTotal = 0L, gcTotal = 0L;
        String stop = "MAX_PASSES_REACHED";
        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            for (int pass=1; pass<=maxPasses; pass++) {
                passes=pass; long cb=compilerMillis(compiler), gb=gcCount();
                long ab=KAICpuAllocationDiagnostics.markTrackedThreads(); long st=System.nanoTime();
                if (variant == 39) matrix.q4WarmupV3RecoveryV62169Into(input, output, matrix.rows());
                else if (variant == 3) matrix.q4WarmupV3V62167Into(input, output, matrix.rows());
                else if (variant == 2) matrix.q4WarmupV2V62165Into(input, output, matrix.rows());
                else throw new IllegalArgumentException("unsupported Q4 F32 warmup variant=" + variant);
                long el=System.nanoTime()-st; long aa=KAICpuAllocationDiagnostics.markTrackedThreads();
                long ca=compilerMillis(compiler), ga=gcCount();
                last=measureResult(el,ab,aa,matrix.rows(),blocksPerRow,output);
                if (cb>=0&&ca>=0) compilerTotal+=Math.max(0,ca-cb); if(gb>=0&&ga>=0) gcTotal+=Math.max(0,ga-gb);
                bestMs=Math.min(bestMs,last.ms()); bestBpr=Math.min(bestBpr,last.bytesPerRow()); bestBpb=Math.min(bestBpb,last.bytesPerBlock());
                boolean good=Double.isFinite(last.bytesPerRow()) && last.bytesPerRow()<=KAIQ4WarmupV62122Probe.goodBytesPerRow();
                goodPasses=good?goodPasses+1:0;
                System.out.printf(Locale.ROOT,"[KAI-Q4-WARMUP] candidate=%s pass=%02d threads=%d ms=%.3f B/row=%.6f checksum=%.9f alloc.good=%s good.count=%d%n",kernel,pass,selectedThreads,last.ms(),last.bytesPerRow(),last.checksum(),good,goodPasses);
                if(pass>=3&&goodPasses>=2){stop="ALLOCATION_GOOD";break;}
                settleQ6();
            }
        } finally { KAICpuParallelExecutor.setThreads(originalThreads); KAILlamaWeightMatrix.resetQ4KDecodeKernelStats(); KAICpuAllocationDiagnostics.resetDecode(); }
        long total=System.nanoTime()-totalStart;
        CandidateResult r=new CandidateResult("ALLOCATION_GOOD".equals(stop),stop,kernel,passes,total,bestMs,last.ms(),bestBpr,last.bytesPerRow(),bestBpb,last.bytesPerBlock(),last.checksum(),compilerTotal,gcTotal);
        System.out.printf(Locale.ROOT,"[KAI-Q4-WARMUP] candidate.RESULT kernel=%s status=%s passes=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f%n",kernel,stop,passes,total/1_000_000.0,bestMs,last.ms(),bestBpr,last.bytesPerRow());
        return r;
    }

    private static CandidateResult runQ4Fma2Candidate(
            KAILlamaModel model, int selectedThreads) {
        KAILlamaForwardWeights weights = KAILlamaForwardWeights.fromModel(model);
        KAILlamaWeightMatrix matrix = representativeQ4(weights);
        if (matrix == null) {
            throw new IllegalStateException("No real Q4_K matrix found in loaded model");
        }
        float[] input = deterministicVector(matrix.cols());
        float[] output = new float[matrix.rows()];
        int blocksPerRow = matrix.cols() / KAIQ4_KCodec.BLOCK_ELEMENTS;
        int originalThreads = KAICpuParallelExecutor.threads();
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();
        int passes = 0;
        int goodPasses = 0;
        double previousMs = Double.NaN;
        double bestMs = Double.POSITIVE_INFINITY;
        double bestBytesPerRow = Double.POSITIVE_INFINITY;
        double bestBytesPerBlock = Double.POSITIVE_INFINITY;
        Measure last = Measure.unmeasured();
        long totalCompilerDeltaMs = 0L;
        long totalGcDelta = 0L;
        long totalStart = System.nanoTime();
        String stopReason = "MAX_PASSES_REACHED";

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            for (int pass = 1; pass <= Q4_FAILOVER_MAX_PASSES; pass++) {
                passes = pass;
                long compilerBefore = compilerMillis(compiler);
                long gcBefore = gcCount();
                long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
                long start = System.nanoTime();
                matrix.q4WarmupFma2V62164Into(input, output, matrix.rows());
                long elapsed = System.nanoTime() - start;
                long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
                long compilerAfter = compilerMillis(compiler);
                long gcAfter = gcCount();
                last = measureResult(elapsed, allocationBefore, allocationAfter,
                        matrix.rows(), blocksPerRow, output);

                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
                long gcDelta = gcBefore >= 0L && gcAfter >= 0L
                        ? Math.max(0L, gcAfter - gcBefore) : -1L;
                if (compilerDelta >= 0L) totalCompilerDeltaMs += compilerDelta;
                if (gcDelta >= 0L) totalGcDelta += gcDelta;
                bestMs = Math.min(bestMs, last.ms());
                bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());
                double deltaPct = Double.isFinite(previousMs) && previousMs > 0.0
                        ? Math.abs(last.ms() - previousMs) * 100.0 / previousMs : Double.NaN;
                boolean allocationGood = Double.isFinite(last.bytesPerRow())
                        && last.bytesPerRow() <= KAIQ4WarmupV62122Probe.goodBytesPerRow();
                goodPasses = allocationGood ? goodPasses + 1 : 0;

                System.out.printf(Locale.ROOT,
                        "[KAI-Q4-WARMUP] candidate=%s pass=%02d threads=%d ms=%.3f deltaPct=%s B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f alloc.good=%s good.count=%d%n",
                        Q4_FMA2_KERNEL, pass, selectedThreads, last.ms(),
                        Double.isFinite(deltaPct) ? String.format(Locale.ROOT, "%.3f", deltaPct) : "N/A",
                        last.bytesPerRow(), last.bytesPerBlock(), compilerDelta, gcDelta,
                        last.checksum(), allocationGood, goodPasses);

                if (pass >= 3 && goodPasses >= 2) {
                    stopReason = "ALLOCATION_GOOD";
                    break;
                }
                previousMs = last.ms();
                settleQ6();
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        long totalNanos = System.nanoTime() - totalStart;
        CandidateResult result = new CandidateResult(
                "ALLOCATION_GOOD".equals(stopReason), stopReason, Q4_FMA2_KERNEL,
                passes, totalNanos, bestMs, last.ms(), bestBytesPerRow,
                last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                last.checksum(), totalCompilerDeltaMs, totalGcDelta);
        System.out.printf(Locale.ROOT,
                "[KAI-Q4-WARMUP] candidate.RESULT kernel=%s status=%s passes=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f best.B/block=%.6f final.B/block=%.6f compilerDelta.total.ms=%d gcDelta.total=%d%n",
                Q4_FMA2_KERNEL, stopReason, passes, totalNanos / 1_000_000.0,
                bestMs, last.ms(), bestBytesPerRow, last.bytesPerRow(),
                bestBytesPerBlock, last.bytesPerBlock(), totalCompilerDeltaMs, totalGcDelta);
        return result;
    }

    private static KAILlamaWeightMatrix representativeQ4(KAILlamaForwardWeights weights) {
        KAILlamaDecoderWeights decoder = weights.decoder();
        int count = decoder.layerCount();
        int middle = count / 2;
        for (int offset = 0; offset < count; offset++) {
            int layerIndex = (middle + offset) % count;
            KAILlamaTransformerBlockWeights layer = decoder.layer(layerIndex);
            KAILlamaWeightMatrix[] preferred = {
                    layer.ffnGate(), layer.ffnUp(), layer.query(), layer.attentionOutput(),
                    layer.key(), layer.value(), layer.ffnDown()
            };
            for (KAILlamaWeightMatrix candidate : preferred) {
                if (candidate.type() == KAITensorType.Q4_K) return candidate;
            }
        }
        if (weights.output().type() == KAITensorType.Q4_K) return weights.output();
        return null;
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
        int blocksPerRow = matrix.cols() / KAIQ6_KCodec.BLOCK_ELEMENTS;
        int originalThreads = KAICpuParallelExecutor.threads();
        int requestedThreads = effectiveDecodeThreads(originalThreads);
        int selectedThreads = Math.max(1, Math.min(requestedThreads,
                KAICpuParallelExecutor.availableProcessors()));
        long totalStart = System.nanoTime();

        System.out.println("------------------------------------------------------------");
        System.out.println(" KAI Q6 PRODUCTION WARMUP / FAILOVER V6.32.0");
        System.out.println("------------------------------------------------------------");
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] matrix=%s type=%s rows=%d cols=%d blocksPerRow=%d primary=%s auto=%s failover.enabled=%s failover=%s%n",
                matrix.name(), matrix.type(), matrix.rows(), matrix.cols(), blocksPerRow,
                Q6_REGULAR_KERNEL, KAIQ6_KCodec.autoDecodeMode(),
                Q6_FAILOVER_ENABLED, Q6_FMA4_KERNEL);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] threads.requested=%d threads.effective=%d threads.original=%d uiOverride=%s minPasses=%d maxPasses=%d requiredGood=%d good.B/row<=%.3f stableTime<=%.2f%% interPassSleep.ms=%d%n",
                requestedThreads, selectedThreads, originalThreads,
                KAICpuThreadAutotuner.uiThreadOverrideEnabled(),
                Q6_MIN_PASSES, Q6_MAX_PASSES, Q6_REQUIRED_STABLE_PASSES,
                Q6_GOOD_BYTES_PER_ROW, Q6_STABLE_TIME_PERCENT, Q6_INTER_PASS_SETTLE_MS);

        CandidateResult primary = runQ6Candidate(
                matrix, input, output, blocksPerRow, selectedThreads, originalThreads,
                Q6_REGULAR_KERNEL, Q6_MAX_PASSES, false);

        CandidateResult selected = primary;
        CandidateResult failover = CandidateResult.notRun(Q6_FMA4_KERNEL);
        boolean failoverRan = false;
        boolean failoverSelected = false;
        boolean checksumMatch = true;

        if (!primary.stable()
                && Q6_FAILOVER_ENABLED
                && KAIQ6_KCodec.autoDecodeMode()) {
            failoverRan = true;
            System.out.printf(Locale.ROOT,
                    "[KAI-Q6-WARMUP] FAILOVER begin primary.status=%s primary.B/row=%.6f candidate=%s maxPasses=%d%n",
                    primary.stopReason(), primary.finalBytesPerRow(),
                    Q6_FMA4_KERNEL, Q6_FAILOVER_MAX_PASSES);
            failover = runQ6Candidate(
                    matrix, input, output, blocksPerRow, selectedThreads, originalThreads,
                    Q6_FMA4_KERNEL, Q6_FAILOVER_MAX_PASSES, true);
            checksumMatch = checksumsMatch(primary.checksum(), failover.checksum());
            if (failover.stable() && checksumMatch) {
                selected = failover;
                failoverSelected = true;
            }
        }

        if (selected.stable()) {
            String selectedKernel = failoverSelected ? Q6_FMA4_KERNEL : Q6_REGULAR_KERNEL;
            KAICpuThreadAutotuner.setWarmupNoAutotuneQ6Override(selectedKernel);
        } else {
            KAICpuThreadAutotuner.clearWarmupNoAutotuneQ6Override();
        }

        long totalNanos = System.nanoTime() - totalStart;
        String selectedKernel = failoverSelected ? Q6_FMA4_KERNEL : Q6_REGULAR_KERNEL;
        String finalStopReason = selected.stable()
                ? selected.stopReason()
                : (failoverRan && !checksumMatch ? "FAILOVER_CHECKSUM_MISMATCH" : selected.stopReason());
        boolean finalStable = selected.stable() && checksumMatch;

        Q6Result result = new Q6Result(
                finalStable, finalStopReason,
                matrix.name(), matrix.rows(), matrix.cols(), blocksPerRow,
                selected.passes(), selectedThreads, originalThreads, totalNanos,
                selected.bestMs(), selected.finalMs(), selected.bestBytesPerRow(), selected.finalBytesPerRow(),
                selected.bestBytesPerBlock(), selected.finalBytesPerBlock(), selected.checksum(),
                selected.compilerDeltaMillis(), selected.gcDelta(), selectedKernel,
                failoverRan, failoverSelected, checksumMatch,
                primary.stopReason(), primary.passes(), primary.finalBytesPerRow(),
                failover.stopReason(), failover.passes(), failover.finalBytesPerRow());

        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] SELECTED status=%s kernel=%s failover.ran=%s failover.selected=%s checksumMatch=%s total.ms=%.3f primary[%s passes=%d B/row=%.6f] failover[%s passes=%d B/row=%s] selected.B/row=%.6f override=%s restored.threads=%d%n",
                finalStopReason, selectedKernel, failoverRan, failoverSelected, checksumMatch,
                totalNanos / 1_000_000.0,
                primary.stopReason(), primary.passes(), primary.finalBytesPerRow(),
                failover.stopReason(), failover.passes(),
                Double.isFinite(failover.finalBytesPerRow())
                        ? String.format(Locale.ROOT, "%.6f", failover.finalBytesPerRow()) : "N/A",
                selected.finalBytesPerRow(),
                KAICpuThreadAutotuner.warmupNoAutotuneQ6Override(),
                KAICpuParallelExecutor.threads());
        return result;
    }

    private static CandidateResult runQ6Candidate(
            KAILlamaWeightMatrix matrix, float[] input, float[] output,
            int blocksPerRow, int selectedThreads, int originalThreads,
            String kernel, int maxPasses, boolean fma4) {
        CompilationMXBean compiler = ManagementFactory.getCompilationMXBean();
        int passes = 0;
        int goodPasses = 0;
        double previousMs = Double.NaN;
        double bestMs = Double.POSITIVE_INFINITY;
        double bestBytesPerRow = Double.POSITIVE_INFINITY;
        double bestBytesPerBlock = Double.POSITIVE_INFINITY;
        Measure last = Measure.unmeasured();
        long totalCompilerDeltaMs = 0L;
        long totalGcDelta = 0L;
        long totalStart = System.nanoTime();
        String stopReason = "MAX_PASSES_REACHED";

        try {
            KAICpuParallelExecutor.setThreads(selectedThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            for (int pass = 1; pass <= maxPasses; pass++) {
                passes = pass;
                long compilerBefore = compilerMillis(compiler);
                long gcBefore = gcCount();
                last = fma4
                        ? measureQ6Fma4(matrix, input, output, blocksPerRow)
                        : measureQ6Regular(matrix, input, output, blocksPerRow);
                long compilerAfter = compilerMillis(compiler);
                long gcAfter = gcCount();

                long compilerDelta = compilerBefore >= 0L && compilerAfter >= 0L
                        ? Math.max(0L, compilerAfter - compilerBefore) : -1L;
                long gcDelta = gcBefore >= 0L && gcAfter >= 0L
                        ? Math.max(0L, gcAfter - gcBefore) : -1L;
                if (compilerDelta >= 0L) totalCompilerDeltaMs += compilerDelta;
                if (gcDelta >= 0L) totalGcDelta += gcDelta;

                bestMs = Math.min(bestMs, last.ms());
                bestBytesPerRow = Math.min(bestBytesPerRow, last.bytesPerRow());
                bestBytesPerBlock = Math.min(bestBytesPerBlock, last.bytesPerBlock());

                double deltaPct = Double.isFinite(previousMs) && previousMs > 0.0
                        ? Math.abs(last.ms() - previousMs) * 100.0 / previousMs
                        : Double.NaN;
                boolean allocationGood = Double.isFinite(last.bytesPerRow())
                        && last.bytesPerRow() <= Q6_GOOD_BYTES_PER_ROW;
                boolean timeStable = Double.isFinite(deltaPct)
                        && deltaPct <= Q6_STABLE_TIME_PERCENT;
                goodPasses = allocationGood ? goodPasses + 1 : 0;

                System.out.printf(Locale.ROOT,
                        "[KAI-Q6-WARMUP] candidate=%s pass=%02d threads=%d ms=%.3f deltaPct=%s B/row=%.6f B/block=%.6f compilerDelta.ms=%d gcDelta=%d checksum=%.9f alloc.good=%s time.stable=%s good.count=%d%n",
                        kernel, pass, selectedThreads, last.ms(),
                        Double.isFinite(deltaPct) ? String.format(Locale.ROOT, "%.3f", deltaPct) : "N/A",
                        last.bytesPerRow(), last.bytesPerBlock(), compilerDelta, gcDelta,
                        last.checksum(), allocationGood, timeStable, goodPasses);

                if (pass >= Q6_MIN_PASSES && goodPasses >= Q6_REQUIRED_STABLE_PASSES) {
                    stopReason = "ALLOCATION_GOOD";
                    break;
                }
                previousMs = last.ms();
                settleQ6();
            }
        } finally {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
        }

        long totalNanos = System.nanoTime() - totalStart;
        CandidateResult result = new CandidateResult(
                "ALLOCATION_GOOD".equals(stopReason), stopReason, kernel,
                passes, totalNanos, bestMs, last.ms(), bestBytesPerRow,
                last.bytesPerRow(), bestBytesPerBlock, last.bytesPerBlock(),
                last.checksum(), totalCompilerDeltaMs, totalGcDelta);
        System.out.printf(Locale.ROOT,
                "[KAI-Q6-WARMUP] candidate.RESULT kernel=%s status=%s passes=%d total.ms=%.3f best.ms=%.3f final.ms=%.3f best.B/row=%.6f final.B/row=%.6f best.B/block=%.6f final.B/block=%.6f compilerDelta.total.ms=%d gcDelta.total=%d%n",
                kernel, stopReason, passes, totalNanos / 1_000_000.0,
                bestMs, last.ms(), bestBytesPerRow, last.bytesPerRow(),
                bestBytesPerBlock, last.bytesPerBlock(), totalCompilerDeltaMs, totalGcDelta);
        return result;
    }

    private static Measure measureQ6Regular(KAILlamaWeightMatrix matrix, float[] input,
                                            float[] output, int blocksPerRow) {
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6C2WarmupRegularV62120Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measureResult(elapsed, allocationBefore, allocationAfter,
                matrix.rows(), blocksPerRow, output);
    }

    private static Measure measureQ6Fma4(KAILlamaWeightMatrix matrix, float[] input,
                                         float[] output, int blocksPerRow) {
        long allocationBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        long start = System.nanoTime();
        matrix.q6WarmupFma4V62162Into(input, output, matrix.rows());
        long elapsed = System.nanoTime() - start;
        long allocationAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
        return measureResult(elapsed, allocationBefore, allocationAfter,
                matrix.rows(), blocksPerRow, output);
    }

    private static Measure measureResult(long elapsed, long allocationBefore,
                                         long allocationAfter, int rows,
                                         int blocksPerRow, float[] output) {
        long allocated = allocationBefore >= 0L && allocationAfter >= 0L
                ? Math.max(0L, allocationAfter - allocationBefore) : -1L;
        double bytesPerRow = allocated >= 0L ? (double) allocated / rows : Double.NaN;
        double bytesPerBlock = Double.isFinite(bytesPerRow) && blocksPerRow > 0
                ? bytesPerRow / blocksPerRow : Double.NaN;
        return new Measure(elapsed / 1_000_000.0, allocated, bytesPerRow,
                bytesPerBlock, checksum(output));
    }

    private static boolean checksumsMatch(double a, double b) {
        if (!Double.isFinite(a) || !Double.isFinite(b)) return false;
        double scale = Math.max(1.0, Math.max(Math.abs(a), Math.abs(b)));
        return Math.abs(a - b) <= 1.0e-5 * scale;
    }

    private static int effectiveDecodeThreads(int fallback) {
        // V6.32.0 warmup-only policy: never read the autotuner/profile result.
        // A fixed UI choice is authoritative; AUTO means the executor's current
        // worker count (normally the startup default until a context exists).
        if (KAICpuThreadAutotuner.uiThreadOverrideEnabled()) {
            return KAICpuThreadAutotuner.uiThreadOverrideThreads();
        }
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

    private static void settleQ6() {
        if (Q6_INTER_PASS_SETTLE_MS <= 0) return;
        try { Thread.sleep(Q6_INTER_PASS_SETTLE_MS); }
        catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); }
    }

    private static double checksum(float[] output) {
        double sum = 0.0;
        for (int i = 0; i < output.length; i++) {
            sum += output[i] * (1.0 + (i & 15) * 0.0001);
        }
        return sum;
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

    private record CandidateResult(boolean stable, String stopReason, String kernel,
                                   int passes, long totalNanos, double bestMs, double finalMs,
                                   double bestBytesPerRow, double finalBytesPerRow,
                                   double bestBytesPerBlock, double finalBytesPerBlock,
                                   double checksum, long compilerDeltaMillis, long gcDelta) {
        static CandidateResult notRun(String kernel) {
            return new CandidateResult(false, "NOT_RUN", kernel, 0, 0L,
                    Double.NaN, Double.NaN, Double.NaN, Double.NaN,
                    Double.NaN, Double.NaN, Double.NaN, 0L, 0L);
        }
    }

    public record Q4Result(boolean stable, String stopReason, String selectedKernel,
                           int passes, int warmupThreads, double bestMs, double finalMs,
                           double bestBytesPerRow, double finalBytesPerRow,
                           double bestBytesPerBlock, double finalBytesPerBlock,
                           double checksum, boolean failoverRan, boolean failoverSelected,
                           boolean checksumMatch, String primaryStopReason, int primaryPasses,
                           double primaryFinalBytesPerRow, String failoverStopReason,
                           int failoverPasses, double failoverFinalBytesPerRow) { }

    public record Q6Result(boolean stable, String stopReason, String matrix,
                           int rows, int cols, int blocksPerRow, int passes,
                           int warmupThreads, int restoredThreads, long totalNanos,
                           double bestMs, double finalMs,
                           double bestBytesPerRow, double finalBytesPerRow,
                           double bestBytesPerBlock, double finalBytesPerBlock,
                           double checksum, long compilerDeltaMillis, long gcDelta,
                           String selectedKernel, boolean failoverRan,
                           boolean failoverSelected, boolean checksumMatch,
                           String primaryStopReason, int primaryPasses,
                           double primaryFinalBytesPerRow, String failoverStopReason,
                           int failoverPasses, double failoverFinalBytesPerRow) { }

    public record CombinedResult(boolean stable, String status, Q6Result q6,
                                 KAIQ4WarmupV62122Probe.Result q4,
                                 Q4Result q4Selection, long totalNanos) {
        public String summary() {
            return String.format(Locale.ROOT,
                    "Q4+Q6 warmup complete: status=%s threads=%d total=%.3f ms | Q6 %s kernel=%s passes=%d final=%.3f ms %.6f B/row %.6f B/block failover.ran=%s selected=%s | Q4 %s kernel=%s passes=%d final=%.3f ms %.6f B/row %.6f B/block failover.ran=%s selected=%s; warmup quality and execution availability are independent; no autotune/profile consulted",
                    status, q4.warmupThreads(), totalNanos / 1_000_000.0,
                    q6.stopReason(), q6.selectedKernel(), q6.passes(), q6.finalMs(), q6.finalBytesPerRow(), q6.finalBytesPerBlock(),
                    q6.failoverRan(), q6.failoverSelected(),
                    q4Selection.stopReason(), q4Selection.selectedKernel(), q4Selection.passes(), q4Selection.finalMs(),
                    q4Selection.finalBytesPerRow(), q4Selection.finalBytesPerBlock(),
                    q4Selection.failoverRan(), q4Selection.failoverSelected());
        }
    }
}
