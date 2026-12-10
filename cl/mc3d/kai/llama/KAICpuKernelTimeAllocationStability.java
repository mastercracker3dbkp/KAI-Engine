package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.LongSupplier;

/**
 * V6.32.0 paired A/B gate combining the existing timing-stability policy with
 * externally measured allocated bytes.  Allocation snapshots are taken only
 * while the persistent worker team is quiescent; kernels are not instrumented.
 */
final class KAICpuKernelTimeAllocationStability {
    private static final double MAX_TIME_MAD_FRACTION = clamp(
            System.getProperty("kai.cpu.autotune.kernelStabilityMaxMadFraction", "0.08"),
            0.0, 0.50, 0.08);
    private static final double MAX_ALLOCATION_REGRESSION_FRACTION = clamp(
            System.getProperty("kai.cpu.autotune.q4.llama3.maxAllocationRegressionFraction",
                    System.getProperty("kai.cpu.autotune.q4.llama3V2.maxAllocationRegressionFraction", "0.05")),
            0.0, 0.50, 0.05);
    private static final long ALLOCATION_ABSOLUTE_SLACK_BYTES = Math.max(0L,
            Long.getLong("kai.cpu.autotune.q4.llama3.allocationSlackMiB",
                    Long.getLong("kai.cpu.autotune.q4.llama3V2.allocationSlackMiB", 8L))) * 1024L * 1024L;
    private static final double MATERIAL_IMPROVEMENT_FRACTION = clamp(
            System.getProperty("kai.cpu.autotune.q4.llama3.materialAllocationImprovementFraction", "0.02"),
            0.0, 0.50, 0.02);
    private static final long MATERIAL_IMPROVEMENT_ABSOLUTE_BYTES = Math.max(0L,
            Long.getLong("kai.cpu.autotune.q4.llama3.materialAllocationImprovementMiB", 8L)) * 1024L * 1024L;
    private static final long EFFECTIVELY_ZERO_ALLOCATION_BYTES = Math.max(0L,
            Long.getLong("kai.cpu.autotune.q4.llama3.effectivelyZeroAllocationMiB", 64L)) * 1024L * 1024L;

    private KAICpuKernelTimeAllocationStability() { }

    static Result compare(
            String incumbentName,
            String challengerName,
            Runnable selectIncumbent,
            Runnable selectChallenger,
            LongSupplier measureNanos,
            double minimumGainFraction) {
        if (selectIncumbent == null || selectChallenger == null || measureNanos == null) {
            throw new IllegalArgumentException("time/allocation stability callbacks must be non-null");
        }
        if (!KAICpuAllocationDiagnostics.available()) {
            return Result.unavailable(incumbentName, challengerName);
        }

        for (int warm = 0; warm < KAICpuKernelPairedStability.WARMUPS; warm++) {
            if ((warm & 1) == 0) {
                selectIncumbent.run(); measure(measureNanos);
                selectChallenger.run(); measure(measureNanos);
            } else {
                selectChallenger.run(); measure(measureNanos);
                selectIncumbent.run(); measure(measureNanos);
            }
        }

        ArrayList<Double> incMs = new ArrayList<>();
        ArrayList<Double> chalMs = new ArrayList<>();
        ArrayList<Long> incAlloc = new ArrayList<>();
        ArrayList<Long> chalAlloc = new ArrayList<>();
        measurePairs(selectIncumbent, selectChallenger, measureNanos,
                0, KAICpuKernelPairedStability.PAIRS,
                incMs, chalMs, incAlloc, chalAlloc);

        KAICpuKernelPairedStability.Evaluation initial = evaluateTime(
                incMs, chalMs, minimumGainFraction);
        boolean confirmationRan = !initial.nearTie()
                && !initial.stableIncumbent()
                && !initial.stableChallenger();
        if (confirmationRan) {
            measurePairs(selectIncumbent, selectChallenger, measureNanos,
                    KAICpuKernelPairedStability.PAIRS,
                    KAICpuKernelPairedStability.CONFIRM_PAIRS,
                    incMs, chalMs, incAlloc, chalAlloc);
        }

        KAICpuKernelPairedStability.Evaluation timing = evaluateTime(
                incMs, chalMs, minimumGainFraction);
        long incMedianAlloc = medianLong(incAlloc);
        long chalMedianAlloc = medianLong(chalAlloc);
        long allowed = saturatingAdd(
                incMedianAlloc,
                Math.max(ALLOCATION_ABSOLUTE_SLACK_BYTES,
                        Math.round(incMedianAlloc * MAX_ALLOCATION_REGRESSION_FRACTION)));
        boolean allocationNoWorse = chalMedianAlloc <= allowed;
        boolean challengerSelected = timing.stableChallenger() && allocationNoWorse;

        String reason;
        if (timing.stableChallenger() && !allocationNoWorse) {
            reason = "PAIRED_CHALLENGER_REJECTED_ALLOCATION_REGRESSION";
        } else if (challengerSelected) {
            reason = confirmationRan
                    ? "PAIRED_CHALLENGER_TIME_ALLOC_CONFIRMED"
                    : "PAIRED_CHALLENGER_TIME_ALLOC_STABLE";
        } else if (timing.nearTie()) {
            reason = "PAIRED_NEAR_TIE_PREFER_INCUMBENT";
        } else if (timing.stableIncumbent()) {
            reason = confirmationRan
                    ? "PAIRED_INCUMBENT_CONFIRMED"
                    : "PAIRED_INCUMBENT_STABLE";
        } else if (timing.madFraction() > MAX_TIME_MAD_FRACTION) {
            reason = "PAIRED_HIGH_DISPERSION_PREFER_INCUMBENT";
        } else {
            reason = "PAIRED_INCONSISTENT_PREFER_INCUMBENT";
        }

        return new Result(
                incumbentName, challengerName,
                challengerSelected ? challengerName : incumbentName,
                timing.incumbentMedianMs(), timing.challengerMedianMs(),
                timing.medianRatio(), timing.madFraction(),
                timing.challengerWins(), timing.totalPairs(), confirmationRan,
                incMedianAlloc, chalMedianAlloc, allowed,
                allocationNoWorse, challengerSelected,
                List.copyOf(incMs), List.copyOf(chalMs),
                List.copyOf(incAlloc), List.copyOf(chalAlloc), reason);
    }

    private static Measurement measure(LongSupplier measureNanos) {
        long before = KAICpuAllocationDiagnostics.markTrackedThreads();
        long nanos = measureNanos.getAsLong();
        long after = KAICpuAllocationDiagnostics.markTrackedThreads();
        long allocated = before >= 0L && after >= before ? after - before : Long.MAX_VALUE;
        return new Measurement(nanos, allocated);
    }

    private static void measurePairs(
            Runnable selectIncumbent,
            Runnable selectChallenger,
            LongSupplier measureNanos,
            int pairOffset,
            int count,
            List<Double> incMs,
            List<Double> chalMs,
            List<Long> incAlloc,
            List<Long> chalAlloc) {
        for (int local = 0; local < count; local++) {
            int pair = pairOffset + local;
            Measurement inc;
            Measurement chal;
            if ((pair & 1) == 0) {
                selectIncumbent.run(); inc = measure(measureNanos);
                selectChallenger.run(); chal = measure(measureNanos);
            } else {
                selectChallenger.run(); chal = measure(measureNanos);
                selectIncumbent.run(); inc = measure(measureNanos);
            }
            incMs.add(inc.nanos() / 1_000_000.0);
            chalMs.add(chal.nanos() / 1_000_000.0);
            incAlloc.add(inc.allocatedBytes());
            chalAlloc.add(chal.allocatedBytes());
        }
    }

    private static KAICpuKernelPairedStability.Evaluation evaluateTime(
            List<Double> inc, List<Double> chal, double minGain) {
        double[] a = new double[inc.size()];
        double[] b = new double[chal.size()];
        for (int i = 0; i < a.length; i++) { a[i] = inc.get(i); b[i] = chal.get(i); }
        return KAICpuKernelPairedStability.evaluateForProbe(a, b, Math.max(0.0, minGain));
    }

    private static long medianLong(List<Long> values) {
        long[] a = new long[values.size()];
        for (int i = 0; i < a.length; i++) a[i] = values.get(i);
        Arrays.sort(a);
        int mid = a.length >>> 1;
        if ((a.length & 1) != 0) return a[mid];
        return a[mid - 1] + ((a[mid] - a[mid - 1]) >>> 1);
    }

    static boolean allocationNoWorseForProbe(long incumbentBytes, long challengerBytes) {
        if (incumbentBytes < 0L || challengerBytes < 0L) return false;
        long allowed = saturatingAdd(incumbentBytes,
                Math.max(ALLOCATION_ABSOLUTE_SLACK_BYTES,
                        Math.round(incumbentBytes * MAX_ALLOCATION_REGRESSION_FRACTION)));
        return challengerBytes <= allowed;
    }

    static boolean challengerEligibleForProbe(
            boolean timingStableChallenger, long incumbentBytes, long challengerBytes) {
        return timingStableChallenger && allocationNoWorseForProbe(incumbentBytes, challengerBytes);
    }

    /** V6.32.0 materialization gate: when allocation is still large, require
     * a measurable reduction; once both sides are effectively zero-allocation,
     * timing may decide without demanding an artificial negative byte delta. */
    static boolean allocationMateriallyImprovedForProbe(long incumbentBytes, long challengerBytes) {
        if (incumbentBytes < 0L || challengerBytes < 0L) return false;
        if (incumbentBytes <= EFFECTIVELY_ZERO_ALLOCATION_BYTES
                && challengerBytes <= EFFECTIVELY_ZERO_ALLOCATION_BYTES) return true;
        long required = Math.max(MATERIAL_IMPROVEMENT_ABSOLUTE_BYTES,
                Math.round(incumbentBytes * MATERIAL_IMPROVEMENT_FRACTION));
        return challengerBytes <= Math.max(0L, incumbentBytes - required);
    }

    private static long saturatingAdd(long a, long b) {
        if (b > 0L && a > Long.MAX_VALUE - b) return Long.MAX_VALUE;
        return a + b;
    }

    private static double clamp(String raw, double min, double max, double fallback) {
        try {
            double value = Double.parseDouble(raw);
            if (!Double.isFinite(value)) return fallback;
            return Math.max(min, Math.min(max, value));
        } catch (RuntimeException ignored) {
            return fallback;
        }
    }

    private record Measurement(long nanos, long allocatedBytes) { }

    record Result(
            String incumbentName,
            String challengerName,
            String selectedName,
            double incumbentMedianMs,
            double challengerMedianMs,
            double medianRatio,
            double madFraction,
            int challengerWins,
            int totalPairs,
            boolean confirmationRan,
            long incumbentMedianAllocatedBytes,
            long challengerMedianAllocatedBytes,
            long challengerAllowedAllocatedBytes,
            boolean allocationNoWorse,
            boolean challengerSelected,
            List<Double> incumbentSamplesMs,
            List<Double> challengerSamplesMs,
            List<Long> incumbentAllocationSamples,
            List<Long> challengerAllocationSamples,
            String reason) {
        static Result unavailable(String incumbent, String challenger) {
            return new Result(incumbent, challenger, incumbent,
                    Double.NaN, Double.NaN, Double.NaN, Double.NaN,
                    0, 0, false, -1L, -1L, -1L,
                    false, false, List.of(), List.of(), List.of(), List.of(),
                    "ALLOCATION_DIAGNOSTICS_UNAVAILABLE_PREFER_INCUMBENT");
        }
        double madPercent() { return madFraction * 100.0; }
    }
}
