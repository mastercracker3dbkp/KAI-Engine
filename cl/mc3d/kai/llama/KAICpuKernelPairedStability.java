package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.LongSupplier;

/**
 * V6.32.0 production-real paired stability measurement for CPU kernel A/B.
 *
 * <p>The two candidates are measured back-to-back as a pair and the order is
 * alternated every pair.  This makes thermal/frequency drift largely common to
 * both members of the pair instead of letting two independent medians race.
 * A challenger replaces the stable incumbent only when its paired median gain,
 * winner count and dispersion all agree.  Ambiguous non-near-tie results receive
 * an extra confirmation round.</p>
 */
final class KAICpuKernelPairedStability {

    static final int WARMUPS = Math.max(2,
            Integer.getInteger("kai.cpu.autotune.kernelStabilityWarmups", 2));
    static final int PAIRS = Math.max(5,
            Integer.getInteger("kai.cpu.autotune.kernelStabilityPairs", 5));
    static final int CONFIRM_PAIRS = Math.max(3,
            Integer.getInteger("kai.cpu.autotune.kernelStabilityConfirmPairs", 3));
    static final double MIN_WIN_FRACTION = clamp(
            System.getProperty("kai.cpu.autotune.kernelStabilityMinWinFraction", "0.75"),
            0.50, 1.0, 0.75);
    static final double MAX_MAD_FRACTION = clamp(
            System.getProperty("kai.cpu.autotune.kernelStabilityMaxMadFraction", "0.08"),
            0.0, 0.50, 0.08);

    private KAICpuKernelPairedStability() { }

    static Result compare(
            String incumbentName,
            String challengerName,
            Runnable selectIncumbent,
            Runnable selectChallenger,
            LongSupplier measureNanos,
            double minimumGainFraction) {
        if (selectIncumbent == null || selectChallenger == null || measureNanos == null) {
            throw new IllegalArgumentException("paired stability callbacks must be non-null");
        }
        double minGain = Math.max(0.0, minimumGainFraction);

        // Warm both candidates in alternating order so neither owns the always-hot slot.
        for (int warm = 0; warm < WARMUPS; warm++) {
            if ((warm & 1) == 0) {
                selectIncumbent.run(); measureNanos.getAsLong();
                selectChallenger.run(); measureNanos.getAsLong();
            } else {
                selectChallenger.run(); measureNanos.getAsLong();
                selectIncumbent.run(); measureNanos.getAsLong();
            }
        }

        ArrayList<Double> incumbent = new ArrayList<>(PAIRS + CONFIRM_PAIRS);
        ArrayList<Double> challenger = new ArrayList<>(PAIRS + CONFIRM_PAIRS);
        measurePairs(selectIncumbent, selectChallenger, measureNanos,
                0, PAIRS, incumbent, challenger);
        Evaluation initial = evaluate(incumbent, challenger, minGain);

        boolean confirmationRan = !initial.nearTie()
                && !initial.stableIncumbent()
                && !initial.stableChallenger();
        if (confirmationRan) {
            measurePairs(selectIncumbent, selectChallenger, measureNanos,
                    PAIRS, CONFIRM_PAIRS, incumbent, challenger);
        }
        Evaluation finalEval = evaluate(incumbent, challenger, minGain);

        boolean challengerSelected = finalEval.stableChallenger();
        String selected = challengerSelected ? challengerName : incumbentName;
        String fastest = finalEval.challengerMedianMs() < finalEval.incumbentMedianMs()
                ? challengerName : incumbentName;
        String reason;
        if (challengerSelected) {
            reason = confirmationRan
                    ? "PAIRED_CHALLENGER_CONFIRMED"
                    : "PAIRED_CHALLENGER_STABLE";
        } else if (finalEval.nearTie()) {
            reason = "PAIRED_NEAR_TIE_PREFER_INCUMBENT";
        } else if (finalEval.stableIncumbent()) {
            reason = confirmationRan
                    ? "PAIRED_INCUMBENT_CONFIRMED"
                    : "PAIRED_INCUMBENT_STABLE";
        } else if (finalEval.madFraction() > MAX_MAD_FRACTION) {
            reason = "PAIRED_HIGH_DISPERSION_PREFER_INCUMBENT";
        } else {
            reason = "PAIRED_INCONSISTENT_PREFER_INCUMBENT";
        }

        return new Result(
                incumbentName, challengerName, selected, fastest,
                initial.incumbentMedianMs(), initial.challengerMedianMs(),
                finalEval.incumbentMedianMs(), finalEval.challengerMedianMs(),
                finalEval.medianRatio(), finalEval.madFraction(),
                finalEval.challengerWins(), finalEval.totalPairs(),
                confirmationRan, finalEval.nearTie(), finalEval.deltaFraction(),
                challengerSelected, finalEval.stableIncumbent(),
                List.copyOf(incumbent), List.copyOf(challenger), reason);
    }

    private static void measurePairs(
            Runnable selectIncumbent,
            Runnable selectChallenger,
            LongSupplier measureNanos,
            int pairOffset,
            int count,
            List<Double> incumbent,
            List<Double> challenger) {
        for (int local = 0; local < count; local++) {
            int pair = pairOffset + local;
            double incMs;
            double chalMs;
            if ((pair & 1) == 0) {
                selectIncumbent.run();
                incMs = measureNanos.getAsLong() / 1_000_000.0;
                selectChallenger.run();
                chalMs = measureNanos.getAsLong() / 1_000_000.0;
            } else {
                selectChallenger.run();
                chalMs = measureNanos.getAsLong() / 1_000_000.0;
                selectIncumbent.run();
                incMs = measureNanos.getAsLong() / 1_000_000.0;
            }
            incumbent.add(incMs);
            challenger.add(chalMs);
        }
    }

    static Evaluation evaluateForProbe(
            double[] incumbentMs, double[] challengerMs, double minimumGainFraction) {
        if (incumbentMs == null || challengerMs == null
                || incumbentMs.length != challengerMs.length || incumbentMs.length == 0) {
            throw new IllegalArgumentException("paired sample shape mismatch");
        }
        ArrayList<Double> inc = new ArrayList<>(incumbentMs.length);
        ArrayList<Double> chal = new ArrayList<>(challengerMs.length);
        for (double v : incumbentMs) inc.add(v);
        for (double v : challengerMs) chal.add(v);
        return evaluate(inc, chal, Math.max(0.0, minimumGainFraction));
    }

    private static Evaluation evaluate(
            List<Double> incumbentMs,
            List<Double> challengerMs,
            double minimumGainFraction) {
        int n = incumbentMs.size();
        if (n == 0 || challengerMs.size() != n) {
            throw new IllegalArgumentException("paired sample shape mismatch");
        }
        double[] inc = new double[n];
        double[] chal = new double[n];
        double[] ratio = new double[n];
        int challengerWins = 0;
        for (int i = 0; i < n; i++) {
            inc[i] = incumbentMs.get(i);
            chal[i] = challengerMs.get(i);
            if (chal[i] < inc[i]) challengerWins++;
            ratio[i] = chal[i] > 0.0 ? inc[i] / chal[i] : Double.NaN;
        }
        double incMedian = median(inc);
        double chalMedian = median(chal);
        double ratioMedian = medianFinite(ratio);
        double delta = relativeGapFraction(incMedian, chalMedian);
        double madFraction = normalizedMad(ratio, ratioMedian);
        int requiredWins = (int) Math.ceil(n * MIN_WIN_FRACTION - 1.0e-12);
        int incumbentWins = n - challengerWins;
        boolean challengerGain = Double.isFinite(ratioMedian)
                && ratioMedian >= 1.0 + minimumGainFraction;
        boolean incumbentGain = Double.isFinite(ratioMedian) && ratioMedian > 0.0
                && (1.0 / ratioMedian) >= 1.0 + minimumGainFraction;
        boolean dispersionOk = Double.isFinite(madFraction)
                && madFraction <= MAX_MAD_FRACTION;
        boolean stableChallenger = challengerWins >= requiredWins
                && challengerGain && dispersionOk;
        boolean stableIncumbent = incumbentWins >= requiredWins
                && incumbentGain && dispersionOk;
        boolean nearTie = Double.isFinite(delta) && delta < minimumGainFraction;
        return new Evaluation(incMedian, chalMedian, ratioMedian, madFraction,
                challengerWins, n, requiredWins, nearTie, delta,
                stableIncumbent, stableChallenger);
    }

    private static double normalizedMad(double[] values, double median) {
        if (!Double.isFinite(median) || median == 0.0) return Double.POSITIVE_INFINITY;
        double[] deviations = new double[values.length];
        int count = 0;
        for (double value : values) {
            if (!Double.isFinite(value)) continue;
            deviations[count++] = Math.abs(value - median);
        }
        if (count == 0) return Double.POSITIVE_INFINITY;
        return median(Arrays.copyOf(deviations, count)) / Math.abs(median);
    }

    private static double medianFinite(double[] values) {
        double[] copy = new double[values.length];
        int count = 0;
        for (double value : values) if (Double.isFinite(value)) copy[count++] = value;
        return count == 0 ? Double.NaN : median(Arrays.copyOf(copy, count));
    }

    private static double median(double[] values) {
        if (values.length == 0) return Double.NaN;
        double[] copy = values.clone();
        Arrays.sort(copy);
        int mid = copy.length >>> 1;
        return (copy.length & 1) != 0 ? copy[mid] : (copy[mid - 1] + copy[mid]) * 0.5;
    }

    private static double relativeGapFraction(double a, double b) {
        double fastest = Math.min(a, b);
        double slowest = Math.max(a, b);
        if (!Double.isFinite(fastest) || !Double.isFinite(slowest) || fastest <= 0.0) {
            return Double.NaN;
        }
        return (slowest - fastest) / fastest;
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

    record Evaluation(
            double incumbentMedianMs,
            double challengerMedianMs,
            double medianRatio,
            double madFraction,
            int challengerWins,
            int totalPairs,
            int requiredWins,
            boolean nearTie,
            double deltaFraction,
            boolean stableIncumbent,
            boolean stableChallenger) { }

    record Result(
            String incumbentName,
            String challengerName,
            String selectedName,
            String fastestName,
            double initialIncumbentMedianMs,
            double initialChallengerMedianMs,
            double incumbentMedianMs,
            double challengerMedianMs,
            double medianRatio,
            double madFraction,
            int challengerWins,
            int totalPairs,
            boolean confirmationRan,
            boolean nearTie,
            double deltaFraction,
            boolean challengerSelected,
            boolean incumbentStable,
            List<Double> incumbentSamples,
            List<Double> challengerSamples,
            String reason) {
        double deltaPercent() { return deltaFraction * 100.0; }
        double madPercent() { return madFraction * 100.0; }
    }
}
