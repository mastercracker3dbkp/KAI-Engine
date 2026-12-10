package cl.mc3d.kai.llama;

import java.util.LinkedHashMap;
import java.util.Map;

/** V6.32.0 certification for decode incumbent/challenger paired confirmation policy. */
public final class KAICpuDecodeIncumbentProbe {

    public Result certify() {
        double trigger = 0.02;
        double strongMargin = 0.05;

        // 3.68% is the exact class of V6.32.0's 15-vs-16 result: it must now
        // run paired confirmation rather than being discarded below 5%.
        Map<Integer, Double> marginalInitial = map(14, 1326.135, 15, 1374.882, 16, 1341.437);
        Map<Integer, Double> marginalConfirm = map(14, 1320.0, 15, 1370.0);
        KAICpuThreadAutotuner.DecodePolicyProbeResult marginal =
                KAICpuThreadAutotuner.decodeIncumbentPolicyForProbe(
                        16, marginalInitial, marginalConfirm, trigger, strongMargin);

        Map<Integer, Double> clearInitial = map(14, 900.0, 15, 1000.0, 16, 1080.0);
        Map<Integer, Double> clearConfirm = map(14, 920.0, 15, 1000.0);
        KAICpuThreadAutotuner.DecodePolicyProbeResult clear =
                KAICpuThreadAutotuner.decodeIncumbentPolicyForProbe(
                        16, clearInitial, clearConfirm, trigger, strongMargin);

        Map<Integer, Double> noisyInitial = map(14, 900.0, 15, 1000.0, 16, 1080.0);
        Map<Integer, Double> noisyConfirm = map(14, 995.0, 15, 1000.0);
        KAICpuThreadAutotuner.DecodePolicyProbeResult noisy =
                KAICpuThreadAutotuner.decodeIncumbentPolicyForProbe(
                        16, noisyInitial, noisyConfirm, trigger, strongMargin);

        Map<Integer, Double> belowTriggerInitial = map(14, 990.0, 15, 1000.0, 16, 1010.0);
        KAICpuThreadAutotuner.DecodePolicyProbeResult belowTrigger =
                KAICpuThreadAutotuner.decodeIncumbentPolicyForProbe(
                        16, belowTriggerInitial, Map.of(), trigger, strongMargin);

        Map<Integer, Double> incumbentFastest = map(14, 1040.0, 15, 1000.0, 16, 1030.0);
        KAICpuThreadAutotuner.DecodePolicyProbeResult stable =
                KAICpuThreadAutotuner.decodeIncumbentPolicyForProbe(
                        16, incumbentFastest, Map.of(), trigger, strongMargin);

        boolean certified = marginal.incumbent() == 15
                && marginal.challenger() == 14
                && marginal.selected() == 14
                && marginal.confirmationRan()
                && "MARGINAL_CHALLENGER_CONFIRMED_REPLACEMENT".equals(marginal.reason())
                && clear.selected() == 14
                && clear.confirmationRan()
                && "CHALLENGER_CONFIRMED_REPLACEMENT".equals(clear.reason())
                && noisy.selected() == 15
                && noisy.confirmationRan()
                && "CHALLENGER_NOT_CONFIRMED".equals(noisy.reason())
                && belowTrigger.selected() == 15
                && !belowTrigger.confirmationRan()
                && "CHALLENGER_BELOW_CONFIRM_TRIGGER".equals(belowTrigger.reason())
                && stable.selected() == 15
                && !stable.confirmationRan()
                && "INCUMBENT_FASTEST".equals(stable.reason());

        return new Result(
                certified,
                marginal.selected(),
                marginal.initialDeltaFraction() * 100.0,
                marginal.confirmationDeltaFraction() * 100.0,
                clear.selected(),
                clear.confirmationDeltaFraction() * 100.0,
                noisy.selected(),
                noisy.confirmationDeltaFraction() * 100.0,
                belowTrigger.selected(),
                stable.selected(),
                trigger * 100.0,
                strongMargin * 100.0,
                certified ? "decode 2%-5% paired confirmation policy certified"
                        : "decode incumbent/challenger policy mismatch");
    }

    private static Map<Integer, Double> map(
            int a, double av, int b, double bv) {
        LinkedHashMap<Integer, Double> out = new LinkedHashMap<>();
        out.put(a, av);
        out.put(b, bv);
        return out;
    }

    private static Map<Integer, Double> map(
            int a, double av, int b, double bv, int c, double cv) {
        LinkedHashMap<Integer, Double> out = new LinkedHashMap<>();
        out.put(a, av);
        out.put(b, bv);
        out.put(c, cv);
        return out;
    }

    public record Result(
            boolean certified,
            int marginalSelected,
            double marginalInitialDeltaPct,
            double marginalConfirmDeltaPct,
            int clearSelected,
            double clearConfirmDeltaPct,
            int noisySelected,
            double noisyConfirmDeltaPct,
            int belowTriggerSelected,
            int incumbentFastestSelected,
            double confirmTriggerPct,
            double replacementMarginPct,
            String detail) { }
}
