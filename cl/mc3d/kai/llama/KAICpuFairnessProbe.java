package cl.mc3d.kai.llama;

/**
 * V6.32.0 certification for near-saturation cooperative scheduling.
 *
 * This probe is CPU-only and does not execute or alter tensor mathematics. It
 * verifies that the fairness band includes N-1 workers (15 on a 16 logical CPU
 * host), while still excluding lower worker counts by default.
 */
public final class KAICpuFairnessProbe {

    public Result certify() {
        int available = KAICpuParallelExecutor.availableProcessors();
        int threshold = KAICpuParallelExecutor.yieldMinWorkers();
        int interval = KAICpuParallelExecutor.yieldEvery();

        boolean thresholdRange = threshold >= 1 && threshold <= available;
        boolean thresholdSensitive =
                KAICpuParallelExecutor.fairnessSensitiveWorkerCount(threshold);
        boolean fullSensitive =
                KAICpuParallelExecutor.fairnessSensitiveWorkerCount(available);
        boolean belowSensitive = threshold > 1
                && KAICpuParallelExecutor.fairnessSensitiveWorkerCount(threshold - 1);

        boolean dueAtBoundary = KAICpuParallelExecutor.cooperativeYieldEnabled()
                ? KAICpuParallelExecutor.cooperativeYieldDue(threshold, interval)
                : true;
        boolean notDueBeforeBoundary = interval <= 1
                || !KAICpuParallelExecutor.cooperativeYieldDue(threshold, interval - 1L);

        // The default must be N-1 unless the user explicitly overrides it.
        boolean explicitThreshold = System.getProperty("kai.cpu.yieldMinWorkers") != null;
        int expectedDefault = Math.max(1, available - 1);
        boolean expectedThreshold = explicitThreshold || threshold == expectedDefault;

        boolean certified = thresholdRange
                && thresholdSensitive
                && fullSensitive
                && !belowSensitive
                && dueAtBoundary
                && notDueBeforeBoundary
                && expectedThreshold;

        return new Result(
                certified,
                available,
                threshold,
                interval,
                thresholdSensitive,
                belowSensitive,
                fullSensitive,
                dueAtBoundary,
                explicitThreshold,
                certified ? "OK" : "fairness threshold/interval invariant failed");
    }

    public record Result(
            boolean certified,
            int availableProcessors,
            int yieldMinWorkers,
            int yieldEvery,
            boolean thresholdSensitive,
            boolean belowThresholdSensitive,
            boolean fullSensitive,
            boolean dueAtBoundary,
            boolean explicitThreshold,
            String detail) { }
}
