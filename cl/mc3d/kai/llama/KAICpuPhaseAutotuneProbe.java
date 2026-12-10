package cl.mc3d.kai.llama;

/** V6.32.0 certification for robust median statistics and phase split. */
public final class KAICpuPhaseAutotuneProbe {

    public Result certify() {
        double odd = KAICpuThreadAutotuner.medianForProbe(9.0, 1.0, 5.0);
        double even = KAICpuThreadAutotuner.medianForProbe(8.0, 2.0, 6.0, 4.0);

        int[] candidates = {15, 16};
        int decode = KAICpuThreadAutotuner.bestCandidateForProbe(
                candidates,
                new double[][] {
                    {100.0, 101.0, 1000.0}, // outlier must not steal selection
                    {102.0, 103.0, 104.0}
                });
        int prefill = KAICpuThreadAutotuner.bestCandidateForProbe(
                candidates,
                new double[][] {
                    {121.0, 122.0, 123.0},
                    {110.0, 111.0, 112.0}
                });

        boolean certified = Math.abs(odd - 5.0) < 1.0e-12
                && Math.abs(even - 5.0) < 1.0e-12
                && decode == 15
                && prefill == 16
                && KAICpuThreadAutotuner.samples() >= 3
                && KAICpuThreadAutotuner.warmups() >= 1
                && KAICpuThreadAutotuner.prefillBatchTokens() >= 2;
        return new Result(
                certified, odd, even, decode, prefill,
                KAICpuThreadAutotuner.samples(),
                KAICpuThreadAutotuner.warmups(),
                KAICpuThreadAutotuner.prefillBatchTokens(),
                certified ? "median/outlier/phase split certified" : "statistics mismatch");
    }

    public record Result(
            boolean certified,
            double oddMedian,
            double evenMedian,
            int decodeWinner,
            int prefillWinner,
            int samples,
            int warmups,
            int prefillBatchTokens,
            String detail) { }
}
