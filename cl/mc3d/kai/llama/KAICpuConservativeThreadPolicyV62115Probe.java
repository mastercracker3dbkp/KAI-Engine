package cl.mc3d.kai.llama;

import java.util.List;

/**
 * V6.32.0 certification for the conservative CPU worker policy.
 *
 * This probe executes no tensor kernels. It validates only candidate generation,
 * lowest-near-best selection and the conservative startup worker default.
 */
public final class KAICpuConservativeThreadPolicyV62115Probe {

    public Result certify() {
        boolean explicitCandidates = System.getProperty("kai.cpu.autotune.candidates") != null;
        List<Integer> candidates = KAICpuThreadAutotuner.candidateThreadsForProbe(16);
        boolean defaultCandidateSet = explicitCandidates || candidates.equals(List.of(4, 6, 8));

        int[] testCandidates = {4, 6, 8};

        // 4 is only ~1.5% behind the fastest 8-thread sample -> keep 4.
        double[][] nearTie = {
                {100.0, 100.0, 100.0},
                {99.0, 99.0, 99.0},
                {98.5, 98.5, 98.5}
        };
        int nearTieSelected = KAICpuThreadAutotuner.conservativeCandidateForProbe(
                testCandidates, nearTie, 0.03);

        // 4 is outside 3%, but 6 is within 1% of 8 -> keep 6.
        double[][] clear = {
                {110.0, 110.0, 110.0},
                {101.0, 101.0, 101.0},
                {100.0, 100.0, 100.0}
        };
        int clearSelected = KAICpuThreadAutotuner.conservativeCandidateForProbe(
                testCandidates, clear, 0.03);

        // Only 8 is within the 3% window -> select 8.
        double[][] strong = {
                {120.0, 120.0, 120.0},
                {110.0, 110.0, 110.0},
                {100.0, 100.0, 100.0}
        };
        int strongSelected = KAICpuThreadAutotuner.conservativeCandidateForProbe(
                testCandidates, strong, 0.03);

        int available = KAICpuParallelExecutor.availableProcessors();
        int expectedDefaultActive = Math.min(4, available);
        int defaultActive = KAICpuParallelExecutor.defaultActiveThreads();
        int reserve = KAICpuThreadAutotuner.reservedLogicalProcessors();

        boolean startupConservative = defaultActive == expectedDefaultActive;
        boolean selection = nearTieSelected == 4
                && clearSelected == 6
                && strongSelected == 8;
        boolean policyDefault = Boolean.parseBoolean(
                System.getProperty("kai.cpu.autotune.conservativeThreadPolicy", "true"))
                == KAICpuThreadAutotuner.conservativeThreadPolicyEnabled();

        boolean certified = defaultCandidateSet
                && startupConservative
                && selection
                && policyDefault;

        return new Result(
                certified,
                candidates.toString(),
                nearTieSelected,
                clearSelected,
                strongSelected,
                defaultActive,
                reserve,
                explicitCandidates,
                certified ? "conservative 4/6/8 lowest-near-best policy certified"
                        : "conservative thread policy invariant failed");
    }

    public record Result(
            boolean certified,
            String candidates,
            int nearTieSelected,
            int clearSelected,
            int strongSelected,
            int defaultActiveThreads,
            int reservedLogicalProcessors,
            boolean explicitCandidates,
            String detail) { }
}
