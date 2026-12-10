package cl.mc3d.kai;

import java.util.Locale;

/** Native Windows smoke test for MEMORYSTATUSEX commit allowance. */
public final class KAIWindowsCommitMemoryProbeSelfTest {
    private KAIWindowsCommitMemoryProbeSelfTest() { }

    public static void main(String[] args) {
        KAIWindowsCommitMemoryProbe.CommitHeadroom reading =
                KAIWindowsCommitMemoryProbe.query();
        boolean windows = System.getProperty("os.name", "")
                .toLowerCase(Locale.ROOT).contains("windows")
                && "amd64".equalsIgnoreCase(System.getProperty("os.arch", ""));
        if (!windows) {
            if (reading.available()) throw new AssertionError("native Windows probe active on non-Windows");
            System.out.println("[KAI-WINDOWS-COMMIT-PROBE-SELFTEST] SKIP reason=" + reading.reason());
            return;
        }
        if (!reading.available())
            throw new AssertionError("Windows commit probe unavailable: " + reading.reason());
        if (reading.processCommitLimitBytes() <= 0L
                || reading.freeCommitBytes() > reading.processCommitLimitBytes())
            throw new AssertionError("Invalid Windows commit counters");
        System.out.println("[KAI-WINDOWS-COMMIT-PROBE-SELFTEST] PASS " + KAIVersion.VERSION
                + " freeCommitBytes=" + reading.freeCommitBytes()
                + " processCommitLimitBytes=" + reading.processCommitLimitBytes());
    }
}
