package cl.mc3d.kai.llama;

/** V6.32.0 policy certification for representative decode C2 stabilization. */
public final class KAICpuDecodeC2StabilizationV6215Probe {
    public Result certify() {
        boolean enabled = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeEnabled();
        int min = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeMinPasses();
        int max = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeMaxPasses();
        double stablePct = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeTimePercent();
        int stablePasses = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeStablePasses();
        long compilerDelta = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeCompilerDeltaMs();
        long allocationCeiling = KAICpuThreadAutotuner.profileHitWarmupDecodeStabilizeAllocationCeilingBytes();
        int microPasses = KAICpuThreadAutotuner.profileHitWarmupDecodeMicroPasses();
        int microRows = KAICpuThreadAutotuner.profileHitWarmupDecodeMicroRows();
        String compat = KAICpuThreadAutotuner.persistentProfileCompatibility();

        boolean certified = enabled
                && min >= 2
                && max >= min
                && stablePct > 0.0
                && stablePasses >= 1
                && compilerDelta >= 0L
                && allocationCeiling >= 16L * 1024L * 1024L
                && microPasses >= 1
                && microRows >= 128
                && compat.startsWith("V6.32.0-P1|");
        String detail = "enabled=" + enabled
                + " micro=" + microPasses + "x" + microRows
                + " representativePasses=" + min + ".." + max
                + " stablePct=" + stablePct
                + " stableTransitions=" + stablePasses
                + " compilerDeltaMs=" + compilerDelta
                + " allocationCeilingBytes=" + allocationCeiling
                + " allocationDiagnosticsAvailable=" + KAICpuAllocationDiagnostics.available()
                + " profileCompatPreserved=" + compat.startsWith("V6.32.0-P1|")
                + " jitJfrDefaultOff=" + !Boolean.parseBoolean(System.getProperty("kai.cpu.jitDiagnostics", "false"));
        return new Result(certified, detail);
    }

    public record Result(boolean certified, String detail) { }
}
