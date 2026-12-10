package cl.mc3d.kai.llama;

/** V6.32.0 certification for outer-dispatch allocation diagnostics. */
public final class KAICpuAllocationDiagnosticsV6213Probe {
    private static final Object[] WORKER_SINKS =
            new Object[KAICpuParallelExecutor.poolThreads() + 1];

    public Result certify() {
        boolean enabled = KAICpuAllocationDiagnostics.enabled();
        boolean available = KAICpuAllocationDiagnostics.available();
        if (!enabled) {
            return new Result(true, "enabled=false status=" + KAICpuAllocationDiagnostics.status());
        }

        long currentBefore = KAICpuAllocationDiagnostics.markCurrentThreadForProbe();
        byte[] currentAllocation = new byte[4096];
        currentAllocation[0] = 7;
        currentAllocation[currentAllocation.length - 1] = 11;
        long currentAfter = KAICpuAllocationDiagnostics.markCurrentThreadForProbe();
        long currentObserved = currentBefore >= 0L && currentAfter >= currentBefore
                ? currentAfter - currentBefore : -1L;

        KAICpuAllocationDiagnostics.resetDecode();
        long dispatchBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
        KAICpuParallelExecutor.forRows(256, 1024, (from, to) -> {
            byte[] workerAllocation = new byte[4096];
            workerAllocation[0] = (byte) from;
            workerAllocation[workerAllocation.length - 1] = (byte) to;
            int worker = KAICpuParallelExecutor.currentWorkerIndex();
            int slot = worker >= 0 && worker < KAICpuParallelExecutor.poolThreads()
                    ? worker : WORKER_SINKS.length - 1;
            WORKER_SINKS[slot] = workerAllocation;
        });
        KAICpuAllocationDiagnostics.recordMatrixBoundary(
                dispatchBefore, KAITensorType.Q4_K, 256L);
        long q4Observed = KAICpuAllocationDiagnostics.q4AllocatedBytes();
        long q4Rows = KAICpuAllocationDiagnostics.q4Rows();
        KAICpuAllocationDiagnostics.resetDecode();

        boolean certified = available
                && currentObserved >= 4096L
                && dispatchBefore >= 0L
                && q4Observed >= 4096L
                && q4Rows == 256L;
        String detail = "enabled=" + enabled
                + " available=" + available
                + " currentObserved4096=" + currentObserved
                + " outerQ4Observed=" + q4Observed
                + " outerQ4Rows=" + q4Rows
                + " scope=OUTER_DISPATCH_NO_KERNEL_INSTRUMENTATION"
                + " status=" + KAICpuAllocationDiagnostics.status();
        return new Result(certified, detail);
    }

    public record Result(boolean certified, String detail) { }
}
