package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;

/**
 * V6.32.0 certification for grouped QKV and FFN gate/up CPU dispatch.
 * The probe verifies bit-exact F32 row arithmetic against five independent
 * MATVEC calls and, when CPU parallelism is active, verifies 5 logical
 * projections are reduced from 5 physical dispatches to 2.
 */
public final class KAICpuProjectionGroupProbe {

    private final PhoenixGpuCompute compute;

    public KAICpuProjectionGroupProbe(PhoenixGpuCompute compute) {
        this.compute = compute;
    }

    /**
     * Binary-compatibility bridge for incremental NetBeans builds produced by
     * older iterations, whose KAILlamaTestMain.class links this constructor
     * with the erased (Object) descriptor.
     */
    public KAICpuProjectionGroupProbe(Object compute) {
        this(asPhoenixGpuCompute(compute));
    }

    private static PhoenixGpuCompute asPhoenixGpuCompute(Object compute) {
        if (compute == null || compute instanceof PhoenixGpuCompute) {
            return (PhoenixGpuCompute) compute;
        }
        throw new IllegalArgumentException(
                "Expected PhoenixGpuCompute, got " + compute.getClass().getName());
    }

    public Result certify() {
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);
        final int rows = 256;
        final int cols = 1024;

        float[] vector = deterministicVector(cols, 0.013f);
        KAILlamaWeightMatrix q = matrix("blk.0.attn_q.weight", rows, cols, 0.0011f);
        KAILlamaWeightMatrix k = matrix("blk.0.attn_k.weight", rows, cols, 0.0013f);
        KAILlamaWeightMatrix v = matrix("blk.0.attn_v.weight", rows, cols, 0.0017f);
        KAILlamaWeightMatrix gate = matrix("blk.0.ffn_gate.weight", rows, cols, 0.0021f);
        KAILlamaWeightMatrix up = matrix("blk.0.ffn_up.weight", rows, cols, 0.0023f);

        float[] qRef = new float[rows];
        float[] kRef = new float[rows];
        float[] vRef = new float[rows];
        float[] gateRef = new float[rows];
        float[] upRef = new float[rows];

        long baselineBefore = KAICpuParallelExecutor.parallelInvocations();
        q.matVecInto(router, vector, qRef, null);
        k.matVecInto(router, vector, kRef, null);
        v.matVecInto(router, vector, vRef, null);
        gate.matVecInto(router, vector, gateRef, null);
        up.matVecInto(router, vector, upRef, null);
        long baselineDispatches = KAICpuParallelExecutor.parallelInvocations() - baselineBefore;

        float[] qOut = new float[rows];
        float[] kOut = new float[rows];
        float[] vOut = new float[rows];
        float[] gateOut = new float[rows];
        float[] upOut = new float[rows];
        KAICpuKernelProfile profile = new KAICpuKernelProfile();

        KAICpuParallelExecutor.resetDispatchProfile();
        long groupedBefore = KAICpuParallelExecutor.parallelInvocations();
        long logicalBefore = KAICpuParallelExecutor.parallelLogicalProjections();
        KAILlamaWeightMatrix.matVecIntoGroup3(
                router, vector,
                q, qOut, k, kOut, v, vOut, profile);
        KAILlamaWeightMatrix.matVecIntoGroup2(
                router, vector,
                gate, gateOut, up, upOut, profile);
        long groupedDispatches = KAICpuParallelExecutor.parallelInvocations() - groupedBefore;
        long logicalProjections = KAICpuParallelExecutor.parallelLogicalProjections() - logicalBefore;
        KAICpuParallelExecutor.DispatchProfile dispatch = KAICpuParallelExecutor.dispatchProfile();

        boolean bitExact = sameBits(qRef, qOut)
                && sameBits(kRef, kOut)
                && sameBits(vRef, vOut)
                && sameBits(gateRef, gateOut)
                && sameBits(upRef, upOut);
        boolean cpuFallback = router.decideF32MatVec(rows, cols).mode()
                == KAITensorExecutionMode.CPU_FALLBACK;
        boolean parallelExpected = cpuFallback && KAICpuParallelExecutor.willParallelize(rows, cols);
        boolean dispatchReduction = !parallelExpected
                || (baselineDispatches == 5L
                    && groupedDispatches == 2L
                    && logicalProjections == 5L
                    && dispatch.groupedDispatches() == 2L
                    && dispatch.groupedLogicalProjections() == 5L);
        KAICpuKernelProfile.Snapshot snapshot = profile.snapshot();
        boolean profileOk = snapshot.calls() == 5L
                && snapshot.role(KAICpuKernelProfile.Role.ATTN_Q).calls() == 1L
                && snapshot.role(KAICpuKernelProfile.Role.ATTN_K).calls() == 1L
                && snapshot.role(KAICpuKernelProfile.Role.ATTN_V).calls() == 1L
                && snapshot.role(KAICpuKernelProfile.Role.FFN_GATE).calls() == 1L
                && snapshot.role(KAICpuKernelProfile.Role.FFN_UP).calls() == 1L;
        boolean timingOk = !parallelExpected
                || (dispatch.doneWaitNanos() > 0L
                    && dispatch.workerCriticalNanos() > 0L
                    && dispatch.workerTotalNanos() >= dispatch.workerCriticalNanos());

        boolean certified = bitExact && dispatchReduction && profileOk && timingOk;
        return new Result(
                certified,
                bitExact,
                parallelExpected,
                baselineDispatches,
                groupedDispatches,
                logicalProjections,
                dispatch.groupedDispatches(),
                dispatch.startWaitMillis(),
                dispatch.doneWaitMillis(),
                dispatch.workerCriticalMillis(),
                profileOk,
                certified
                        ? "Grouped QKV/gate-up dispatch certified"
                        : "Grouped projection dispatch mismatch");
    }

    private static KAILlamaWeightMatrix matrix(String name, int rows, int cols, float scale) {
        float[] values = new float[Math.multiplyExact(rows, cols)];
        for (int row = 0; row < rows; row++) {
            int base = row * cols;
            for (int col = 0; col < cols; col++) {
                values[base + col] = scale * (((row * 17 + col * 13) % 29) - 14);
            }
        }
        return KAILlamaWeightMatrix.f32(name, rows, cols, values);
    }

    private static float[] deterministicVector(int size, float scale) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) out[i] = scale * ((i % 31) - 15);
        return out;
    }

    private static boolean sameBits(float[] a, float[] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++) {
            if (Float.floatToRawIntBits(a[i]) != Float.floatToRawIntBits(b[i])) return false;
        }
        return true;
    }

    public record Result(
            boolean certified,
            boolean bitExact,
            boolean parallelExpected,
            long baselineDispatches,
            long groupedDispatches,
            long logicalProjections,
            long groupedProfileDispatches,
            double startWaitMillis,
            double doneWaitMillis,
            double workerCriticalMillis,
            boolean profileOk,
            String detail) { }
}
