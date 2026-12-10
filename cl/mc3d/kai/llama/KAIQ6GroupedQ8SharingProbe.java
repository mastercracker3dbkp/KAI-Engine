package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for group-owned Q8_K shared by mixed Q4_K/Q6_K.
 *
 * V6.32.0: synthetic matrices deliberately live outside the runtime blk.*
 * namespace so GPU ML8 claims/candidate authority cannot be consumed or
 * applied while bit-exact CPU certification is still running.
 */
public final class KAIQ6GroupedQ8SharingProbe {
    private final PhoenixGpuCompute compute;

    public KAIQ6GroupedQ8SharingProbe(PhoenixGpuCompute compute) {
        this.compute = compute;
    }

    public Result certify() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()
                || !KAIQ4KVectorQ8OneReduceKernel.available()
                || !KAIQ6KVectorQ8OneReduceKernel.available()) {
            String status = !KAIQ4KVectorApiKernel.moduleResolved()
                    ? "VECTOR_MODULE_UNRESOLVED"
                    : "AVX2_1RED_UNAVAILABLE";
            return new Result(true, false, status, true,
                    0L, 0L, 0L, 0L, 0L, 0L,
                    "SKIPPED:" + status);
        }

        KAIQ4_KCodec.DecodeMode oldQ4 = KAIQ4_KCodec.activeDecodeMode();
        KAIQ6_KCodec.DecodeMode oldQ6 = KAIQ6_KCodec.activeDecodeMode();
        try {
            KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED);
            KAIQ6_KCodec.setBenchmarkDecodeMode(KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);

            final int cols = 3584;
            final int q4Rows = 64;
            final int q6Rows = 512; // mirrors the grouped 512-row Q6 matrices seen in V6.32.0
            float[] vector = vector(cols);
            KAILlamaWeightMatrix q4a = KAILlamaWeightMatrix.packedForProbe(
                    "kai.probe.v62040.blk.0.attn_q.weight", KAITensorType.Q4_K, q4Rows, cols,
                    makeQ4(q4Rows, cols, 0x6204001L));
            KAILlamaWeightMatrix q6 = KAILlamaWeightMatrix.packedForProbe(
                    "kai.probe.v62040.blk.0.attn_k.weight", KAITensorType.Q6_K, q6Rows, cols,
                    makeQ6(q6Rows, cols, 0x6204002L));
            KAILlamaWeightMatrix q4b = KAILlamaWeightMatrix.packedForProbe(
                    "kai.probe.v62040.blk.0.attn_v.weight", KAITensorType.Q4_K, q4Rows, cols,
                    makeQ4(q4Rows, cols, 0x6204003L));
            KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);

            float[] refA = new float[q4Rows];
            float[] refQ6 = new float[q6Rows];
            float[] refB = new float[q4Rows];
            q4a.matVecInto(router, vector, refA, null);
            q6.matVecInto(router, vector, refQ6, null);
            q4b.matVecInto(router, vector, refB, null);

            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            float[] outA = new float[q4Rows];
            float[] outQ6 = new float[q6Rows];
            float[] outB = new float[q4Rows];
            KAILlamaWeightMatrix.matVecIntoGroup3(
                    router, vector,
                    q4a, outA, q6, outQ6, q4b, outB, null);

            KAILlamaWeightMatrix.Q6KDecodeKernelStats stats =
                    KAILlamaWeightMatrix.q6KDecodeKernelStats();
            boolean numerical = sameBits(refA, outA)
                    && sameBits(refQ6, outQ6)
                    && sameBits(refB, outB);
            boolean structural = stats.activationQuantizations() == 0L
                    && stats.ownedQuantizations() == 0L
                    && stats.groupedSharedGroups() == 1L
                    && stats.groupedCrossTypeSharedGroups() == 1L
                    && stats.groupedSharedUses() == 1L
                    && stats.avoidedQuantizations() == q6Rows
                    && stats.quantizeOwnershipInvariant()
                    && stats.vectorOneReduceRowCalls() == q6Rows;
            boolean certified = numerical && structural;
            String detail = String.format(Locale.ROOT,
                    "bitExact=%s q6Rows=%d q6Quant=%d owned=%d sharedGroups=%d "
                    + "crossType=%d sharedUses=%d avoided=%d rowCalls=%d invariant=%s",
                    numerical, q6Rows, stats.activationQuantizations(),
                    stats.ownedQuantizations(), stats.groupedSharedGroups(),
                    stats.groupedCrossTypeSharedGroups(), stats.groupedSharedUses(),
                    stats.avoidedQuantizations(), stats.vectorOneReduceRowCalls(),
                    stats.quantizeOwnershipInvariant());
            return new Result(certified, true, "READY_Q4_Q6_SHARED_Q8_V62040",
                    numerical, stats.activationQuantizations(), stats.ownedQuantizations(),
                    stats.groupedSharedGroups(), stats.groupedCrossTypeSharedGroups(),
                    stats.groupedSharedUses(), stats.avoidedQuantizations(), detail);
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(oldQ4);
            KAIQ6_KCodec.setBenchmarkDecodeMode(oldQ6);
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
        }
    }

    private static boolean sameBits(float[] a, float[] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++) {
            if (Float.floatToRawIntBits(a[i]) != Float.floatToRawIntBits(b[i])) return false;
        }
        return true;
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.013) * 0.7 + Math.cos(i * 0.0037) * 0.23);
        }
        return out;
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ4_KCodec.BLOCK_BYTES;
                out.putShort(off, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                out.putShort(off + 2, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
                for (int i = 0; i < 12; i++) out.put(off + 4 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 128; i++) out.put(off + 16 + i, (byte) r.nextInt(256));
            }
        }
        return out;
    }

    private static ByteBuffer makeQ6(int rows, int cols, long seed) {
        int rb = Math.toIntExact(KAIQ6_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rb).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rb;
            for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
                int off = base + blk * KAIQ6_KCodec.BLOCK_BYTES;
                for (int i = 0; i < 128; i++) out.put(off + i, (byte) r.nextInt(256));
                for (int i = 0; i < 64; i++) out.put(off + 128 + i, (byte) r.nextInt(256));
                for (int i = 0; i < 16; i++) out.put(off + 192 + i, (byte) (r.nextInt(31) - 15));
                out.putShort(off + 208, Float.floatToFloat16(0.0025f + r.nextFloat() * 0.03f));
            }
        }
        return out;
    }

    public record Result(boolean certified, boolean available, String status,
                         boolean bitExact, long q6Quantizations, long ownedQuantizations,
                         long sharedGroups, long crossTypeSharedGroups, long sharedUses,
                         long avoidedQuantizations, String detail) { }
}
