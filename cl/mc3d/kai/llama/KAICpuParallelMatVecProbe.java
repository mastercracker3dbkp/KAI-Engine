package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** V6.32.0 certification for row-parallel CPU MATVEC fallbacks. */
public final class KAICpuParallelMatVecProbe {

    private final PhoenixGpuCompute compute;

    public KAICpuParallelMatVecProbe(PhoenixGpuCompute compute) {
        this.compute = compute;
    }

    /**
     * V6.32.0 binary-compatibility bridge for older/incremental callers
     * compiled when this probe accepted Object. This keeps the CPU probe
     * compatible without changing the Phoenix AWT/GPU path.
     */
    public KAICpuParallelMatVecProbe(Object compute) {
        this(requireCompute(compute));
    }

    private static PhoenixGpuCompute requireCompute(Object compute) {
        if (compute instanceof PhoenixGpuCompute gpuCompute) {
            return gpuCompute;
        }
        throw new IllegalArgumentException(
                "KAICpuParallelMatVecProbe requires PhoenixGpuCompute, got "
                + (compute == null ? "null" : compute.getClass().getName()));
    }

    public Result certify() {
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(compute);

        long before = KAICpuParallelExecutor.parallelInvocations();

        int fRows = 256;
        int fCols = 1024;
        float[] matrix = new float[fRows * fCols];
        float[] vector = new float[fCols];
        Arrays.fill(matrix, 1.0f);
        Arrays.fill(vector, 1.0f);
        float[] f32 = router.executeF32MatVec(matrix, fRows, fCols, vector).output();
        boolean f32Ok = allEqual(f32, 1024.0f);

        int kRows = 1024;
        int kCols = 256;
        float[] ones = new float[kCols];
        Arrays.fill(ones, 1.0f);

        ByteBuffer q4 = ByteBuffer.allocate(
                Math.toIntExact((long) kRows * KAIQ4_KCodec.rowBytes(kCols)))
                .order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < kRows; row++) {
            int off = Math.toIntExact((long) row * KAIQ4_KCodec.rowBytes(kCols));
            q4.putShort(off, Float.floatToFloat16(1f));
            q4.putShort(off + 2, Float.floatToFloat16(0f));
            for (int i = 0; i < 4; i++) {
                q4.put(off + 4 + i, (byte) 1);
                q4.put(off + 8 + i, (byte) 0);
                q4.put(off + 12 + i, (byte) 1);
            }
            for (int i = 0; i < 128; i++) {
                q4.put(off + 16 + i, (byte) 0x21);
            }
        }
        float[] q4Out = router.executeQ4KMatVec(
                q4.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN),
                kRows,
                kCols,
                ones).output();
        boolean q4Ok = allEqual(q4Out, 384.0f);

        ByteBuffer q6 = ByteBuffer.allocate(
                Math.toIntExact((long) kRows * KAIQ6_KCodec.rowBytes(kCols)))
                .order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < kRows; row++) {
            int off = Math.toIntExact((long) row * KAIQ6_KCodec.rowBytes(kCols));
            for (int i = 0; i < 128; i++) q6.put(off + i, (byte) 0x11);
            for (int i = 0; i < 64; i++) q6.put(off + 128 + i, (byte) 0xAA);
            for (int i = 0; i < 16; i++) q6.put(off + 192 + i, (byte) 1);
            q6.putShort(off + 208, Float.floatToFloat16(1f));
        }
        float[] q6Out = router.executeQ6KMatVec(
                q6.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN),
                kRows,
                kCols,
                ones).output();
        boolean q6Ok = allEqual(q6Out, 256.0f);

        int legacyRows = 128;
        int legacyCols = 2048;
        float[] legacyVector = new float[legacyCols];
        Arrays.fill(legacyVector, 1.0f);

        byte[] q4_0 = new byte[Math.toIntExact(KAIQ4_0Codec.matrixBytes(legacyRows, legacyCols))];
        int q4Blocks = legacyCols / KAIQ4_0Codec.BLOCK_ELEMENTS;
        int q4RowBytes = Math.toIntExact(KAIQ4_0Codec.rowBytes(legacyCols));
        for (int row = 0; row < legacyRows; row++) {
            int rowOff = row * q4RowBytes;
            for (int block = 0; block < q4Blocks; block++) {
                int off = rowOff + block * KAIQ4_0Codec.BLOCK_BYTES;
                short d = Float.floatToFloat16(1.0f);
                q4_0[off] = (byte) (d & 0xff);
                q4_0[off + 1] = (byte) ((d >>> 8) & 0xff);
                Arrays.fill(q4_0, off + 2, off + KAIQ4_0Codec.BLOCK_BYTES, (byte) 0x99);
            }
        }
        float[] q4_0Out = router.executeQ4_0MatVec(
                q4_0, legacyRows, legacyCols, legacyVector).output();
        boolean q4_0Ok = allEqual(q4_0Out, 2048.0f);

        int q8BlockBytes = 34;
        int q8Blocks = legacyCols / 32;
        int q8RowBytes = q8Blocks * q8BlockBytes;
        byte[] q8_0 = new byte[legacyRows * q8RowBytes];
        for (int row = 0; row < legacyRows; row++) {
            int rowOff = row * q8RowBytes;
            for (int block = 0; block < q8Blocks; block++) {
                int off = rowOff + block * q8BlockBytes;
                short d = Float.floatToFloat16(1.0f);
                q8_0[off] = (byte) (d & 0xff);
                q8_0[off + 1] = (byte) ((d >>> 8) & 0xff);
                Arrays.fill(q8_0, off + 2, off + q8BlockBytes, (byte) 1);
            }
        }
        float[] q8_0Out = router.executeQ8_0MatVec(
                q8_0, legacyRows, legacyCols, legacyVector).output();
        boolean q8_0Ok = allEqual(q8_0Out, 2048.0f);

        float[] mixedOut = router.executeQ4_0Q8_0MatVec(
                q4_0, legacyRows, legacyCols, legacyVector).output();
        boolean mixedOk = allSameFinite(mixedOut);

        long after = KAICpuParallelExecutor.parallelInvocations();
        long parallelCalls = after - before;
        boolean threshold = KAICpuParallelExecutor.willParallelize(fRows, fCols)
                && KAICpuParallelExecutor.willParallelize(kRows, kCols);
        boolean legacyThreshold = KAICpuParallelExecutor.willParallelize(legacyRows, legacyCols);
        boolean parallelUsed = !KAICpuParallelExecutor.enabled()
                || (threshold && legacyThreshold && parallelCalls >= 6);
        boolean certified = f32Ok && q4Ok && q6Ok
                && q4_0Ok && q8_0Ok && mixedOk && parallelUsed;

        return new Result(
                certified,
                KAICpuParallelExecutor.enabled(),
                KAICpuParallelExecutor.threads(),
                parallelCalls,
                f32Ok,
                q4Ok,
                q6Ok,
                q4_0Ok,
                q8_0Ok,
                mixedOk,
                certified
                        ? "CPU row-parallel MATVEC certified"
                        : "CPU row-parallel MATVEC mismatch");
    }

    private static boolean allSameFinite(float[] values) {
        if (values.length == 0 || !Float.isFinite(values[0])) return false;
        int bits = Float.floatToIntBits(values[0]);
        for (float value : values) {
            if (!Float.isFinite(value) || Float.floatToIntBits(value) != bits) return false;
        }
        return true;
    }

    private static boolean allEqual(float[] values, float expected) {
        for (float value : values) {
            if (Float.floatToIntBits(value) != Float.floatToIntBits(expected)) {
                return false;
            }
        }
        return true;
    }

    public record Result(
            boolean certified,
            boolean parallelEnabled,
            int threads,
            long parallelInvocations,
            boolean f32Certified,
            boolean q4KCertified,
            boolean q6KCertified,
            boolean q4_0Certified,
            boolean q8_0Certified,
            boolean q4_0Q8_0Certified,
            String detail) {
    }
}
