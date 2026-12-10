package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

/** V6.32.0 certification for Q4_K runtime A/B dispatch and profile cross-tab. */
public final class KAIQ4KDecodeABProbe {

    public Result certify() {
        final int rows = 8;
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62012L);
        float[] vector = new float[cols];
        for (int i = 0; i < cols; i++) {
            vector[i] = (float) (Math.sin(i * 0.013) * 0.7 + Math.cos(i * 0.0041) * 0.3);
        }

        KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
        double scalarMaxAbs = 0.0;
        double fmaMaxAbs = 0.0;
        try {
            for (int row = 0; row < rows; row++) {
                float reference = KAIQ4_KCodec.dotRow(packed, row, cols, vector);
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.SCALAR);
                float scalar = KAIQ4_KCodec.dotRowDecode(packed, row, cols, vector);
                scalarMaxAbs = Math.max(scalarMaxAbs, Math.abs((double) scalar - reference));
                KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.FMA2);
                float fma = KAIQ4_KCodec.dotRowDecode(packed, row, cols, vector);
                fmaMaxAbs = Math.max(fmaMaxAbs, Math.abs((double) fma - reference));
            }
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }

        // Prove type+role accounting cannot repeat the V6.32.0 ambiguity.
        KAICpuKernelProfile profile = new KAICpuKernelProfile();
        profile.record(KAITensorType.Q6_K, "blk.0.ffn_down.weight", 1, 1, 1_000L);
        profile.record(KAITensorType.Q6_K, "output.weight", 1, 1, 2_000L);
        profile.record(KAITensorType.Q4_K, "blk.1.ffn_down.weight", 1, 1, 3_000L);
        KAICpuKernelProfile.Snapshot snap = profile.snapshot();
        long q6Total = snap.type(KAITensorType.Q6_K).nanos();
        long q6Cross = snap.typeRoleTotal(KAITensorType.Q6_K).nanos();
        long q6Down = snap.typeRole(KAITensorType.Q6_K, KAICpuKernelProfile.Role.FFN_DOWN).nanos();
        long q6Output = snap.typeRole(KAITensorType.Q6_K, KAICpuKernelProfile.Role.OUTPUT).nanos();
        long allDown = snap.role(KAICpuKernelProfile.Role.FFN_DOWN).nanos();

        boolean certified = scalarMaxAbs == 0.0
                && fmaMaxAbs <= 2.0e-3
                && snap.crossTabInvariant(KAITensorType.Q6_K)
                && q6Total == 3_000L
                && q6Cross == 3_000L
                && q6Down == 1_000L
                && q6Output == 2_000L
                && allDown == 4_000L;
        return new Result(certified, scalarMaxAbs, fmaMaxAbs,
                q6Total, q6Cross, q6Down, q6Output, allDown);
    }

    private static ByteBuffer makeQ4(int rows, int cols, long seed) {
        int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer out = ByteBuffer.allocate(rows * rowBytes).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(seed);
        for (int row = 0; row < rows; row++) {
            int base = row * rowBytes;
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

    public record Result(
            boolean certified,
            double scalarMaxAbsError,
            double fmaMaxAbsError,
            long q6TypeNanos,
            long q6CrossNanos,
            long q6DownNanos,
            long q6OutputNanos,
            long allDownNanos) { }
}
