package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for the corrected llama.cpp b8873-style Q4_Kx8 x Q8_K GEMV. */
public final class KAIQ4KLlamaX8Probe {

    public Result certify() {
        if (!KAIQ4KLlamaX8VectorKernel.available()) {
            return new Result(true, false, 0.0, 0.0, 0L, 0L,
                    "optional llama Q4_Kx8 candidate skipped: Vector API unavailable");
        }

        final int rows = 13; // deliberately exercises a partial 8-row tile
        final int cols = 512;
        ByteBuffer packed = makeQ4(rows, cols, 0x62045L);
        KAIQ4KLlamaX8RepackedMatrix.resetStats();
        KAIQ4KLlamaX8VectorKernel.resetStats();
        KAIQ4KLlamaX8RepackedMatrix repacked =
                KAIQ4KLlamaX8RepackedMatrix.maybeCreate(
                        "blk.0.ffn_gate.weight", packed, rows, cols);
        if (repacked == null) {
            return new Result(false, true, Double.POSITIVE_INFINITY,
                    Double.POSITIVE_INFINITY, 0L, 0L, "repack construction failed");
        }

        float[] vector = vector(cols);
        KAIQ8_KActivation q8 = KAIQ4_KCodec.quantizeActivation(vector);
        float[] actual = new float[rows];
        KAIQ4KLlamaX8VectorKernel.dotRows(repacked, 0, rows, q8, actual);

        double maxAbs = 0.0;
        double maxRel = 0.0;
        for (int row = 0; row < rows; row++) {
            float expected = KAIQ4_KCodec.dotRowQ8(packed, row, cols, q8);
            double abs = Math.abs((double) actual[row] - expected);
            double rel = abs / Math.max(1.0e-6, Math.abs((double) expected));
            maxAbs = Math.max(maxAbs, abs);
            maxRel = Math.max(maxRel, rel);
        }

        int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
        long expectedLongLoads = 0L;
        long expectedVectorLoads = (long) repacked.tiles() * blocks * 4L * 8L;
        boolean stats = KAIQ4KLlamaX8VectorKernel.tileCalls() == repacked.tiles()
                && KAIQ4KLlamaX8VectorKernel.rows() == rows
                && KAIQ4KLlamaX8VectorKernel.qLongLoads() == expectedLongLoads
                && KAIQ4KLlamaX8VectorKernel.qVectorLoads() == expectedVectorLoads;
        boolean layout = repacked.executionByteSize()
                == (long) repacked.tiles() * blocks
                * KAIQ4KLlamaX8RepackedMatrix.EXECUTION_BYTES_PER_BLOCK;
        boolean compactVsLowReg = KAIQ4KLlamaX8RepackedMatrix.EXECUTION_BYTES_PER_BLOCK
                < KAIQ4K8x8RepackedMatrix.TILE_BLOCK_BYTES;
        boolean buildOnce = KAIQ4KLlamaX8RepackedMatrix.matrixCount() == 1L;

        // Q8_K changes arithmetic versus the direct F32-vector kernel. Against
        // the scalar Q4_K x Q8_K reference only reduction order differs.
        String mode = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8);
        boolean modeRoundTrip = mode.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(mode));
        boolean historicalV45Config = KAICpuThreadAutotuner.jointAutoConfigLabelsV45ForProbe()
                .contains("E_LLAMA_Q4_KX8_Q8K_FMA4");
        boolean isolatedV46 = !KAICpuThreadAutotuner.jointAutoConfigLabelsV46ForProbe()
                .contains("E_LLAMA_Q4_KX8_Q8K_FMA4");
        boolean v59Config = "X_LLAMA_Q4_KX8_Q6_MEMORYSEGMENT_SHARED".equals(
                KAICpuThreadAutotuner.jointConfigLabelForProbe(
                        KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8,
                        KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED));
        // Historical V45 X8 certification validates math/layout/round-trip only.
        // Current AUTO policy is intentionally independent: V6.32.0 freezes X8
        // as a probe-only known loser while preserving the implementation.
        boolean functionalCompatibility = KAICpuAutotuneProfileStore.COMPATIBILITY.startsWith("V6.32.0-P1|")
                && KAICpuAutotuneProfileStore.COMPATIBILITY.contains("LLAMA_B8873_Q4_KX8_DIRECT_MEMORYSEGMENT_LOAD");
        boolean currentPolicyCompatibility = KAICpuAutotuneProfileStore.COMPATIBILITY.contains("LLAMA_X8_PROBE_ONLY");
        boolean compatibility = functionalCompatibility && currentPolicyCompatibility;
        boolean certified = maxAbs <= 0.01 && maxRel <= 0.002
                && stats && layout && compactVsLowReg && buildOnce
                && modeRoundTrip && historicalV45Config && isolatedV46 && v59Config && compatibility;
        String detail = String.format(Locale.ROOT,
                "maxAbs=%.9f maxRel=%.9f rows=%d cols=%d tiles=%d blocks=%d "
                + "bytes=%d direct=%d heap=%d lowRegBytesPerBlock=%d x8BytesPerBlock=%d "
                + "qLongLoads=%d qVectorLoads=%d stats=%s layout=%s compact=%s buildOnce=%s "
                + "modeRoundTrip=%s historicalV45Config=%s isolatedV46=%s v59Config=%s compat=%s",
                maxAbs, maxRel, rows, cols, repacked.tiles(), blocks,
                repacked.executionByteSize(), repacked.directByteSize(), repacked.heapByteSize(),
                KAIQ4K8x8RepackedMatrix.TILE_BLOCK_BYTES,
                KAIQ4KLlamaX8RepackedMatrix.EXECUTION_BYTES_PER_BLOCK,
                KAIQ4KLlamaX8VectorKernel.qLongLoads(),
                KAIQ4KLlamaX8VectorKernel.qVectorLoads(),
                stats, layout, compactVsLowReg, buildOnce,
                modeRoundTrip, historicalV45Config, isolatedV46, v59Config, compatibility);
        long bytes = repacked.executionByteSize();
        long loads = KAIQ4KLlamaX8VectorKernel.qLongLoads();
        KAIQ4KLlamaX8VectorKernel.resetStats();
        KAIQ4KLlamaX8RepackedMatrix.resetStats();
        return new Result(certified, true, maxAbs, maxRel, bytes, loads, detail);
    }

    private static float[] vector(int cols) {
        float[] out = new float[cols];
        for (int i = 0; i < cols; i++) {
            out[i] = (float) (Math.sin(i * 0.017) * 0.75
                    + Math.cos(i * 0.0031) * 0.2);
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

    public record Result(boolean certified, boolean available,
                         double maxAbsError, double maxRelativeError,
                         long repackBytes, long qLongLoads, String detail) { }
}
