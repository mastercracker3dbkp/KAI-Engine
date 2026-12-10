package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * V6.32.0 Q4_K Batched-N selector.
 *
 * Tile-4 remains the established production baseline. Tile-8 is promoted per
 * geometry only when it is numerically valid and measurably faster than tile-4.
 * If tile-8 loses, tile-4 remains authoritative. If tile-4 itself no longer
 * beats CPU, that geometry remains on CPU.
 */
public final class KAICudaQ4KPrefillBatchNProbe {
    private KAICudaQ4KPrefillBatchNProbe() { }

    private static final int DEFAULT_BATCH = 9;
    private static final int DEFAULT_MIN_BATCH = 8;

    public static String geometryProperty(int rows, int cols) {
        return "kai.cuda.prefill.q4.batchN.geometry." + rows + "x" + cols + ".certified";
    }

    public static String geometryTileProperty(int rows, int cols) {
        return "kai.cuda.prefill.q4.batchN.geometry." + rows + "x" + cols + ".tile";
    }

    public static int selectedTile(int rows, int cols) {
        return Integer.getInteger(geometryTileProperty(rows, cols), 4);
    }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-PREFILL-Q4-BATCHN] RESULT=SKIP reason=q4-full-tensor-not-certified");
            return false;
        }

        int batch = Math.max(8, Integer.getInteger("kai.cuda.prefill.q4.batchN.probeBatch", DEFAULT_BATCH));
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q4.batchN.minBatch", DEFAULT_MIN_BATCH));
        double cpuMinGainPct = Math.max(0.0, Double.parseDouble(
                System.getProperty("kai.cuda.prefill.q4.batchN.minGainPct", "5.0")));
        double tile8MinGainPct = Math.max(0.0, Double.parseDouble(
                System.getProperty("kai.cuda.prefill.q4.batchN.tile8.minGainPct", "3.0")));
        Map<String, KAILlamaWeightMatrix> reps = representatives(model);
        if (reps.isEmpty()) {
            System.out.println("[KAI-CUDA-PREFILL-Q4-BATCHN] RESULT=SKIP reason=no-q4-prefill-geometries");
            return false;
        }

        int passed = 0, tile4Routes = 0, tile8Routes = 0;
        double minPassedSpeedup = Double.POSITIVE_INFINITY;
        StringBuilder profile = new StringBuilder();
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open()) {
            int route = 0;
            for (Map.Entry<String, KAILlamaWeightMatrix> e : reps.entrySet()) {
                route++;
                KAILlamaWeightMatrix m = e.getValue();
                RouteResult r = probeRoute(cuda, m, batch, cpuMinGainPct, tile8MinGainPct, route);
                System.setProperty(geometryProperty(m.rows(), m.cols()), Boolean.toString(r.pass));
                System.setProperty(geometryTileProperty(m.rows(), m.cols()), Integer.toString(r.selectedTile));
                if (profile.length() > 0) profile.append(',');
                profile.append(e.getKey())
                        .append(":t4=").append(String.format(Locale.ROOT, "%.3f", r.tile4CpuSpeedup))
                        .append("x,t8=").append(String.format(Locale.ROOT, "%.3f", r.tile8CpuSpeedup))
                        .append("x,").append(r.pass ? ("T" + r.selectedTile) : "CPU");
                if (r.pass) {
                    passed++;
                    minPassedSpeedup = Math.min(minPassedSpeedup,
                            r.selectedTile == 8 ? r.tile8CpuSpeedup : r.tile4CpuSpeedup);
                    if (r.selectedTile == 8) tile8Routes++; else tile4Routes++;
                }
            }
        } catch (Throwable failure) {
            System.out.println("[KAI-CUDA-PREFILL-Q4-BATCHN] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }

        boolean certified = passed > 0;
        String tileSummary = tile8Routes > 0 && tile4Routes > 0 ? "MIXED_4_8"
                : tile8Routes > 0 ? "8" : "4";
        System.setProperty("kai.cuda.prefill.q4.batchN.certified", Boolean.toString(certified));
        System.setProperty("kai.cuda.prefill.q4.batchN.routes", passed + "/" + reps.size());
        System.setProperty("kai.cuda.prefill.q4.batchN.profile", profile.toString());
        System.setProperty("kai.cuda.prefill.q4.batchN.probeBatch", Integer.toString(batch));
        System.setProperty("kai.cuda.prefill.q4.batchN.minBatch", Integer.toString(minBatch));
        System.setProperty("kai.cuda.prefill.q4.batchN.tile", tileSummary);
        System.setProperty("kai.cuda.prefill.q4.batchN.tile4.routes", Integer.toString(tile4Routes));
        System.setProperty("kai.cuda.prefill.q4.batchN.tile8.routes", Integer.toString(tile8Routes));
        System.setProperty("kai.cuda.prefill.q4.batchN.tile8.minGainPct", String.format(Locale.ROOT, "%.3f", tile8MinGainPct));
        System.setProperty("kai.cuda.prefill.q4.batchN.minPassedSpeedup",
                certified ? String.format(Locale.ROOT, "%.9f", minPassedSpeedup) : "0");
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREFILL-Q4-BATCHN] RESULT=%s routes=%d/%d probeN=%d minRuntimeN=%d selector=TILE4_VS_TILE8 tile4Routes=%d tile8Routes=%d tile8MinGainPct=%.2f minPassedSpeedup=%.3fx profile=%s authority=%s%n",
                certified ? "PASS" : "REJECT", passed, reps.size(), batch, minBatch,
                tile4Routes, tile8Routes, tile8MinGainPct,
                certified ? minPassedSpeedup : 0.0, profile,
                certified ? "GEOMETRY_TILE_SELECTOR" : "CPU_PREFILL");
        return certified;
    }

    private static RouteResult probeRoute(PhoenixCudaF32MatVec cuda, KAILlamaWeightMatrix m,
            int batch, double cpuMinGainPct, double tile8MinGainPct, int route) {
        float[][] x = new float[batch][m.cols()];
        Random rnd = new Random(0x622670L + route * 7919L + m.rows() * 31L + m.cols());
        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < m.cols(); i++) x[b][i] = (rnd.nextFloat() - 0.5f) * 2.0f;
        }

        float[][] cpu = new float[batch][m.rows()];
        m.q4KCpuBatchForCudaProbe(x, cpu);
        long cpuStart = System.nanoTime();
        m.q4KCpuBatchForCudaProbe(x, cpu);
        double cpuMs = (System.nanoTime() - cpuStart) / 1_000_000.0;

        try (PhoenixCudaBuffer weights = cuda.upload(m.packedSegmentForCuda())) {
            cuda.matvecQ4KBatchNReuse4(weights, m.rows(), m.cols(), x);
            cuda.matvecQ4KBatchNReuse8(weights, m.rows(), m.cols(), x);
            PhoenixCudaF32MatVec.BatchProjectionResult tile4 =
                    cuda.matvecQ4KBatchNReuse4(weights, m.rows(), m.cols(), x);
            PhoenixCudaF32MatVec.BatchProjectionResult tile8 =
                    cuda.matvecQ4KBatchNReuse8(weights, m.rows(), m.cols(), x);

            Error e4 = compare(cpu, tile4.outputs());
            Error e8 = compare(cpu, tile8.outputs());
            boolean n4 = e4.maxAbs <= 1.0e-2 || e4.maxRel <= 3.0e-3;
            boolean n8 = e8.maxAbs <= 1.0e-2 || e8.maxRel <= 3.0e-3;
            double s4 = tile4.totalMs() > 0.0 ? cpuMs / tile4.totalMs() : 0.0;
            double s8 = tile8.totalMs() > 0.0 ? cpuMs / tile8.totalMs() : 0.0;
            boolean tile4Pass = n4 && s4 >= 1.0 + cpuMinGainPct / 100.0;
            double tile8Vs4 = tile8.totalMs() > 0.0 ? tile4.totalMs() / tile8.totalMs() : 0.0;
            boolean tile8Wins = tile4Pass && n8 && tile8Vs4 >= 1.0 + tile8MinGainPct / 100.0;
            int selected = tile8Wins ? 8 : 4;
            boolean pass = tile4Pass;
            int tile4Passes = (batch + 3) / 4;
            int tile8Passes = (batch + 7) / 8;
            long packedBytes = (long) m.rows() * (m.cols() / 256L) * 144L;
            long avoided4 = (long) Math.max(0, batch - tile4Passes) * packedBytes;
            long avoided8 = (long) Math.max(0, batch - tile8Passes) * packedBytes;
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-Q4-TILE-SELECT] route=%d tensor=%s geometry=%dx%d N=%d cpuMs=%.6f tile4TotalMs=%.6f tile4KernelMs=%.6f tile4CpuSpeedup=%.3fx tile8TotalMs=%.6f tile8KernelMs=%.6f tile8CpuSpeedup=%.3fx tile8Vs4=%.3fx tile8MinGainPct=%.2f maxAbs4=%.9g maxRel4=%.9g maxAbs8=%.9g maxRel8=%.9g passes4=%d passes8=%d avoidedBytes4=%d avoidedBytes8=%d numerical4=%s numerical8=%s selected=%s RESULT=%s%n",
                    route, m.name(), m.rows(), m.cols(), batch, cpuMs,
                    tile4.totalMs(), tile4.kernelMs(), s4,
                    tile8.totalMs(), tile8.kernelMs(), s8, tile8Vs4, tile8MinGainPct,
                    e4.maxAbs, e4.maxRel, e8.maxAbs, e8.maxRel,
                    tile4Passes, tile8Passes, avoided4, avoided8, n4, n8,
                    pass ? ("TILE" + selected) : "CPU", pass ? "PASS" : "REJECT");
            return new RouteResult(pass, selected, s4, s8);
        }
    }

    private static Map<String, KAILlamaWeightMatrix> representatives(KAILlamaModel model) {
        LinkedHashMap<String, KAILlamaWeightMatrix> out = new LinkedHashMap<>();
        String[] suffixes = {".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                ".attn_output.weight", ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"};
        for (int layer = 0; layer < model.layerCount(); layer++) {
            for (String suffix : suffixes) {
                String name = "blk." + layer + suffix;
                if (!model.tensorStore().contains(name)) continue;
                KAILlamaWeightMatrix m = KAILlamaWeightMatrix.fromModel(model, name);
                if (m.type() != KAITensorType.Q4_K || (m.cols() & 255) != 0) continue;
                out.putIfAbsent(m.rows() + "x" + m.cols(), m);
            }
        }
        return out;
    }

    private static Error compare(float[][] expected, float[][] actual) {
        double maxAbs = 0.0, maxRel = 0.0;
        for (int b = 0; b < expected.length; b++) {
            for (int i = 0; i < expected[b].length; i++) {
                double a = expected[b][i], c = actual[b][i];
                double d = Math.abs(a - c);
                maxAbs = Math.max(maxAbs, d);
                maxRel = Math.max(maxRel, d / Math.max(1.0e-2, Math.abs(a)));
            }
        }
        return new Error(maxAbs, maxRel);
    }

    private static void clear() {
        System.setProperty("kai.cuda.prefill.q4.batchN.certified", "false");
        System.setProperty("kai.cuda.prefill.q4.batchN.routes", "0/0");
        System.setProperty("kai.cuda.prefill.q4.batchN.profile", "");
        System.setProperty("kai.cuda.prefill.q4.batchN.tile4.routes", "0");
        System.setProperty("kai.cuda.prefill.q4.batchN.tile8.routes", "0");
    }

    private static String rootMessage(Throwable failure) {
        Throwable r = failure;
        while (r.getCause() != null) r = r.getCause();
        return r.getClass().getSimpleName() + (r.getMessage() == null ? "" : ": " + r.getMessage());
    }

    private record RouteResult(boolean pass, int selectedTile, double tile4CpuSpeedup, double tile8CpuSpeedup) { }
    private record Error(double maxAbs, double maxRel) { }
}
