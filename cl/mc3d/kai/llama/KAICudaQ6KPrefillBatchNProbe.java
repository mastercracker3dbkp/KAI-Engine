package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * V6.32.0 real Q6_K Batched-N production gate.
 *
 * Unlike the older MULTI_VECTOR_ONE_SYNC characterization, the candidate
 * kernel decodes each packed Q6 weight once per tile of four prompt vectors
 * and reuses that decoded weight across four accumulators. Each unique Q6_K
 * prefill geometry is gated independently against the established CPU batch
 * path so a slow geometry can remain on CPU without disabling faster shapes.
 */
public final class KAICudaQ6KPrefillBatchNProbe {
    private KAICudaQ6KPrefillBatchNProbe() { }

    private static final int DEFAULT_BATCH = 9;
    private static final int DEFAULT_MIN_BATCH = 8;

    public static String geometryProperty(int rows, int cols) {
        return "kai.cuda.prefill.q6.batchN.geometry." + rows + "x" + cols + ".certified";
    }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null || !Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-PREFILL-Q6-BATCHN] RESULT=SKIP reason=q6-full-tensor-not-certified");
            return false;
        }

        int batch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q6.batchN.probeBatch", DEFAULT_BATCH));
        int minBatch = Math.max(4, Integer.getInteger("kai.cuda.prefill.q6.batchN.minBatch", DEFAULT_MIN_BATCH));
        double minGainPct = Math.max(0.0, Double.parseDouble(
                System.getProperty("kai.cuda.prefill.q6.batchN.minGainPct", "5.0")));
        Map<String, KAILlamaWeightMatrix> reps = representatives(model);
        if (reps.isEmpty()) {
            System.out.println("[KAI-CUDA-PREFILL-Q6-BATCHN] RESULT=SKIP reason=no-q6-prefill-geometries");
            return false;
        }

        int passed = 0;
        double minPassedSpeedup = Double.POSITIVE_INFINITY;
        StringBuilder profile = new StringBuilder();
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open()) {
            int route = 0;
            for (Map.Entry<String, KAILlamaWeightMatrix> e : reps.entrySet()) {
                route++;
                KAILlamaWeightMatrix m = e.getValue();
                RouteResult r = probeRoute(cuda, m, batch, minGainPct, route);
                System.setProperty(geometryProperty(m.rows(), m.cols()), Boolean.toString(r.pass));
                if (profile.length() > 0) profile.append(',');
                profile.append(e.getKey()).append(':').append(String.format(Locale.ROOT, "%.3f", r.speedup))
                        .append(r.pass ? 'G' : 'C');
                if (r.pass) {
                    passed++;
                    minPassedSpeedup = Math.min(minPassedSpeedup, r.speedup);
                }
            }
        } catch (Throwable failure) {
            System.out.println("[KAI-CUDA-PREFILL-Q6-BATCHN] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            return false;
        }

        boolean certified = passed > 0;
        System.setProperty("kai.cuda.prefill.q6.batchN.certified", Boolean.toString(certified));
        System.setProperty("kai.cuda.prefill.q6.batchN.routes", passed + "/" + reps.size());
        System.setProperty("kai.cuda.prefill.q6.batchN.profile", profile.toString());
        System.setProperty("kai.cuda.prefill.q6.batchN.probeBatch", Integer.toString(batch));
        System.setProperty("kai.cuda.prefill.q6.batchN.minBatch", Integer.toString(minBatch));
        System.setProperty("kai.cuda.prefill.q6.batchN.tile", "4");
        System.setProperty("kai.cuda.prefill.q6.batchN.minPassedSpeedup",
                certified ? String.format(Locale.ROOT, "%.9f", minPassedSpeedup) : "0");
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREFILL-Q6-BATCHN] RESULT=%s routes=%d/%d probeN=%d minRuntimeN=%d tile=4 minPassedSpeedup=%.3fx profile=%s authority=%s%n",
                certified ? "PASS" : "REJECT", passed, reps.size(), batch, minBatch,
                certified ? minPassedSpeedup : 0.0, profile,
                certified ? "GEOMETRY_PRODUCTION_GATE" : "CPU_PREFILL");
        return certified;
    }

    private static RouteResult probeRoute(PhoenixCudaF32MatVec cuda, KAILlamaWeightMatrix m,
            int batch, double minGainPct, int route) {
        float[][] x = new float[batch][m.cols()];
        Random rnd = new Random(0x622630L + route * 7919L + m.rows() * 31L + m.cols());
        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < m.cols(); i++) x[b][i] = (rnd.nextFloat() - 0.5f) * 2.0f;
        }

        float[][] cpu = new float[batch][m.rows()];
        // One warm pass stabilizes the exact CPU prefill path selected by the process.
        m.q6KCpuBatchForCudaProbe(x, cpu);
        long cpuStart = System.nanoTime();
        m.q6KCpuBatchForCudaProbe(x, cpu);
        double cpuMs = (System.nanoTime() - cpuStart) / 1_000_000.0;

        try (PhoenixCudaBuffer weights = cuda.upload(m.packedSegmentForCuda())) {
            // Warm the new PTX/JIT before measured candidate timing.
            cuda.matvecQ6KBatchNReuse4(weights, m.rows(), m.cols(), x);
            PhoenixCudaF32MatVec.BatchProjectionResult gpu =
                    cuda.matvecQ6KBatchNReuse4(weights, m.rows(), m.cols(), x);
            Error err = compare(cpu, gpu.outputs());
            boolean numerical = err.maxAbs <= 1.0e-2 || err.maxRel <= 3.0e-3;
            double speedup = gpu.totalMs() > 0.0 ? cpuMs / gpu.totalMs() : 0.0;
            boolean performance = speedup >= 1.0 + minGainPct / 100.0;
            boolean pass = numerical && performance;
            long packedBytes = (long) m.rows() * (m.cols() / 256L) * 210L;
            int tiles = (batch + 3) / 4;
            long avoided = (long) Math.max(0, batch - tiles) * packedBytes;
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-Q6-BATCHN] route=%d tensor=%s geometry=%dx%d N=%d tile=4 cpuMs=%.6f gpuTotalMs=%.6f h2dMs=%.6f kernelMs=%.6f d2hMs=%.6f speedup=%.3fx maxAbs=%.9g maxRel=%.9g weightPasses=%d->%d avoidedWeightBytes=%d numerical=%s performance=%s RESULT=%s%n",
                    route, m.name(), m.rows(), m.cols(), batch, cpuMs, gpu.totalMs(), gpu.h2dMs(),
                    gpu.kernelMs(), gpu.d2hMs(), speedup, err.maxAbs, err.maxRel,
                    batch, tiles, avoided, numerical, performance, pass ? "PASS" : "REJECT");
            return new RouteResult(pass, speedup);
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
                if (m.type() != KAITensorType.Q6_K || (m.cols() & 255) != 0) continue;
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
        System.setProperty("kai.cuda.prefill.q6.batchN.certified", "false");
        System.setProperty("kai.cuda.prefill.q6.batchN.routes", "0/0");
        System.setProperty("kai.cuda.prefill.q6.batchN.profile", "");
    }

    private static String rootMessage(Throwable failure) {
        Throwable r = failure;
        while (r.getCause() != null) r = r.getCause();
        return r.getClass().getSimpleName() + (r.getMessage() == null ? "" : ": " + r.getMessage());
    }

    private record RouteResult(boolean pass, double speedup) { }
    private record Error(double maxAbs, double maxRel) { }
}
