package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 isolated real Gate/Up Q4_K candidate selector.
 *
 * The established serial baseline and one-sync SERIAL_PAIR candidate are measured
 * in a safe CUDA context first. The experimental TALL_PAIR candidate is then
 * evaluated in a completely separate CUDA context, beginning with a 256-row smoke
 * test. A tall-kernel failure therefore cannot erase a valid SERIAL_PAIR result or
 * the already certified Q4/Q6 production path.
 */
public final class KAICudaQ4KGateUpProbe {
    private KAICudaQ4KGateUpProbe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-Q4K-GATEUP] RESULT=SKIP reason=q4-full-tensor-not-certified");
            return false;
        }
        KAILlamaWeightMatrix gate = null;
        KAILlamaWeightMatrix up = null;
        for (int layer = 0; layer < model.layerCount(); layer++) {
            String gateName = "blk." + layer + ".ffn_gate.weight";
            String upName = "blk." + layer + ".ffn_up.weight";
            if (!model.tensorStore().contains(gateName) || !model.tensorStore().contains(upName)) continue;
            KAILlamaWeightMatrix g = KAILlamaWeightMatrix.fromModel(model, gateName);
            KAILlamaWeightMatrix u = KAILlamaWeightMatrix.fromModel(model, upName);
            if (g.type() == KAITensorType.Q4_K && u.type() == KAITensorType.Q4_K
                    && g.rows() == u.rows() && g.cols() == u.cols()
                    && g.cols() == 3584 && (g.cols() & 255) == 0) {
                gate = g;
                up = u;
                break;
            }
        }
        if (gate == null) {
            System.out.println("[KAI-CUDA-Q4K-GATEUP] RESULT=SKIP reason=no-compatible-q4-gate-up-pair");
            return false;
        }

        int iterations = Math.max(2, Integer.getInteger("kai.cuda.q4k.gateUpProbe.iterations", 4));
        double minGainPct = Math.max(0.0, Double.parseDouble(System.getProperty(
                "kai.cuda.q4k.gateUpProbe.minImprovementPct", "3.0")));
        double requiredRatio = 1.0 - minGainPct / 100.0;
        float[] vector = new float[gate.cols()];
        Random random = new Random(0x622560L);
        for (int i = 0; i < vector.length; i++) vector[i] = (random.nextFloat() - 0.5f) * 2.0f;

        SafeResult safe;
        try {
            safe = runSafeCandidates(gate, up, vector, iterations);
        } catch (Throwable failure) {
            clear();
            System.out.println("[KAI-CUDA-Q4K-GATEUP] RESULT=UNAVAILABLE stage=SAFE reason="
                    + rootMessage(failure));
            return false;
        }

        String mode = "DISABLED";
        double selectedMs = safe.baselineMs();
        if (safe.serialPairNumerical() && safe.serialPairMs() < selectedMs * requiredRatio) {
            mode = "SERIAL_PAIR";
            selectedMs = safe.serialPairMs();
        }

        TallResult tall = runTallIsolated(gate, up, vector, safe.gateReference(), safe.upReference(), iterations);
        boolean tallNumerical = tall.available() && tall.numerical();
        if (tallNumerical && tall.tallPairMs() < selectedMs * requiredRatio) {
            mode = "TALL_PAIR";
            selectedMs = tall.tallPairMs();
        }

        boolean selected = !mode.equals("DISABLED");
        boolean tallSelected = mode.equals("TALL_PAIR");
        System.setProperty("kai.cuda.q4k.gateUpPair.selected", Boolean.toString(selected));
        System.setProperty("kai.cuda.q4k.gateUpPair.mode", mode);
        // V6.32.0: the isolated real-matrix predecode selector is authoritative.
        // Productive decode tokens no longer alternate SERIAL/TALL modes.
        String productionMode = selected ? mode : "DISABLED";
        System.setProperty("kai.cuda.q4k.gateUpPair.productionMode", productionMode);
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.selected", productionMode);
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.authority", "PREDECODE_ISOLATED_REAL_MATRIX_V6.32.0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.tokensPerturbed", "0");
        System.setProperty("kai.cuda.q4k.tall.gateUp.selected", Boolean.toString(tallSelected));
        System.setProperty("kai.cuda.matvec.q4k.tall.certified", Boolean.toString(tallNumerical));
        System.setProperty("kai.cuda.q4k.gateUpPair.numerical",
                Boolean.toString(safe.serialPairNumerical() && (!tall.available() || tall.numerical())));
        System.setProperty("kai.cuda.q4k.gateUpPair.baselineSerialMs", fmt(safe.baselineMs()));
        System.setProperty("kai.cuda.q4k.gateUpPair.serialPairMs", fmt(safe.serialPairMs()));
        System.setProperty("kai.cuda.q4k.gateUpPair.tallPairMs", fmt(tall.tallPairMs()));
        System.setProperty("kai.cuda.q4k.gateUpPair.selectedMs", fmt(selectedMs));
        System.setProperty("kai.cuda.q4k.tall.probe.available", Boolean.toString(tall.available()));
        System.setProperty("kai.cuda.q4k.tall.smoke.passed", Boolean.toString(tall.smokePassed()));
        System.setProperty("kai.cuda.q4k.tall.isolationRecovered", Boolean.toString(tall.isolationRecovered()));

        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-Q4K-GATEUP] gate=%s up=%s geometry=%dx%d baselineSerialMs=%.6f "
                + "serialPairMs=%.6f serialPairMaxAbs=%.9g serialPairMaxRel=%.9g "
                + "tallAvailable=%s tallSmoke=%s tallPairMs=%.6f tallMaxAbs=%.9g tallMaxRel=%.9g "
                + "isolationRecovered=%s selectedMs=%.6f speedup=%.3fx minGainPct=%.2f mode=%s productionMode=%s RESULT=READY%n",
                gate.name(), up.name(), gate.rows(), gate.cols(), safe.baselineMs(), safe.serialPairMs(),
                safe.serialPairError().maxAbs(), safe.serialPairError().maxRel(), tall.available(),
                tall.smokePassed(), tall.tallPairMs(), tall.error().maxAbs(), tall.error().maxRel(),
                tall.isolationRecovered(), selectedMs,
                selectedMs > 0.0 ? safe.baselineMs() / selectedMs : 0.0, minGainPct, mode, productionMode);
        if (!tall.available() && !tall.detail().isBlank()) {
            System.out.println("[KAI-CUDA-Q4K-TALL] RESULT=ISOLATED-UNAVAILABLE detail=" + tall.detail()
                    + " recovery=" + tall.isolationRecovered());
        }
        return selected;
    }

    private static SafeResult runSafeCandidates(KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up,
            float[] vector, int iterations) {
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer gateWeights = cuda.upload(gate.packedSegmentForCuda());
             PhoenixCudaBuffer upWeights = cuda.upload(up.packedSegmentForCuda());
             PhoenixCudaBuffer input = cuda.upload(vector);
             PhoenixCudaBuffer gateOut = cuda.upload(new float[gate.rows()]);
             PhoenixCudaBuffer upOut = cuda.upload(new float[up.rows()])) {

            cuda.matvecQ4K(gateWeights, gate.rows(), gate.cols(), input, gateOut);
            float[] gateReference = cuda.download(gateOut, gate.rows());
            cuda.matvecQ4K(upWeights, up.rows(), up.cols(), input, upOut);
            float[] upReference = cuda.download(upOut, up.rows());

            cuda.matvecQ4KPair(gateWeights, upWeights, gate.rows(), gate.cols(),
                    input, gateOut, upOut, false);
            Error serialError = compare(gateReference, upReference,
                    cuda.download(gateOut, gate.rows()), cuda.download(upOut, up.rows()));
            boolean serialNumerical = serialError.maxAbs() <= 1.0e-6 || serialError.maxRel() <= 1.0e-6;

            // Warm safe candidates, then alternate order to reduce clock/order bias.
            cuda.matvecQ4K(gateWeights, gate.rows(), gate.cols(), input, gateOut);
            cuda.matvecQ4K(upWeights, up.rows(), up.cols(), input, upOut);
            cuda.matvecQ4KPair(gateWeights, upWeights, gate.rows(), gate.cols(),
                    input, gateOut, upOut, false);

            long baselineNanos = 0L;
            long serialPairNanos = 0L;
            for (int i = 0; i < iterations; i++) {
                if ((i & 1) == 0) {
                    baselineNanos += timeBaseline(cuda, gateWeights, upWeights, gate, input, gateOut, upOut);
                    serialPairNanos += timePair(cuda, gateWeights, upWeights, gate, input, gateOut, upOut, false);
                } else {
                    serialPairNanos += timePair(cuda, gateWeights, upWeights, gate, input, gateOut, upOut, false);
                    baselineNanos += timeBaseline(cuda, gateWeights, upWeights, gate, input, gateOut, upOut);
                }
            }
            return new SafeResult(
                    baselineNanos / 1_000_000.0 / iterations,
                    serialPairNanos / 1_000_000.0 / iterations,
                    serialNumerical, serialError, gateReference, upReference);
        }
    }

    private static TallResult runTallIsolated(KAILlamaWeightMatrix gate, KAILlamaWeightMatrix up,
            float[] vector, float[] gateReference, float[] upReference, int iterations) {
        boolean attempted = false;
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer gateWeights = cuda.upload(gate.packedSegmentForCuda());
             PhoenixCudaBuffer upWeights = cuda.upload(up.packedSegmentForCuda());
             PhoenixCudaBuffer input = cuda.upload(vector)) {
            attempted = true;

            // Small real-layout smoke gate. The first rows are contiguous in block_q4_K,
            // so this exercises the exact shared-addressing logic before the full matrix.
            int smokeRows = Math.min(256, gate.rows());
            try (PhoenixCudaBuffer smokeOut = cuda.upload(new float[smokeRows])) {
                cuda.matvecQ4K(gateWeights, smokeRows, gate.cols(), input, smokeOut);
                float[] smokeReference = cuda.download(smokeOut, smokeRows);
                cuda.matvecQ4KTall(gateWeights, smokeRows, gate.cols(), input, smokeOut);
                float[] smokeTall = cuda.download(smokeOut, smokeRows);
                Error smokeError = compareOne(smokeReference, smokeTall);
                boolean smokeNumerical = smokeError.maxAbs() <= 1.0e-2 || smokeError.maxRel() <= 3.0e-3;
                if (!smokeNumerical) {
                    return new TallResult(true, false, false, 0.0, smokeError, true,
                            "smoke-numerical-reject");
                }
            }

            try (PhoenixCudaBuffer gateOut = cuda.upload(new float[gate.rows()]);
                 PhoenixCudaBuffer upOut = cuda.upload(new float[up.rows()])) {
                cuda.matvecQ4KPair(gateWeights, upWeights, gate.rows(), gate.cols(),
                        input, gateOut, upOut, true);
                Error fullError = compare(gateReference, upReference,
                        cuda.download(gateOut, gate.rows()), cuda.download(upOut, up.rows()));
                boolean numerical = fullError.maxAbs() <= 1.0e-2 || fullError.maxRel() <= 3.0e-3;
                if (!numerical) {
                    return new TallResult(true, true, false, 0.0, fullError, true,
                            "full-numerical-reject");
                }
                cuda.matvecQ4KPair(gateWeights, upWeights, gate.rows(), gate.cols(),
                        input, gateOut, upOut, true);
                long nanos = 0L;
                for (int i = 0; i < iterations; i++) {
                    nanos += timePair(cuda, gateWeights, upWeights, gate, input, gateOut, upOut, true);
                }
                return new TallResult(true, true, true,
                        nanos / 1_000_000.0 / iterations, fullError, true, "");
            }
        } catch (Throwable failure) {
            boolean recovered = attempted && verifyCudaRecovered(gate, vector);
            return new TallResult(false, false, false, 0.0, Error.ZERO, recovered,
                    rootMessage(failure));
        }
    }

    private static boolean verifyCudaRecovered(KAILlamaWeightMatrix gate, float[] vector) {
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer weights = cuda.upload(gate.packedSegmentForCuda());
             PhoenixCudaBuffer input = cuda.upload(vector);
             PhoenixCudaBuffer output = cuda.upload(new float[Math.min(128, gate.rows())])) {
            cuda.matvecQ4K(weights, Math.min(128, gate.rows()), gate.cols(), input, output);
            cuda.download(output, Math.min(128, gate.rows()));
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static long timeBaseline(PhoenixCudaF32MatVec cuda,
            PhoenixCudaBuffer gateWeights, PhoenixCudaBuffer upWeights,
            KAILlamaWeightMatrix gate, PhoenixCudaBuffer input,
            PhoenixCudaBuffer gateOut, PhoenixCudaBuffer upOut) {
        long t = System.nanoTime();
        cuda.matvecQ4K(gateWeights, gate.rows(), gate.cols(), input, gateOut);
        cuda.matvecQ4K(upWeights, gate.rows(), gate.cols(), input, upOut);
        return System.nanoTime() - t;
    }

    private static long timePair(PhoenixCudaF32MatVec cuda,
            PhoenixCudaBuffer gateWeights, PhoenixCudaBuffer upWeights,
            KAILlamaWeightMatrix gate, PhoenixCudaBuffer input,
            PhoenixCudaBuffer gateOut, PhoenixCudaBuffer upOut, boolean tall) {
        long t = System.nanoTime();
        cuda.matvecQ4KPair(gateWeights, upWeights, gate.rows(), gate.cols(),
                input, gateOut, upOut, tall);
        return System.nanoTime() - t;
    }

    private static Error compare(float[] gateRef, float[] upRef, float[] gateTest, float[] upTest) {
        Error g = compareOne(gateRef, gateTest);
        Error u = compareOne(upRef, upTest);
        return new Error(Math.max(g.maxAbs(), u.maxAbs()), Math.max(g.maxRel(), u.maxRel()));
    }

    private static Error compareOne(float[] ref, float[] test) {
        double maxAbs = 0.0;
        double maxRel = 0.0;
        int n = Math.min(ref.length, test.length);
        for (int i = 0; i < n; i++) {
            double abs = Math.abs(test[i] - ref[i]);
            maxAbs = Math.max(maxAbs, abs);
            maxRel = Math.max(maxRel, abs / Math.max(1.0e-6, Math.abs(ref[i])));
        }
        return new Error(maxAbs, maxRel);
    }

    private static void clear() {
        System.setProperty("kai.cuda.matvec.q4k.tall.certified", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.selected", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.mode", "DISABLED");
        System.setProperty("kai.cuda.q4k.gateUpPair.productionMode", "DISABLED");
        System.setProperty("kai.cuda.q4k.tall.gateUp.selected", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.numerical", "false");
        System.setProperty("kai.cuda.q4k.gateUpPair.baselineSerialMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.serialPairMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.tallPairMs", "0");
        System.setProperty("kai.cuda.q4k.gateUpPair.selectedMs", "0");
        System.setProperty("kai.cuda.q4k.tall.probe.available", "false");
        System.setProperty("kai.cuda.q4k.tall.smoke.passed", "false");
        System.setProperty("kai.cuda.q4k.tall.isolationRecovered", "false");
    }

    private static String fmt(double value) {
        return String.format(Locale.ROOT, "%.6f", value);
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }

    private record Error(double maxAbs, double maxRel) {
        private static final Error ZERO = new Error(0.0, 0.0);
    }

    private record SafeResult(double baselineMs, double serialPairMs,
            boolean serialPairNumerical, Error serialPairError,
            float[] gateReference, float[] upReference) { }

    private record TallResult(boolean available, boolean smokePassed, boolean numerical,
            double tallPairMs, Error error, boolean isolationRecovered, String detail) { }
}
