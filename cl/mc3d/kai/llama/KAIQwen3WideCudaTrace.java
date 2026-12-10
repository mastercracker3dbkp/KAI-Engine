package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * v6.54.56 read-only, opt-in diagnostic statistics for the Qwen3 wide-head
 * prefill/decode boundary. No tensors or credentials are printed; only finite
 * error statistics and their head/component coordinates. Diagnostic failures
 * must never alter the existing CUDA certification or fallback decisions.
 */
public final class KAIQwen3WideCudaTrace {
    private static final Map<Object, Boolean> GPU_ROPE_SEEN =
            Collections.synchronizedMap(new WeakHashMap<>());
    private static final Map<Object, Boolean> GPU_KV_SEEN =
            Collections.synchronizedMap(new WeakHashMap<>());

    private KAIQwen3WideCudaTrace() { }

    public static boolean enabledFor(int layer) {
        return Boolean.getBoolean("kai.qwen3.wide.trace.enabled")
                && (Integer.getInteger("kai.qwen3.wide.trace.layer", 6) == -1
                    || Integer.getInteger("kai.qwen3.wide.trace.layer", 6) == layer);
    }

    static boolean firstGpuRope(Object weights, int layer) {
        return enabledFor(layer) && GPU_ROPE_SEEN.putIfAbsent(weights, Boolean.TRUE) == null;
    }

    static boolean firstGpuKv(Object weights, int layer) {
        return enabledFor(layer) && GPU_KV_SEEN.putIfAbsent(weights, Boolean.TRUE) == null;
    }

    /** A few stable positions, not a complete copy of a potentially long KV. */
    public static int[] samplePositions(int positions) {
        if (positions <= 0) return new int[0];
        return Arrays.stream(new int[] {0, (positions - 1) / 2, positions - 1})
                .distinct().toArray();
    }

    public static int[] sampleHeads(int heads) {
        if (heads <= 0) return new int[0];
        return Arrays.stream(new int[] {0, (heads - 1) / 2, heads - 1})
                .distinct().toArray();
    }

    public static Summary compare(float[] actual, float[] expected, int headDim) {
        if (actual == null || expected == null || actual.length != expected.length
                || headDim <= 0 || actual.length % headDim != 0) {
            throw new IllegalArgumentException("diagnostic tensor shape mismatch");
        }
        double worstAbs = 0, worstRel = 0, square = 0, sumAbs = 0;
        int worstIndex = -1, nonFinite = 0, above5e4 = 0, above1e3 = 0;
        for (int i = 0; i < actual.length; i++) {
            double a = actual[i], b = expected[i];
            if (!Double.isFinite(a) || !Double.isFinite(b)) {
                nonFinite++;
                if (worstIndex < 0) worstIndex = i;
                continue;
            }
            double diff = Math.abs(a - b);
            double rel = diff / Math.max(1e-6, Math.abs(b));
            if (diff > worstAbs || worstIndex < 0) {
                worstAbs = diff;
                worstIndex = i;
            }
            worstRel = Math.max(worstRel, rel);
            square += diff * diff;
            sumAbs += diff;
            if (diff > 5e-4) above5e4++;
            if (diff > 1e-3) above1e3++;
        }
        int finite = actual.length - nonFinite;
        return new Summary(actual.length, worstIndex < 0 ? 0 : worstIndex / headDim,
                worstIndex < 0 ? 0 : worstIndex % headDim, worstAbs, worstRel,
                finite == 0 ? Double.NaN : Math.sqrt(square / finite),
                finite == 0 ? Double.NaN : sumAbs / finite,
                above5e4, above1e3, nonFinite);
    }

    public record Summary(int size, int maxAbsHead, int maxAbsComponent,
                          double maxAbs, double maxRel, double rmsAbs, double meanAbs,
                          int above5e4, int above1e3, int nonFinite) { }

    public static void log(String stage, int layer, int position, String component,
                           Summary data, String detail) {
        if (!enabledFor(layer)) return;
        System.out.printf(Locale.ROOT,
                "[KAI-QWEN3-WIDE-TRACE] stage=%s layer=%d position=%d component=%s "
                + "elements=%d maxAbs=%.9g maxRel=%.9g rmsAbs=%.9g meanAbs=%.9g "
                + "worstHead=%d worstDim=%d above5e4=%d above1e3=%d nonFinite=%d %s%n",
                stage, layer, position, component, data.size(), data.maxAbs(), data.maxRel(),
                data.rmsAbs(), data.meanAbs(), data.maxAbsHead(), data.maxAbsComponent(),
                data.above5e4(), data.above1e3(), data.nonFinite(), detail == null ? "" : detail);
    }

    public static void event(String stage, int layer, int position, String detail) {
        if (enabledFor(layer))
            System.out.printf(Locale.ROOT,
                    "[KAI-QWEN3-WIDE-TRACE] stage=%s layer=%d position=%d %s%n",
                    stage, layer, position, detail == null ? "" : detail);
    }
}
