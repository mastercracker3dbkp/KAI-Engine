package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.concurrent.CompletableFuture;

/**
 * V6.32.0 starts the CUDA pre-decode warmup near the tail of CPU prefill.
 * This keeps its cost hidden while avoiding the multi-second finish-to-decode
 * gap observed when warmup was launched at prefill start.
 */
public final class KAICudaLateWarmupCoordinator {
    private static final Object LOCK = new Object();
    private static KAILlamaForwardWeights weights;
    private static CompletableFuture<Boolean> future;
    private static int leadLayers = 1;
    private static int triggerLayer = -1;
    private static long startedNanos;
    private static volatile long finishedNanos;
    private static boolean armed;

    private KAICudaLateWarmupCoordinator() { }

    public static void arm(KAILlamaForwardWeights w, int requestedLeadLayers) {
        synchronized (LOCK) {
            weights = w;
            future = null;
            leadLayers = Math.max(1, requestedLeadLayers);
            triggerLayer = -1;
            startedNanos = 0L;
            finishedNanos = 0L;
            armed = w != null && Boolean.getBoolean("kai.cuda.production.enabled");
            System.setProperty("kai.cuda.predecodeWarmup.late.triggerLayer", "-1");
            System.setProperty("kai.cuda.predecodeWarmup.late.finishToDecodeMs", "0");
            System.setProperty("kai.cuda.predecodeWarmup.late.leadLayers", Integer.toString(leadLayers));
        }
    }

    /** Called from the layer-major CPU prefill loop. */
    public static void maybeStart(int layer, int totalLayers) {
        synchronized (LOCK) {
            if (!armed || future != null || weights == null) return;
            int target = Math.max(0, totalLayers - leadLayers);
            if (layer < target) return;
            startLocked(layer, totalLayers, false);
        }
    }

    private static void startLocked(int layer, int totalLayers, boolean fallback) {
        triggerLayer = layer;
        startedNanos = System.nanoTime();
        System.setProperty("kai.cuda.predecodeWarmup.late.triggerLayer", Integer.toString(layer));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREDECODE-WARMUP] async=BEGIN overlap=CPU_PREFILL_LATE triggerLayer=%d/%d leadLayers=%d fallback=%s%n",
                layer, totalLayers, leadLayers, fallback);
        KAILlamaForwardWeights w = weights;
        future = CompletableFuture.supplyAsync(() -> {
            try {
                return KAICudaQ4KRuntime.preDecodeWarmup(w);
            } finally {
                finishedNanos = System.nanoTime();
            }
        });
    }

    /**
     * V6.32.0 ordering barrier used only before the final prefill output
     * projection. It prevents the asynchronous warmup from touching the shared
     * output.weight workspace after resident logits have been produced. In the
     * normal late-warmup schedule this is already complete, so the wait is near zero.
     */
    public static void awaitBeforeFinalOutput() {
        CompletableFuture<Boolean> f;
        synchronized (LOCK) { f = future; }
        if (f != null) f.join();
    }

    public static JoinResult joinAfterPrefill(long promptNanos, int totalLayers) {
        CompletableFuture<Boolean> f;
        synchronized (LOCK) {
            if (!armed) return JoinResult.NONE;
            if (future == null) startLocked(Math.max(0, totalLayers - 1), totalLayers, true);
            f = future;
        }
        long joinStarted = System.nanoTime();
        boolean ready = f.join();
        long joined = System.nanoTime();
        long joinWait = joined - joinStarted;
        KAICudaQ4KRuntime.recordPreDecodeWarmupOverlap(promptNanos, joinWait);
        long finish = finishedNanos;
        double finishToDecodeMs = finish > 0L ? Math.max(0L, joinStarted - finish) / 1_000_000.0 : 0.0;
        System.setProperty("kai.cuda.predecodeWarmup.late.finishToDecodeMs",
                String.format(Locale.ROOT, "%.3f", finishToDecodeMs));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREDECODE-WARMUP] async=END ready=%s triggerLayer=%d warmup.ms=%.3f prefillOverlap.ms=%.3f joinWait.ms=%.3f hiddenPct=%.2f finishToDecode.ms=%.3f%n",
                ready, triggerLayer, KAICudaQ4KRuntime.preDecodeWarmupMillis(),
                KAICudaQ4KRuntime.preDecodeWarmupOverlapMillis(),
                KAICudaQ4KRuntime.preDecodeWarmupJoinWaitMillis(),
                KAICudaQ4KRuntime.preDecodeWarmupHiddenPct(), finishToDecodeMs);
        synchronized (LOCK) { armed = false; weights = null; }
        return new JoinResult(ready, triggerLayer, joinWait / 1_000_000.0, finishToDecodeMs);
    }

    public record JoinResult(boolean ready, int triggerLayer, double joinWaitMs, double finishToDecodeMs) {
        static final JoinResult NONE = new JoinResult(false, -1, 0.0, 0.0);
    }
}
