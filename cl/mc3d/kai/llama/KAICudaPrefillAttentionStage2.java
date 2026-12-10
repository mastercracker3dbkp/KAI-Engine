package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIStandaloneTestScope;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 experimental prompt-attention Stage-2.
 *
 * Q/K/V are still produced by the established batched projection path and
 * bias/QK RMSNorm stay CPU-authoritative.  RoPE + causal GQA execute through
 * the already-certified production CUDA attention runtime token-by-token,
 * keeping the exact CPU KV mirror authoritative for replay.  This deliberately
 * reuses the decode-certified path instead of introducing a second attention
 * implementation.
 */
public final class KAICudaPrefillAttentionStage2 {
    private static final AtomicLong TOKENS = new AtomicLong();
    private static final AtomicLong GPU_TOKENS = new AtomicLong();
    private static final AtomicLong CPU_FALLBACK_TOKENS = new AtomicLong();
    private static final AtomicLong GPU_NANOS = new AtomicLong();
    private static final AtomicLong MROPE_GPU_TOKENS = new AtomicLong();
    private static final AtomicLong MROPE_CPU_FALLBACK_TOKENS = new AtomicLong();
    private static final AtomicLong MROPE_BATCH_CALLS = new AtomicLong();
    private static final AtomicLong MROPE_BATCH_TOKENS = new AtomicLong();
    private static final AtomicLong MROPE_BATCH_FALLBACKS = new AtomicLong();
    private static final AtomicLong TEXT_BATCH_CALLS = new AtomicLong();
    private static final AtomicLong TEXT_BATCH_TOKENS = new AtomicLong();
    private static final AtomicLong TEXT_BATCH_FALLBACKS = new AtomicLong();

    private KAICudaPrefillAttentionStage2() { }

    /**
     * Legacy/text Stage-2 eligibility.  Keep the historical mixed Q2/Q3 plan
     * gate for the path that was certified by V6.32.0.
     */
    public static boolean enabled() {
        return textEnabled();
    }

    public static boolean textEnabled() {
        return baseEnabled()
                && (KAICudaMixedPrefillPlan.active() || specializedQ4Q6TextEnabled()
                    || KAICudaTextPrefillGate.mixedAllQ(
                            mixedAllQOptIn(),
                            KAICudaAttentionGqaRuntime.productionReady(),
                            Boolean.getBoolean("kai.cuda.production.mixedPlanCertified"),
                            System.getProperty("kai.cuda.production.planClass", "NONE")));
    }

    /** Task Builder may opt in locally without changing production defaults.
     * Runtime readiness and numerical certification remain mandatory. */
    private static boolean mixedAllQOptIn() {
        return Boolean.getBoolean("kai.cuda.prefill.textGqa.mixedAllQ.experimental")
                || KAIStandaloneTestScope.active();
    }

    /**
     * V6.39.0 DeepSeek/Q4_K+Q6_K text prefill gate.  The production attention
     * runtime is already numerically certified by the shared CUDA bootstrap;
     * the historical mixed-plan-only gate made the exact same standard-RoPE
     * causal GQA path unreachable for SPECIALIZED_Q4Q6_FAST_PATH models.
     */
    static boolean specializedQ4Q6TextEnabled() {
        if (!Boolean.parseBoolean(System.getProperty(
                "kai.cuda.prefill.textGqa.specializedQ4Q6.enabled", "true"))) return false;
        if (Boolean.getBoolean("kai.cuda.prefill.textGqa.specializedQ4Q6.disabled")) return false;
        if (!"SPECIALIZED_Q4Q6_FAST_PATH".equals(
                System.getProperty("kai.cuda.production.planClass", "NONE"))) return false;
        return Boolean.getBoolean("kai.cuda.production.enabled")
                && Boolean.getBoolean("kai.cuda.production.mixedPlanCertified");
    }

    /**
     * V6.32.0 Qwen3-VL IM-RoPE eligibility.  This MUST NOT depend on
     * KAICudaMixedPrefillPlan.active(): pure Q4/Q6 models deliberately report
     * mixedPlan.active=false while still owning a fully certified CUDA
     * production context.  The V6.32.0 dependency made this route unreachable.
     */
    public static boolean mropeEnabled() {
        if (!baseEnabled()) return false;
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.enabled", "true"))) return false;
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.disabled")) return false;
        // Once a numerical gate has completed, fail closed if it was not
        // selected.  Do not keep re-running a rejected candidate.
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.certified")
                && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.selected")) return false;
        return true;
    }

    /** V6.32.0 resident BatchN gate layered on the certified V6.32.0 route. */
    public static boolean mropeBatchEnabled() {
        if (!mropeEnabled()) return false;
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.batch.enabled", "true"))) return false;
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.disabled")) return false;
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.certified")
                && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.batch.selected")) return false;
        return true;
    }

    private static boolean baseEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.attentionStage2.enabled", "true"))
                && KAICudaAttentionGqaRuntime.productionReady();
    }

    /** Diagnose every constituent gate in a single, unambiguous log line. */
    public static String textGateDiagnostic() {
        return KAICudaTextPrefillGate.reason(
                Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.attentionStage2.enabled", "true")),
                Boolean.getBoolean("kai.cuda.attention.gqa.certified"),
                Boolean.getBoolean("kai.cuda.attention.pipeline.shadow.certified"),
                Boolean.getBoolean("kai.cuda.kv.storage.shadow.certified"),
                Boolean.getBoolean("kai.cuda.production.enabled"),
                Boolean.getBoolean("kai.cuda.attention.gqa.disabled"),
                KAICudaMixedPrefillPlan.active(),
                Boolean.getBoolean("kai.cuda.production.mixedPlanCertified"),
                mixedAllQOptIn(),
                System.getProperty("kai.cuda.production.planClass", "NONE"));
    }

    private static String dispatchReason() {
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.attentionStage2.enabled", "true")))
            return "STAGE2_DISABLED";
        if (!KAICudaAttentionGqaRuntime.productionReady()) return "CUDA_PRODUCTION_NOT_READY";
        if (!Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.mropeGqa.enabled", "true")))
            return "MROPE_DISABLED";
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.disabled")) return "MROPE_RUNTIME_DISABLED";
        if (Boolean.getBoolean("kai.cuda.prefill.mropeGqa.certified")
                && !Boolean.getBoolean("kai.cuda.prefill.mropeGqa.selected")) return "MROPE_CERTIFIED_NOT_SELECTED";
        if (mropeEnabled()) return "MROPE_Q4Q6_PRODUCTION_READY";
        if (specializedQ4Q6TextEnabled()) return "TEXT_Q4Q6_PRODUCTION_READY";
        if (textEnabled()) return "TEXT_MIXED_PLAN_READY";
        if (!KAICudaMixedPrefillPlan.active()) return "LEGACY_MIXED_PLAN_INACTIVE";
        return "NOT_ELIGIBLE";
    }

    /**
     * q/k/v must already contain projection output plus bias/QK head RMSNorm,
     * but not RoPE.  On success k is replaced by the exact GPU-RoPE value, just
     * like the productive decode path, so the caller can append it to the CPU
     * checkpoint mirror.
     */
    public static boolean executeToken(float[] q, float[] k, float[] v, float[] attention,
            int position, KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cache) {
        TOKENS.incrementAndGet();
        if (!enabled()) {
            CPU_FALLBACK_TOKENS.incrementAndGet();
            publish();
            return false;
        }
        long started = System.nanoTime();
        boolean ok = KAICudaAttentionGqaRuntime.execute(q, k, v, attention, position, w, cache);
        long elapsed = System.nanoTime() - started;
        if (ok) {
            GPU_TOKENS.incrementAndGet();
            GPU_NANOS.addAndGet(elapsed);
        } else {
            CPU_FALLBACK_TOKENS.incrementAndGet();
        }
        publish();
        return ok;
    }

    public static boolean executeMropeToken(float[] q, float[] k, float[] v, float[] attention,
            int position, int[] mropePosition, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cache) {
        TOKENS.incrementAndGet();
        if (!mropeEnabled()) {
            CPU_FALLBACK_TOKENS.incrementAndGet();
            MROPE_CPU_FALLBACK_TOKENS.incrementAndGet();
            publish();
            return false;
        }
        long started = System.nanoTime();
        boolean ok = KAICudaAttentionGqaRuntime.executeMropePrefill(
                q, k, v, attention, position, mropePosition, mropeSections, w, cache);
        long elapsed = System.nanoTime() - started;
        if (ok) {
            GPU_TOKENS.incrementAndGet();
            MROPE_GPU_TOKENS.incrementAndGet();
            GPU_NANOS.addAndGet(elapsed);
        } else {
            CPU_FALLBACK_TOKENS.incrementAndGet();
            MROPE_CPU_FALLBACK_TOKENS.incrementAndGet();
        }
        publish();
        return ok;
    }

    /** Standard/NeoX text prefill: one host upload and GPU microbatches. */
    public static boolean textBatchEnabled() {
        return textEnabled()
                && Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.textGqa.batch.enabled", "false"))
                && !Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.disabled")
                && (!Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.certified")
                    || Boolean.getBoolean("kai.cuda.prefill.textGqa.batch.selected"));
    }

    public static boolean executeTextBatchHost(
            float[][] q, float[][] k, float[][] v, float[][] attention,
            int startPosition, KAILlamaTransformerBlockWeights w,
            KAILlamaBlockKVCache cache) {
        TEXT_BATCH_CALLS.incrementAndGet();
        if (!textBatchEnabled()) {
            TEXT_BATCH_FALLBACKS.incrementAndGet();
            publish();
            return false;
        }
        long started = System.nanoTime();
        boolean selected = KAICudaAttentionGqaRuntime.executeTextPrefillBatchHost(
                q, k, v, attention, startPosition, w, cache);
        if (selected) {
            TOKENS.addAndGet(q.length);
            GPU_TOKENS.addAndGet(q.length);
            TEXT_BATCH_TOKENS.addAndGet(q.length);
            GPU_NANOS.addAndGet(System.nanoTime()-started);
        } else TEXT_BATCH_FALLBACKS.incrementAndGet();
        publish();
        return selected;
    }

    public static boolean executeMropeBatchResident(
            KAICudaQ4KRuntime.ResidentPrefillQkv resident, float[][] attention,
            int startPosition, int[][] mropePositions, int[] mropeSections,
            KAILlamaTransformerBlockWeights w, KAILlamaBlockKVCache cache) {
        if (resident == null) return false;
        MROPE_BATCH_CALLS.incrementAndGet();
        if (!mropeBatchEnabled()) { MROPE_BATCH_FALLBACKS.incrementAndGet(); publish(); return false; }
        long started=System.nanoTime();
        boolean ok=KAICudaAttentionGqaRuntime.executeMropePrefillBatchResident(
                resident,attention,startPosition,mropePositions,mropeSections,w,cache);
        long elapsed=System.nanoTime()-started;
        if(ok){
            long n=resident.batch; TOKENS.addAndGet(n); GPU_TOKENS.addAndGet(n); MROPE_GPU_TOKENS.addAndGet(n);
            MROPE_BATCH_TOKENS.addAndGet(n); GPU_NANOS.addAndGet(elapsed);
        }else MROPE_BATCH_FALLBACKS.incrementAndGet();
        publish(); return ok;
    }

    public static boolean executeMropeBatchHost(
            float[][] q,float[][] k,float[][] v,float[][] attention,
            int startPosition,int[][] mropePositions,int[] mropeSections,
            KAILlamaTransformerBlockWeights w,KAILlamaBlockKVCache cache){
        MROPE_BATCH_CALLS.incrementAndGet();
        if(!mropeBatchEnabled()){MROPE_BATCH_FALLBACKS.incrementAndGet();publish();return false;}
        long started=System.nanoTime();
        boolean ok=KAICudaAttentionGqaRuntime.executeMropePrefillBatchHost(
                q,k,v,attention,startPosition,mropePositions,mropeSections,w,cache);
        long elapsed=System.nanoTime()-started;
        if(ok){long n=q.length;TOKENS.addAndGet(n);GPU_TOKENS.addAndGet(n);MROPE_GPU_TOKENS.addAndGet(n);MROPE_BATCH_TOKENS.addAndGet(n);GPU_NANOS.addAndGet(elapsed);}
        else MROPE_BATCH_FALLBACKS.incrementAndGet();
        publish();return ok;
    }

    public static void reset() {
        TOKENS.set(0L);
        GPU_TOKENS.set(0L);
        CPU_FALLBACK_TOKENS.set(0L);
        GPU_NANOS.set(0L);
        MROPE_GPU_TOKENS.set(0L);
        MROPE_CPU_FALLBACK_TOKENS.set(0L);
        MROPE_BATCH_CALLS.set(0L);
        MROPE_BATCH_TOKENS.set(0L);
        MROPE_BATCH_FALLBACKS.set(0L);
        TEXT_BATCH_CALLS.set(0L);
        TEXT_BATCH_TOKENS.set(0L);
        TEXT_BATCH_FALLBACKS.set(0L);
        publish();
    }

    public static void publish() {
        System.setProperty("kai.cuda.prefill.attentionStage2.ready", "true");
        System.setProperty("kai.cuda.prefill.attentionStage2.active", Boolean.toString(textEnabled() || mropeEnabled()));
        System.setProperty("kai.cuda.prefill.attentionStage2.textActive", Boolean.toString(textEnabled()));
        System.setProperty("kai.cuda.prefill.attentionStage2.textQ4Q6Active",
                Boolean.toString(specializedQ4Q6TextEnabled()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeActive", Boolean.toString(mropeEnabled()));
        System.setProperty("kai.cuda.prefill.attentionStage2.legacyMixedPlanActive", Boolean.toString(KAICudaMixedPrefillPlan.active()));
        System.setProperty("kai.cuda.prefill.attentionStage2.productionReady", Boolean.toString(KAICudaAttentionGqaRuntime.productionReady()));
        System.setProperty("kai.cuda.prefill.attentionStage2.dispatchReason", dispatchReason());
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeCertified", System.getProperty("kai.cuda.prefill.mropeGqa.certified", "false"));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeSelected", System.getProperty("kai.cuda.prefill.mropeGqa.selected", "false"));
        System.setProperty("kai.cuda.prefill.attentionStage2.tokens", Long.toString(TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.gpuTokens", Long.toString(GPU_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.cpuFallbackTokens", Long.toString(CPU_FALLBACK_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.gpu.ms",
                String.format(Locale.ROOT, "%.6f", GPU_NANOS.get() / 1_000_000.0));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeGpuTokens", Long.toString(MROPE_GPU_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeCpuFallbackTokens", Long.toString(MROPE_CPU_FALLBACK_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeBatchActive", Boolean.toString(mropeBatchEnabled()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeBatchCalls", Long.toString(MROPE_BATCH_CALLS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeBatchTokens", Long.toString(MROPE_BATCH_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.mropeBatchFallbacks", Long.toString(MROPE_BATCH_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.textBatchCalls", Long.toString(TEXT_BATCH_CALLS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.textBatchTokens", Long.toString(TEXT_BATCH_TOKENS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.textBatchFallbacks", Long.toString(TEXT_BATCH_FALLBACKS.get()));
        System.setProperty("kai.cuda.prefill.attentionStage2.authority",
                "SPLIT_TEXT_PLUS_Q4Q6_IMROPE_RESIDENT_BATCH_ATTNO_DEVICE_HANDOFF_V6.32.0");
    }
}
