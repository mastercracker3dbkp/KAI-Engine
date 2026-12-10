package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaEventTimer;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 physical fence autotuner. After one certification/warm-up token it
 * uses a short-window schedule that gives both batch14 and batch28 two samples
 * within the usual seven ranked tokens while retaining two batch4 baselines.
 * Production output remains authoritative; candidate timing is observation-only
 * V6.32.0 keeps numerical/fail-closed authority and uses a longer physical
 * evidence gate: >=32 samples for baseline and winner, >=0.5% wall speedup,
 * and <=25% CV. The lower gain threshold reflects the measured cost of
 * redundant fences while the larger sample floor prevents early noisy promotion.
 */
public final class KAICudaFenceAutotuner {
    private static final int[] CANDIDATES = KAICudaExecutionPolicy.fenceAutotuneCandidates();
    // Seven ranked tokens after first-use validation: 4x2, 14x2, 28x2, 8x1.
    // An eighth ranked token completes the second batch8 sample on longer runs.
    private static final int[] SHORT_WINDOW_ORDER = {4,8,14,28,4,28,14,8};
    private static final AtomicLong OBSERVED_FENCES = new AtomicLong();
    private static final AtomicLong OBSERVED_NANOS = new AtomicLong();
    private static final AtomicLong SEQUENCE = new AtomicLong();
    private static final AtomicLong ABORTS = new AtomicLong();
    // V6.32.0 same-run promotion. Stable V6.32.0 remains unchanged; this
    // development build freezes on a candidate only after the existing strict
    // numerical/performance gate has enough physical samples.
    private static volatile int RUNTIME_PROMOTED_BATCH = 0;
    private static final Stats[] STATS = new Stats[CANDIDATES.length];
    private static final ThreadLocal<TokenTrial> ACTIVE = new ThreadLocal<>();
    static { for (int i=0;i<STATS.length;i++) STATS[i]=new Stats(CANDIDATES[i]); }
    private KAICudaFenceAutotuner() { }

    public static final class TokenTrial {
        private final int position, batch, candidateIndex;
        private final boolean measured;
        private final long startedNanos;
        private PhoenixCudaEventTimer gpuTimer;
        private long fenceCalls, fenceNanos;
        private boolean closed;
        TokenTrial(int position, int batch, int candidateIndex, boolean measured) {
            this.position=position; this.batch=batch; this.candidateIndex=candidateIndex; this.measured=measured;
            this.startedNanos=System.nanoTime();
            if (measured && KAICudaExecutionPolicy.cudaEventTimingEnabled()) {
                try { gpuTimer = KAICudaQ4KRuntime.newFenceAutotuneEventTimer(); if (gpuTimer != null) gpuTimer.recordStart(); }
                catch (Throwable ignored) { gpuTimer = null; }
            }
        }
        public int batch() { return batch; }
        public boolean measured() { return measured; }
    }

    private static final class Stats {
        final int batch;
        long samples, wallNanos, wallSqMicros, gpuMicros, gpuSamples, fences, fenceNanos;
        Stats(int batch){this.batch=batch;}
        synchronized void add(long wallNs, double gpuMs, long fc, long fn) {
            samples++; wallNanos += Math.max(0L, wallNs);
            long us=Math.max(0L, wallNs/1000L); wallSqMicros += us*us;
            if (Double.isFinite(gpuMs) && gpuMs>=0) { gpuSamples++; gpuMicros += Math.round(gpuMs*1000.0); }
            fences += fc; fenceNanos += fn;
        }
        synchronized long samples(){return samples;}
        synchronized double avgMs(){return samples==0?Double.NaN:(wallNanos/1_000_000.0)/samples;}
        synchronized double gpuAvgMs(){return gpuSamples==0?Double.NaN:(gpuMicros/1000.0)/gpuSamples;}
        synchronized double cvPct(){
            if(samples<2)return Double.NaN;
            double meanUs=(wallNanos/1000.0)/samples;
            if(meanUs<=0)return Double.NaN;
            double meanSq=(double)wallSqMicros/samples;
            double var=Math.max(0.0,meanSq-meanUs*meanUs);
            return Math.sqrt(var)/meanUs*100.0;
        }
        synchronized double fenceMs(){return fenceNanos/1_000_000.0;}
        synchronized long fences(){return fences;}
        synchronized void reset(){samples=wallNanos=wallSqMicros=gpuMicros=gpuSamples=fences=fenceNanos=0;}
    }

    public static String candidates() { return Arrays.toString(CANDIDATES); }
    public static String authority() { return profileActive()?"EXACT_GPU_MODEL_DRIVER_PROFILE_FIXED_V6.32.0":"PHYSICAL_SHORT_WINDOW_28_COMPLETE_DIAGNOSTIC_PROMOTION_GATED_V6.32.0"; }
    public static String samplingOrder() { return Arrays.toString(SHORT_WINDOW_ORDER); }
    public static boolean executionRequested() { return KAICudaExecutionPolicy.fenceAutotunerExecutionEnabled() && !profileActive(); }
    public static int productionBatch() {
        if(profileActive()){
            int b=Integer.getInteger("kai.cuda.fence.profile.batch",KAICudaExecutionPolicy.layerFenceBatchSize());
            if(b==4||b==8||b==14||b==28)return b;
        }
        int promoted = RUNTIME_PROMOTED_BATCH;
        if (promoted==4||promoted==8||promoted==14||promoted==28) return promoted;
        return KAICudaExecutionPolicy.layerFenceBatchSize();
    }
    public static boolean profileActive(){return Boolean.getBoolean("kai.cuda.fence.profile.active");}
    public static int configuredBatch(){return KAICudaExecutionPolicy.layerFenceBatchSize();}
    public static String effectiveSource(){return profileActive()?"GPU_MODEL_PROFILE":(RUNTIME_PROMOTED_BATCH!=0?"AUTOTUNER_PROMOTED_RUNTIME_V6.32.0":(executionRequested()?"AUTOTUNER_CURRENT":"CONFIGURED_BASELINE"));}
    public static long promotionMinSamples(){ return Math.max(2L, Long.getLong("kai.cuda.fence.autotuner.promotionMinSamples", 32L)); }
    public static double promotionMinGainPct(){ return Math.max(0.0, Double.parseDouble(System.getProperty("kai.cuda.fence.autotuner.promotionMinGainPct", "0.5"))); }
    public static double promotionMaxCvPct(){ return Math.max(0.0, Double.parseDouble(System.getProperty("kai.cuda.fence.autotuner.promotionMaxCvPct", "25.0"))); }

    /** First certification token stays at production batch and is not ranked. */
    static TokenTrial beginToken(int position) {
        boolean certified = Boolean.getBoolean("kai.cuda.layerHandoff.endToEndCertified")
                && Boolean.getBoolean("kai.cuda.attentionOutput.resident.certified")
                && Boolean.getBoolean("kai.cuda.postAttentionFfn.resident.certified");
        if (!executionRequested() || !certified || RUNTIME_PROMOTED_BATCH != 0) {
            TokenTrial t=new TokenTrial(position, productionBatch(), -1, false); ACTIVE.set(t); return t;
        }
        long seq=SEQUENCE.getAndIncrement();
        int batch=SHORT_WINDOW_ORDER[(int)(seq % SHORT_WINDOW_ORDER.length)];
        int idx=indexOfCandidate(batch);
        TokenTrial t=new TokenTrial(position,batch,idx,true);
        ACTIVE.set(t);
        return t;
    }

    static void finishToken(TokenTrial t, long decoderWallNanos) {
        if (t==null || t.closed) return;
        t.closed=true;
        double gpuMs=Double.NaN;
        if (t.gpuTimer!=null) {
            try { t.gpuTimer.recordStop(); gpuMs=t.gpuTimer.synchronizeAndElapsedMillis(); }
            catch(Throwable ignored) { gpuMs=Double.NaN; }
            finally { try { t.gpuTimer.close(); } catch(Throwable ignored){} }
        }
        if (t.measured && t.candidateIndex>=0) {
            STATS[t.candidateIndex].add(decoderWallNanos,gpuMs,t.fenceCalls,t.fenceNanos);
            if (RUNTIME_PROMOTED_BATCH == 0 && promotionReady()) {
                int winner = recommendedBatch();
                if (winner != 4) {
                    RUNTIME_PROMOTED_BATCH = winner;
                    System.out.printf(Locale.ROOT,
                            "[KAI-CUDA-FENCE-AUTOTUNE] promotion=APPLY batch=%d speedup=%.3f%% ranking=%s authority=RUNTIME_GATED_HIGH_SAMPLE_V6.32.0%n",
                            winner, recommendedSpeedupPct(), ranking());
                }
            }
        }
        ACTIVE.remove(); publish();
    }

    static void abortToken(TokenTrial t) {
        if (t==null || t.closed) return;
        t.closed=true; ABORTS.incrementAndGet();
        if(t.gpuTimer!=null) try{t.gpuTimer.close();}catch(Throwable ignored){}
        ACTIVE.remove(); publish();
    }

    static void observeProductionFence(long nanos) {
        OBSERVED_FENCES.incrementAndGet(); OBSERVED_NANOS.addAndGet(Math.max(0L,nanos));
        TokenTrial t=ACTIVE.get(); if(t!=null){t.fenceCalls++;t.fenceNanos+=Math.max(0L,nanos);}
    }

    public static long observedFences(){return OBSERVED_FENCES.get();}
    public static double observedFenceMillis(){return OBSERVED_NANOS.get()/1_000_000.0;}
    public static long aborts(){return ABORTS.get();}
    public static long sampleCount(int batch){Stats s=stats(batch);return s==null?0:s.samples();}
    public static double averageMillis(int batch){Stats s=stats(batch);return s==null?Double.NaN:s.avgMs();}
    public static double gpuAverageMillis(int batch){Stats s=stats(batch);return s==null?Double.NaN:s.gpuAvgMs();}
    public static double cvPct(int batch){Stats s=stats(batch);return s==null?Double.NaN:s.cvPct();}
    public static long candidateFenceCount(int batch){Stats s=stats(batch);return s==null?0:s.fences();}
    public static double candidateFenceMillis(int batch){Stats s=stats(batch);return s==null?Double.NaN:s.fenceMs();}

    public static int recommendedBatch() {
        if(profileActive()) return productionBatch();
        int best=productionBatch(); double bestMs=Double.POSITIVE_INFINITY;
        for(Stats s:STATS){double ms=s.avgMs(); if(s.samples()>0 && Double.isFinite(ms) && ms<bestMs){bestMs=ms;best=s.batch;}}
        return best;
    }
    public static double recommendedSpeedupPct() {
        Stats base=stats(4), best=stats(recommendedBatch());
        if(base==null||best==null||base.samples()==0||best.samples()==0)return 0.0;
        double b=base.avgMs(), w=best.avgMs(); if(!Double.isFinite(b)||!Double.isFinite(w)||b<=0)return 0.0;
        return (b-w)/b*100.0;
    }
    public static boolean promotionReady() {
        if(profileActive()) return true;
        Stats base=stats(4), best=stats(recommendedBatch());
        long minSamples=promotionMinSamples();
        if(best==null||base==null||best.batch==4||base.samples()<minSamples||best.samples()<minSamples||ABORTS.get()!=0)return false;
        double cv=best.cvPct();
        return recommendedSpeedupPct()>=promotionMinGainPct() && Double.isFinite(cv) && cv<=promotionMaxCvPct();
    }
    public static String ranking() {
        StringBuilder b=new StringBuilder();
        for(int i=0;i<CANDIDATES.length;i++){
            if(i>0)b.append(';'); Stats s=STATS[i];
            b.append(s.batch).append(':').append(s.samples()).append('@')
             .append(fmt(s.avgMs())).append("ms,gpu=").append(fmt(s.gpuAvgMs())).append("ms,cv=")
             .append(fmt(s.cvPct())).append("%,fences=").append(s.fences());
        }
        return b.toString();
    }
    private static int indexOfCandidate(int batch){for(int i=0;i<CANDIDATES.length;i++)if(CANDIDATES[i]==batch)return i;return -1;}
    private static Stats stats(int batch){for(Stats s:STATS)if(s.batch==batch)return s;return null;}
    private static String fmt(double v){return Double.isFinite(v)?String.format(Locale.ROOT,"%.3f",v):"NA";}

    static void publish(){
        System.setProperty("kai.cuda.fence.autotuner.ranking",ranking());
        System.setProperty("kai.cuda.fence.autotuner.profileActive",Boolean.toString(profileActive()));
        System.setProperty("kai.cuda.fence.autotuner.productionBatch",Integer.toString(productionBatch()));
        System.setProperty("kai.cuda.layerHandoff.fenceBatchConfigured",Integer.toString(configuredBatch()));
        System.setProperty("kai.cuda.layerHandoff.fenceBatchEffective",Integer.toString(productionBatch()));
        System.setProperty("kai.cuda.layerHandoff.fenceBatchSource",effectiveSource());
        System.setProperty("kai.cuda.fence.autotuner.samplingOrder",samplingOrder());
        System.setProperty("kai.cuda.fence.autotuner.recommendedBatch",Integer.toString(recommendedBatch()));
        System.setProperty("kai.cuda.fence.autotuner.recommendedSpeedupPct",String.format(Locale.ROOT,"%.3f",recommendedSpeedupPct()));
        System.setProperty("kai.cuda.fence.autotuner.promotionReady",Boolean.toString(promotionReady()));
        System.setProperty("kai.cuda.fence.autotuner.promotionMinSamples",Long.toString(promotionMinSamples()));
        System.setProperty("kai.cuda.fence.autotuner.promotionMinGainPct",String.format(Locale.ROOT,"%.3f",promotionMinGainPct()));
        System.setProperty("kai.cuda.fence.autotuner.promotionMaxCvPct",String.format(Locale.ROOT,"%.3f",promotionMaxCvPct()));
        System.setProperty("kai.cuda.fence.autotuner.runtimePromotedBatch",Integer.toString(RUNTIME_PROMOTED_BATCH));
        System.setProperty("kai.cuda.fence.autotuner.aborts",Long.toString(aborts()));
        for(int c:CANDIDATES){
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".samples",Long.toString(sampleCount(c)));
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".wallMs",fmt(averageMillis(c)));
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".gpuMs",fmt(gpuAverageMillis(c)));
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".cvPct",fmt(cvPct(c)));
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".fences",Long.toString(candidateFenceCount(c)));
            System.setProperty("kai.cuda.fence.autotuner.batch"+c+".fenceMs",fmt(candidateFenceMillis(c)));
        }
    }

    public static void reset(){
        OBSERVED_FENCES.set(0);OBSERVED_NANOS.set(0);SEQUENCE.set(0);ABORTS.set(0);RUNTIME_PROMOTED_BATCH=0;
        for(Stats s:STATS)s.reset(); ACTIVE.remove(); publish();
    }
}
