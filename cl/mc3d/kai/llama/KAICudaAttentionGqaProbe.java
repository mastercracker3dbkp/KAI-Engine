package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 multi-context Attention selector.
 *
 * The probe still measures the isolated CPU/GPU crossover, but production may
 * keep GPU Attention below that local crossover while the certified resident
 * QKV -> Attention -> O -> FFN chain is available.  A small isolated CPU win is
 * not allowed to destroy residency; CPU must exceed a configurable hysteresis
 * margin before it can become the optimization route.  CPU failure fallback is
 * unchanged and remains authoritative on CUDA faults/numerical rejection.
 */
public final class KAICudaAttentionGqaProbe {
    private KAICudaAttentionGqaProbe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null || !Boolean.getBoolean("kai.cuda.attention.pipeline.shadow.certified")
                || !Boolean.getBoolean("kai.cuda.kv.storage.shadow.certified")) {
            System.out.println("[KAI-CUDA-ATTENTION-GQA] RESULT=SKIP reason=shadow-prerequisite");
            return false;
        }
        KAICudaLegacyAttentionDiagnosticGate.Decision architecture =
                KAICudaLegacyAttentionDiagnosticGate.inspect(model);
        if (!architecture.supported()) {
            System.out.println("[KAI-CUDA-ATTENTION-GQA] RESULT=SKIP reason=" + architecture.reason()
                    + " authority=NONE production=false");
            return false;
        }
        KAILlamaArchitectureConfig cfg = KAILlamaArchitectureConfig.fromModel(model);
        int qHeads=cfg.headCount(), kvHeads=cfg.kvHeadCount(), dim=cfg.headDim(), ropeDims=cfg.ropeDims();
        boolean neox="qwen2".equalsIgnoreCase(cfg.architecture()) || "qwen3".equalsIgnoreCase(cfg.architecture());
        int[] tokenCounts=parseTokenCounts(System.getProperty("kai.cuda.attention.gqa.crossoverTokens","8,16,32,64,128,256"), cfg.contextTrain());
        double minGainPct=Math.max(0,Double.parseDouble(System.getProperty("kai.cuda.attention.gqa.minImprovementPct","3.0")));
        boolean residencyAware=Boolean.parseBoolean(System.getProperty("kai.cuda.attention.gqa.residencyAware","true"));
        double breakResidenceMinCpuAdvantagePct=Math.max(0,Double.parseDouble(
                System.getProperty("kai.cuda.attention.gqa.breakResidenceMinCpuAdvantagePct","20.0")));
        int iterations=Math.max(3,Integer.getInteger("kai.cuda.attention.gqa.probe.iterations",5));
        List<Result> results=new ArrayList<>();
        boolean allNumerical=true;
        try(PhoenixCudaF32Primitives gpu=PhoenixCudaF32Primitives.open()) {
            for(int tokens:tokenCounts) {
                Result r=benchmark(gpu,cfg,qHeads,kvHeads,dim,ropeDims,neox,tokens,iterations,minGainPct);
                results.add(r);
                allNumerical &= r.numerical;
                System.out.printf(Locale.ROOT,
                        "[KAI-CUDA-ATTENTION-CROSSOVER] tokens=%d cpuMs=%.6f gpuE2eMs=%.6f speedup=%.3fx minGainPct=%.2f numerical=%s performance=%s outMaxAbs=%.9g kMaxAbs=%.9g RESULT=%s%n",
                        r.tokens,r.cpuMs,r.gpuMs,r.speedup,minGainPct,r.numerical,r.performance,r.outMaxAbs,r.kMaxAbs,
                        r.numerical?(r.performance?"GPU_WIN":"CPU_WIN"):"NUMERICAL_REJECT");
            }
            int localMinGpuTokens=findStableCrossover(results);
            // Safety: residency-aware promotion is allowed only when the GPU has
            // also demonstrated a genuine isolated win at some stable crossover.
            boolean certified=allNumerical && localMinGpuTokens>0;
            int residentMinGpuTokens=certified
                    ? findStableResidentCrossover(results,breakResidenceMinCpuAdvantagePct)
                    : 0;
            if (residentMinGpuTokens<=0) residentMinGpuTokens=localMinGpuTokens;
            int effectiveMinGpuTokens=residencyAware?residentMinGpuTokens:localMinGpuTokens;
            Result authority=resultForThreshold(results,localMinGpuTokens);
            Result representative=authority!=null?authority:results.get(results.size()-1);
            System.setProperty("kai.cuda.attention.gqa.certified",Boolean.toString(certified));
            System.setProperty("kai.cuda.attention.gqa.residencyAware",Boolean.toString(residencyAware));
            System.setProperty("kai.cuda.attention.gqa.breakResidenceMinCpuAdvantagePct",fmt(breakResidenceMinCpuAdvantagePct));
            System.setProperty("kai.cuda.attention.gqa.localMinGpuTokens",Integer.toString(certified?localMinGpuTokens:Integer.MAX_VALUE));
            System.setProperty("kai.cuda.attention.gqa.residentMinGpuTokens",Integer.toString(certified?residentMinGpuTokens:Integer.MAX_VALUE));
            // Preserve the historical property as the effective threshold for
            // old diagnostics/callers. Runtime can dynamically fall back to the
            // local threshold if the resident chain is disabled.
            System.setProperty("kai.cuda.attention.gqa.minGpuTokens",Integer.toString(certified?effectiveMinGpuTokens:Integer.MAX_VALUE));
            System.setProperty("kai.cuda.attention.gqa.crossoverProfile",profile(results));
            System.setProperty("kai.cuda.attention.gqa.residentProfile",residentProfile(results,breakResidenceMinCpuAdvantagePct));
            System.setProperty("kai.cuda.attention.gqa.probeMs",fmt(representative.gpuMs));
            System.setProperty("kai.cuda.attention.gqa.cpuMs",fmt(representative.cpuMs));
            System.setProperty("kai.cuda.attention.gqa.speedup",fmt(representative.speedup));
            System.setProperty("kai.cuda.attention.gqa.maxAbs",fmt(representative.outMaxAbs));
            System.setProperty("kai.cuda.attention.gqa.maxRel",fmt(representative.outMaxRel));
            System.setProperty("kai.cuda.attention.gqa.kMaxAbs",fmt(representative.kMaxAbs));
            System.setProperty("kai.cuda.attention.gqa.qHeads",Integer.toString(qHeads));
            System.setProperty("kai.cuda.attention.gqa.kvHeads",Integer.toString(kvHeads));
            System.setProperty("kai.cuda.attention.gqa.headDim",Integer.toString(dim));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-ATTENTION-GQA] qHeads=%d kvHeads=%d dim=%d ropeDims=%d neox=%s tested=%s residentProfile=%s stableWinsRequired=2 localMinGpuTokens=%s residentMinGpuTokens=%s effectiveMinGpuTokens=%s breakResidenceCpuAdvantagePct=%.2f allNumerical=%s RESULT=%s authority=%s%n",
                    qHeads,kvHeads,dim,ropeDims,neox,profile(results),residentProfile(results,breakResidenceMinCpuAdvantagePct),
                    certified?Integer.toString(localMinGpuTokens):"NONE",
                    certified?Integer.toString(residentMinGpuTokens):"NONE",
                    certified?Integer.toString(effectiveMinGpuTokens):"NONE",
                    breakResidenceMinCpuAdvantagePct,allNumerical,
                    certified?"PASS":"REJECT",certified?(residencyAware?"RESIDENCY_AWARE_STICKY_GPU":"HYBRID_CONTEXT_CROSSOVER"):"CPU_ATTENTION_FALLBACK");
            return certified;
        } catch(Throwable failure){clear();System.out.println("[KAI-CUDA-ATTENTION-GQA] RESULT=UNAVAILABLE reason="+rootMessage(failure));return false;}
    }

    private static Result benchmark(PhoenixCudaF32Primitives gpu,KAILlamaArchitectureConfig cfg,
            int qHeads,int kvHeads,int dim,int ropeDims,boolean neox,int tokens,int iterations,double minGainPct) {
        int position=tokens-1, capacity=Math.max(16,tokens);
        Random rnd=new Random(0x622620A7L + tokens*131L);
        float[] q=random(rnd,qHeads*dim), k=random(rnd,kvHeads*dim), v=random(rnd,kvHeads*dim);
        float[] qCpu=q.clone(), kCpu=k.clone();
        KAIDecodeWorkspace.ropeByHeadInPlace(qCpu,qHeads,dim,ropeDims,position,cfg.ropeFreqBase(),neox);
        KAIDecodeWorkspace.ropeByHeadInPlace(kCpu,kvHeads,dim,ropeDims,position,cfg.ropeFreqBase(),neox);
        int cacheElems=kvHeads*capacity*dim;
        float[] kh=new float[cacheElems], vh=new float[cacheElems];
        for(int h=0;h<kvHeads;h++){
            for(int t=0;t<position;t++){
                int base=(h*capacity+t)*dim;
                for(int d=0;d<dim;d++){kh[base+d]=(rnd.nextFloat()-0.5f)*2f;vh[base+d]=(rnd.nextFloat()-0.5f)*2f;}
            }
            int base=(h*capacity+position)*dim;
            System.arraycopy(kCpu,h*dim,kh,base,dim);
            System.arraycopy(v,h*dim,vh,base,dim);
        }
        float[] cpuOut=new float[qHeads*dim];
        cpuGqa(qCpu,kh,vh,cpuOut,tokens,capacity,qHeads,kvHeads,dim);
        float[][] trig=ropeTable(position,ropeDims,cfg.ropeFreqBase());
        try(PhoenixCudaF32Primitives.Buffer dq=gpu.upload(q);
            PhoenixCudaF32Primitives.Buffer dk=gpu.upload(k);
            PhoenixCudaF32Primitives.Buffer dv=gpu.upload(v);
            PhoenixCudaF32Primitives.Buffer dc=gpu.upload(trig[0]);
            PhoenixCudaF32Primitives.Buffer ds=gpu.upload(trig[1]);
            PhoenixCudaF32Primitives.Buffer dkh=gpu.upload(priorOnly(kh,kvHeads,capacity,dim,position));
            PhoenixCudaF32Primitives.Buffer dvh=gpu.upload(priorOnly(vh,kvHeads,capacity,dim,position));
            PhoenixCudaF32Primitives.Buffer scores=gpu.allocateFloats(qHeads*capacity);
            PhoenixCudaF32Primitives.Buffer prob=gpu.allocateFloats(qHeads*capacity);
            PhoenixCudaF32Primitives.Buffer out=gpu.allocateFloats(qHeads*dim)) {
            gpu.attentionGqaPipeline(dq,dk,dv,dc,ds,dkh,dvh,scores,prob,out,position,capacity,qHeads,kvHeads,dim,ropeDims,neox);
            float[] got=gpu.download(out,qHeads*dim);
            float[] kRot=gpu.download(dk,kvHeads*dim);
            Error eo=compare(cpuOut,got), ek=compare(kCpu,kRot);
            boolean numerical=(eo.maxAbs<=3e-4||eo.maxRel<=3e-3)&&(ek.maxAbs<=2e-5||ek.maxRel<=2e-4);
            long gpuNanos=0,cpuNanos=0;
            float[] gpuSink=null;
            for(int i=0;i<iterations;i++){
                long started=System.nanoTime();
                gpu.copyFrom(q,dq); gpu.copyFrom(k,dk); gpu.copyFrom(v,dv); gpu.copyFrom(trig[0],dc); gpu.copyFrom(trig[1],ds);
                gpu.attentionGqaPipeline(dq,dk,dv,dc,ds,dkh,dvh,scores,prob,out,position,capacity,qHeads,kvHeads,dim,ropeDims,neox);
                gpuSink=gpu.download(out,qHeads*dim); gpu.download(dk,kvHeads*dim);
                gpuNanos+=System.nanoTime()-started;

                float[] cq=q.clone(),ck=k.clone(),co=new float[qHeads*dim];
                started=System.nanoTime();
                KAIDecodeWorkspace.ropeByHeadInPlace(cq,qHeads,dim,ropeDims,position,cfg.ropeFreqBase(),neox);
                KAIDecodeWorkspace.ropeByHeadInPlace(ck,kvHeads,dim,ropeDims,position,cfg.ropeFreqBase(),neox);
                float[] ckh=kh.clone();
                for(int h=0;h<kvHeads;h++)System.arraycopy(ck,h*dim,ckh,(h*capacity+position)*dim,dim);
                cpuGqa(cq,ckh,vh,co,tokens,capacity,qHeads,kvHeads,dim);
                cpuNanos+=System.nanoTime()-started;
            }
            if(gpuSink==null)throw new IllegalStateException("GQA timing sink unavailable");
            double gpuMs=gpuNanos/1e6/iterations, cpuMs=cpuNanos/1e6/iterations;
            double speedup=cpuMs/Math.max(1e-9,gpuMs);
            boolean performance=speedup>=1.0+minGainPct/100.0;
            return new Result(tokens,cpuMs,gpuMs,speedup,numerical,performance,eo.maxAbs,eo.maxRel,ek.maxAbs,ek.maxRel);
        }
    }

    private static int findStableCrossover(List<Result> rs){
        for(int i=0;i+1<rs.size();i++) if(rs.get(i).performance&&rs.get(i+1).performance) return rs.get(i).tokens;
        return 0;
    }
    private static int findStableResidentCrossover(List<Result> rs,double breakPct){
        for(int i=0;i+1<rs.size();i++) {
            if(residentAccept(rs.get(i),breakPct)&&residentAccept(rs.get(i+1),breakPct)) return rs.get(i).tokens;
        }
        return 0;
    }
    private static boolean residentAccept(Result r,double breakPct){
        return r.numerical && (r.performance || cpuAdvantagePct(r)<=breakPct);
    }
    private static double cpuAdvantagePct(Result r){
        if(r.cpuMs<=0.0) return Double.POSITIVE_INFINITY;
        return Math.max(0.0,(r.gpuMs/r.cpuMs-1.0)*100.0);
    }
    private static String residentProfile(List<Result> rs,double breakPct){
        StringBuilder b=new StringBuilder();
        for(Result r:rs){
            if(b.length()>0)b.append(',');
            char decision=r.performance?'G':(residentAccept(r,breakPct)?'R':'C');
            b.append(r.tokens).append(':').append(String.format(Locale.ROOT,"%.3f",r.speedup)).append(decision);
        }
        return b.toString();
    }
    private static Result resultForThreshold(List<Result> rs,int threshold){for(Result r:rs)if(r.tokens==threshold)return r;return null;}
    private static String profile(List<Result> rs){StringBuilder b=new StringBuilder();for(Result r:rs){if(b.length()>0)b.append(',');b.append(r.tokens).append(':').append(String.format(Locale.ROOT,"%.3f",r.speedup)).append(r.performance?'G':'C');}return b.toString();}
    private static int[] parseTokenCounts(String csv,int contextTrain){
        java.util.TreeSet<Integer> s=new java.util.TreeSet<>();
        for(String part:csv.split(","))try{int n=Integer.parseInt(part.trim());if(n>0&&n<=contextTrain)s.add(n);}catch(NumberFormatException ignored){}
        if(s.isEmpty()){s.add(8);s.add(16);s.add(32);s.add(64);}
        int[] out=new int[s.size()];int i=0;for(int n:s)out[i++]=n;return out;
    }
    private static float[] priorOnly(float[] full,int kvHeads,int capacity,int dim,int position){float[] x=full.clone();for(int h=0;h<kvHeads;h++){int base=(h*capacity+position)*dim;java.util.Arrays.fill(x,base,base+dim,0f);}return x;}
    private static void cpuGqa(float[] q,float[] kh,float[] vh,float[] out,int tokens,int capacity,int qHeads,int kvHeads,int dim){int qpk=qHeads/kvHeads;float scale=(float)(1.0/Math.sqrt(dim));float[] scores=new float[tokens],prob=new float[tokens];for(int qh=0;qh<qHeads;qh++){int kvh=qh/qpk,qb=qh*dim;float mx=-Float.MAX_VALUE;for(int t=0;t<tokens;t++){double sum=0;int kb=(kvh*capacity+t)*dim;for(int d=0;d<dim;d++)sum+=(double)q[qb+d]*kh[kb+d];scores[t]=(float)(sum*scale);mx=Math.max(mx,scores[t]);}double den=0;for(int t=0;t<tokens;t++){double e=Math.exp(scores[t]-mx);prob[t]=(float)e;den+=e;}for(int t=0;t<tokens;t++)prob[t]/=(float)den;for(int d=0;d<dim;d++){double sum=0;for(int t=0;t<tokens;t++)sum+=(double)prob[t]*vh[(kvh*capacity+t)*dim+d];out[qb+d]=(float)sum;}}}
    private static float[][] ropeTable(int position,int ropeDims,float base){int half=ropeDims/2;float[] c=new float[half],s=new float[half];for(int i=0;i<half;i++){double th=position*Math.pow((double)base,-2.0*i/ropeDims);c[i]=(float)Math.cos(th);s[i]=(float)Math.sin(th);}return new float[][]{c,s};}
    private static float[] random(Random r,int n){float[] x=new float[n];for(int i=0;i<n;i++)x[i]=(r.nextFloat()-0.5f)*2f;return x;}
    private static Error compare(float[] a,float[] b){double ma=0,mr=0;for(int i=0;i<a.length;i++){double d=Math.abs((double)a[i]-b[i]);ma=Math.max(ma,d);mr=Math.max(mr,d/Math.max(1e-6,Math.abs((double)a[i])));}return new Error(ma,mr);}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.9f",v);}
    private static void clear(){
        System.setProperty("kai.cuda.attention.gqa.certified","false");
        System.setProperty("kai.cuda.attention.gqa.minGpuTokens",Integer.toString(Integer.MAX_VALUE));
        System.setProperty("kai.cuda.attention.gqa.localMinGpuTokens",Integer.toString(Integer.MAX_VALUE));
        System.setProperty("kai.cuda.attention.gqa.residentMinGpuTokens",Integer.toString(Integer.MAX_VALUE));
        System.setProperty("kai.cuda.attention.gqa.crossoverProfile","");
        System.setProperty("kai.cuda.attention.gqa.residentProfile","");
        System.setProperty("kai.cuda.attention.gqa.probeMs","0");
        System.setProperty("kai.cuda.attention.gqa.cpuMs","0");
        System.setProperty("kai.cuda.attention.gqa.speedup","0");
    }
    private static String rootMessage(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Error(double maxAbs,double maxRel){}
    private record Result(int tokens,double cpuMs,double gpuMs,double speedup,boolean numerical,boolean performance,double outMaxAbs,double outMaxRel,double kMaxAbs,double kMaxRel){}
}
