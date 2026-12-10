package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 Attention Pipeline Shadow V1.
 *
 * Certifies a GPU-resident one-sync attention core graph over real model head
 * geometry: batched Q·K -> softmax -> probabilities·V. CPU remains authority;
 * this probe advances the chained pipeline before KV becomes authoritative.
 */
public final class KAICudaAttentionPipelineShadowProbe {
    private KAICudaAttentionPipelineShadowProbe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        int primitiveCount = Integer.getInteger("kai.cuda.primitives.certified.count", 0);
        if (model == null || primitiveCount < 8) {
            System.out.println("[KAI-CUDA-ATTENTION-PIPELINE] RESULT=SKIP reason=primitives-not-certified count="+primitiveCount);
            return false;
        }
        KAICudaLegacyAttentionDiagnosticGate.Decision architecture =
                KAICudaLegacyAttentionDiagnosticGate.inspect(model);
        if (!architecture.supported()) {
            System.out.println("[KAI-CUDA-ATTENTION-PIPELINE] RESULT=SKIP reason=" + architecture.reason()
                    + " authority=NONE production=false");
            return false;
        }
        KAILlamaArchitectureConfig config = KAILlamaArchitectureConfig.fromModel(model);
        int dim = Math.max(1, config.headDim());
        int tokens = Math.max(2, Math.min(64, Integer.getInteger("kai.cuda.attention.shadow.tokens", 32)));
        float scale = (float)(1.0 / Math.sqrt(dim));
        Random rnd = new Random(0x622600A7L);
        float[] q = random(rnd, dim);
        float[] keys = random(rnd, Math.multiplyExact(tokens, dim));
        float[] values = random(rnd, Math.multiplyExact(tokens, dim));
        float[] cpuScores = new float[tokens];
        float[] cpuProb = new float[tokens];
        float[] cpuOut = new float[dim];
        cpuAttention(q, keys, values, cpuScores, cpuProb, cpuOut, tokens, dim, scale);

        int iterations = Math.max(2, Integer.getInteger("kai.cuda.attention.shadow.iterations", 5));
        try (PhoenixCudaF32Primitives gpu = PhoenixCudaF32Primitives.open();
             PhoenixCudaF32Primitives.Buffer qBuf = gpu.upload(q);
             PhoenixCudaF32Primitives.Buffer kBuf = gpu.upload(keys);
             PhoenixCudaF32Primitives.Buffer vBuf = gpu.upload(values);
             PhoenixCudaF32Primitives.Buffer scores = gpu.allocateFloats(tokens);
             PhoenixCudaF32Primitives.Buffer prob = gpu.allocateFloats(tokens);
             PhoenixCudaF32Primitives.Buffer out = gpu.allocateFloats(dim)) {

            gpu.attentionPipeline(qBuf,kBuf,vBuf,scores,prob,out,tokens,dim,scale);
            float[] gpuOut = gpu.download(out,dim);
            float[] gpuProb = gpu.download(prob,tokens);
            Error outError = compare(cpuOut,gpuOut);
            Error probError = compare(cpuProb,gpuProb);
            double probSum=0.0; for(float x:gpuProb) probSum+=x;
            double probSumError=Math.abs(probSum-1.0);
            boolean numerical=(outError.maxAbs<=2e-4 || outError.maxRel<=2e-3)
                    && (probError.maxAbs<=2e-5 || probError.maxRel<=2e-3)
                    && probSumError<=2e-4;

            long nanos=0;
            for(int i=0;i<iterations;i++){
                long t=System.nanoTime();
                gpu.attentionPipeline(qBuf,kBuf,vBuf,scores,prob,out,tokens,dim,scale);
                nanos+=System.nanoTime()-t;
            }
            double gpuMs=nanos/1_000_000.0/iterations;
            System.setProperty("kai.cuda.attention.pipeline.shadow.certified",Boolean.toString(numerical));
            System.setProperty("kai.cuda.attention.pipeline.shadow.tokens",Integer.toString(tokens));
            System.setProperty("kai.cuda.attention.pipeline.shadow.dim",Integer.toString(dim));
            System.setProperty("kai.cuda.attention.pipeline.shadow.gpuMs",fmt(gpuMs));
            System.setProperty("kai.cuda.attention.pipeline.shadow.maxAbs",fmt(outError.maxAbs));
            System.setProperty("kai.cuda.attention.pipeline.shadow.maxRel",fmt(outError.maxRel));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-ATTENTION-PIPELINE] scope=QK_SOFTMAX_V_ONE_HEAD tokens=%d dim=%d "
                    +"gpuMs=%.6f outMaxAbs=%.9g outMaxRel=%.9g probMaxAbs=%.9g probMaxRel=%.9g "
                    +"probSumError=%.9g oneSync=true RESULT=%s authority=SHADOW_ONLY%n",
                    tokens,dim,gpuMs,outError.maxAbs,outError.maxRel,probError.maxAbs,probError.maxRel,
                    probSumError,numerical?"PASS":"REJECT");
            return numerical;
        } catch(Throwable failure){
            clear();
            System.out.println("[KAI-CUDA-ATTENTION-PIPELINE] RESULT=UNAVAILABLE reason="+rootMessage(failure));
            return false;
        }
    }

    private static float[] random(Random r,int n){float[] x=new float[n];for(int i=0;i<n;i++)x[i]=(r.nextFloat()-0.5f)*2f;return x;}

    private static void cpuAttention(float[] q,float[] keys,float[] values,float[] scores,float[] prob,
            float[] out,int tokens,int dim,float scale){
        float max=-Float.MAX_VALUE;
        for(int t=0;t<tokens;t++){
            double sum=0; int base=t*dim;
            for(int d=0;d<dim;d++)sum+=(double)q[d]*keys[base+d];
            scores[t]=(float)(sum*scale); if(scores[t]>max)max=scores[t];
        }
        double denom=0;
        for(int t=0;t<tokens;t++){double e=Math.exp(scores[t]-max);prob[t]=(float)e;denom+=e;}
        for(int t=0;t<tokens;t++)prob[t]/=(float)denom;
        for(int d=0;d<dim;d++){double sum=0;for(int t=0;t<tokens;t++)sum+=(double)prob[t]*values[t*dim+d];out[d]=(float)sum;}
    }

    private static Error compare(float[] a,float[] b){double ma=0,mr=0;for(int i=0;i<Math.min(a.length,b.length);i++){double d=Math.abs((double)a[i]-b[i]);ma=Math.max(ma,d);mr=Math.max(mr,d/Math.max(1e-6,Math.abs((double)a[i])));}return new Error(ma,mr);}
    private static void clear(){System.setProperty("kai.cuda.attention.pipeline.shadow.certified","false");System.setProperty("kai.cuda.attention.pipeline.shadow.gpuMs","0");}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.9f",v);}
    private static String rootMessage(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Error(double maxAbs,double maxRel){}
}
