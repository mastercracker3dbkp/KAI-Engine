package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import java.util.Locale;
import java.util.Random;

/**
 * Opt-in physical A/B: FP16 Flash vs matrix QK+softmax+PV on the SAME cache.
 * Never promotes a kernel to production. Does not reuse a production context.
 */
public final class KAICudaFp16BatchAblationProbe {
    private KAICudaFp16BatchAblationProbe(){}
    public static void main(String[] args){
        if(!Boolean.getBoolean("kai.cuda.fp16Batch.probe.enabled")){
            System.out.println("KAI-FP16-BATCH-AB: SKIP (explicit opt-in required)");
            return;
        }
        try(PhoenixCudaF32Primitives cuda=PhoenixCudaF32Primitives.open();
            PhoenixCudaFp16KvExperimental half=PhoenixCudaFp16KvExperimental.open(cuda)){
            int qHeads=8,kvHeads=2,dim=128,capacity=128;
            int batch=Math.min(64,Math.max(1,Integer.getInteger("kai.cuda.fp16Batch.probe.tokens",16)));
            Random rnd=new Random(65445L);
            float[] query=new float[batch*qHeads*dim],k=new float[batch*kvHeads*dim],v=new float[k.length];
            for(int i=0;i<query.length;i++)query[i]=(rnd.nextFloat()-.5f)*.4f;
            for(int i=0;i<k.length;i++){k[i]=(rnd.nextFloat()-.5f)*.4f;v[i]=(rnd.nextFloat()-.5f)*.4f;}
            float[] referenceK=new float[kvHeads*capacity*dim],referenceV=new float[referenceK.length];
            for(int b=0;b<batch;b++)for(int h=0;h<kvHeads;h++)for(int d=0;d<dim;d++){
                int src=(b*kvHeads+h)*dim+d,dst=(h*capacity+b)*dim+d;
                referenceK[dst]=k[src];referenceV[dst]=v[src];
            }
            float[] reference=KAICudaAttentionReference.attentionF32(query,referenceK,referenceV,
                    0,batch,capacity,qHeads,kvHeads,dim);
            long freeBefore=cuda.deviceMemoryBytes()[0];
            try(PhoenixCudaF32Primitives.Buffer q=cuda.upload(query);
                PhoenixCudaF32Primitives.Buffer kd=cuda.upload(k);
                PhoenixCudaF32Primitives.Buffer vd=cuda.upload(v);
                PhoenixCudaF32Primitives.Buffer flashOut=cuda.allocateFloats(query.length);
                PhoenixCudaF32Primitives.Buffer matrixOut=cuda.allocateFloats(query.length);
                KAICudaFp16KvCacheExperimental cache=new KAICudaFp16KvCacheExperimental(cuda,half,capacity,kvHeads,dim)){
                cache.append(kd,vd,0,batch);
                long start=System.nanoTime();
                half.flashCausalGqa(q,cache.keys(),cache.values(),flashOut,0,batch,capacity,qHeads,kvHeads,dim);
                cuda.synchronize();
                long flashMs=(System.nanoTime()-start)/1_000_000;
                float[] flash=cuda.download(flashOut,query.length);
                long workspace=KAICudaFp16BatchSizing.workspaceBytes(batch,qHeads,capacity);
                try(PhoenixCudaF32Primitives.Buffer scores=cuda.allocateFloats(batch*qHeads*capacity);
                    PhoenixCudaF32Primitives.Buffer prob=cuda.allocateFloats(batch*qHeads*capacity)){
                    start=System.nanoTime();
                    half.matrixCausalGqa(q,cache.keys(),cache.values(),scores,prob,matrixOut,
                            0,batch,capacity,qHeads,kvHeads,dim);
                    cuda.synchronize();
                    long matrixMs=(System.nanoTime()-start)/1_000_000;
                    float[] matrix=cuda.download(matrixOut,query.length);
                    double flashError=compare(reference,flash),matrixError=compare(reference,matrix);
                    if(flashError>0.003||matrixError>0.003)
                        throw new AssertionError("FP16 A/B parity flash="+flashError+" matrix="+matrixError);
                    long freeAfter=cuda.deviceMemoryBytes()[0];
                    System.out.printf(Locale.ROOT,
                        "[KAI-FP16-BATCH-AB] status=PASS batch=%d headDim=%d flashMs=%d matrixMs=%d "
                        +"flashMaxAbs=%.9g matrixMaxAbs=%.9g kvMiB=%.2f matrixWorkspaceMiB=%.2f "
                        +"vramFreeBeforeMiB=%.1f vramFreeAfterMiB=%.1f selected=NONE_PROBE_ONLY%n",
                        batch,dim,flashMs,matrixMs,flashError,matrixError,cache.deviceBytes()/1048576.0,
                        workspace/1048576.0,freeBefore/1048576.0,freeAfter/1048576.0);
                }
            }
        }
    }
    private static double compare(float[] expected,float[] actual){
        double abs=0;for(int i=0;i<expected.length;i++){
            if(!Float.isFinite(actual[i]))throw new AssertionError("Non-finite GPU output at "+i);
            abs=Math.max(abs,Math.abs((double)expected[i]-actual[i]));
        }
        return abs;
    }
}
