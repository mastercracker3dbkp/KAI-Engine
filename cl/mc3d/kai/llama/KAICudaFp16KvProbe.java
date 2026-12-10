package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import java.util.Locale;

/** Optional GPU certification probe. Must be run only on a CUDA-equipped host. */
public final class KAICudaFp16KvProbe {
    private KAICudaFp16KvProbe(){}
    public static void main(String[] args){
        if(!Boolean.getBoolean("kai.cuda.fp16Kv.probe.enabled")){
            System.out.println("KAI-FP16-KV-PROBE SKIP: opt in with -Dkai.cuda.fp16Kv.probe.enabled=true");
            return;
        }
        try(PhoenixCudaF32Primitives cuda=PhoenixCudaF32Primitives.open();
            PhoenixCudaFp16KvExperimental half=PhoenixCudaFp16KvExperimental.open(cuda)){
            int kvHeads=2,dim=128,capacity=32,count=4,rows=count*kvHeads*dim;
            float[] k=new float[rows],v=new float[rows];
            for(int i=0;i<rows;i++){k[i]=(float)Math.sin(i*.03)*.3f;v[i]=(float)Math.cos(i*.02)*.3f;}
            try(PhoenixCudaF32Primitives.Buffer kd=cuda.upload(k);
                PhoenixCudaF32Primitives.Buffer vd=cuda.upload(v);
                KAICudaFp16KvCacheExperimental cache=new KAICudaFp16KvCacheExperimental(cuda,half,capacity,kvHeads,dim);
                PhoenixCudaF32Primitives.Buffer outK=cuda.allocateFloats(kvHeads*capacity*dim)){
                cache.append(kd,vd,0,count);
                half.unpackFloats(cache.keys(),outK,kvHeads*capacity*dim);
                float[] got=cuda.download(outK,kvHeads*capacity*dim);
                double error=0;
                for(int b=0;b<count;b++)for(int h=0;h<kvHeads;h++)for(int d=0;d<dim;d++){
                    int src=(b*kvHeads+h)*dim+d,dst=(h*capacity+b)*dim+d;
                    error=Math.max(error,Math.abs(got[dst]-Float.float16ToFloat(Float.floatToFloat16(k[src]))));
                }
                if(error>0)throw new AssertionError("FP16 pack+append mismatch="+error);
                // The optional fused kernel consumes FP16 cache without ever
                // allocating scores/probabilities matrices.
                final int qHeads=8;
                float[] query=new float[count*qHeads*dim];
                for(int i=0;i<query.length;i++)query[i]=(float)Math.sin(i*.011)*.2f;
                try(PhoenixCudaF32Primitives.Buffer qd=cuda.upload(query);
                    PhoenixCudaF32Primitives.Buffer fd=cuda.allocateFloats(query.length)){
                    half.flashCausalGqa(qd,cache.keys(),cache.values(),fd,0,count,capacity,qHeads,kvHeads,dim);
                    float[] result=cuda.download(fd,query.length);
                    float[] flatK=new float[kvHeads*capacity*dim],flatV=new float[flatK.length];
                    for(int b=0;b<count;b++)for(int h=0;h<kvHeads;h++)for(int d=0;d<dim;d++){
                        int src=(b*kvHeads+h)*dim+d,dst=(h*capacity+b)*dim+d;
                        flatK[dst]=k[src];flatV[dst]=v[src];
                    }
                    float[] reference=KAICudaAttentionReference.attentionF32(
                            query,flatK,flatV,0,count,capacity,qHeads,kvHeads,dim);
                    double flashError=0;
                    for(int i=0;i<result.length;i++){
                        if(!Float.isFinite(result[i]))throw new AssertionError("non-finite FP16 Flash output");
                        flashError=Math.max(flashError,Math.abs(result[i]-reference[i]));
                    }
                    if(flashError>0.003)throw new AssertionError("FP16 Flash parity="+flashError);
                    System.out.printf(Locale.ROOT,"[KAI-FP16-FLASH-PROBE] status=PASS maxAbs=%.8f batch=%d qHeads=%d kvHeads=%d dim=%d%n",
                            flashError,count,qHeads,kvHeads,dim);
                }
                cache.grow(96);
                if(cache.capacity()<96)throw new AssertionError("FP16 cache did not grow");
                System.out.printf(Locale.ROOT,"[KAI-FP16-KV-PROBE] status=PASS maxAbs=%g bytes=%d capacity=%d%n",
                        error,cache.deviceBytes(),cache.capacity());
            }
        }
    }
}
