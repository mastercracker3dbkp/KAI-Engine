package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFlashSplitKv;
import java.util.Arrays;
import java.util.Locale;

/** Optional physical CUDA A/B probe; never changes the production selector. */
public final class KAICudaFlashSplitKvGpuProbe {
    private KAICudaFlashSplitKvGpuProbe() { }

    public static void main(String[] args) {
        if(!Boolean.getBoolean("kai.cuda.flash.split.probe.enabled")) {
            System.out.println("KAI-FLASH-SPLIT-PROBE SKIP: -Dkai.cuda.flash.split.probe.enabled=true required");
            return;
        }
        try(PhoenixCudaF32Primitives cuda=PhoenixCudaF32Primitives.open();
            PhoenixCudaFp16KvExperimental fp16=PhoenixCudaFp16KvExperimental.open(cuda);
            PhoenixCudaFlashSplitKv split=PhoenixCudaFlashSplitKv.open(cuda)) {
            for(int start:new int[]{1023,1535,3071})
                for(int partitions:new int[]{2,4,8})
                    run(cuda,fp16,split,start,partitions);
            System.out.println("[KAI-FLASH-SPLIT-PROBE] all shapes PASS; no production selection");
        }
    }

    private static void run(PhoenixCudaF32Primitives cuda,PhoenixCudaFp16KvExperimental fp16,
            PhoenixCudaFlashSplitKv split,int start,int partitions){
        int qh=32,kh=8,dim=128,capacity=start+256,fill=start+1;
        float[] q=new float[qh*dim],k=new float[fill*kh*dim],v=new float[k.length];
        for(int i=0;i<q.length;i++)q[i]=(float)Math.sin((i+1)*.031)*.19f;
        for(int i=0;i<k.length;i++){
            k[i]=(float)Math.sin((i+3)*.029)*.21f;
            v[i]=(float)Math.cos((i+7)*.017)*.18f;
        }
        short[] hk=new short[capacity*kh*dim],hv=new short[hk.length];
        KAICudaAttentionReference.append(hk,hv,k,v,0,fill,capacity,kh,dim);
        float[] ref=KAICudaAttentionReference.attentionFp16Online(q,hk,hv,start,1,capacity,qh,kh,dim);
        try(PhoenixCudaF32Primitives.Buffer query=cuda.upload(q);
            PhoenixCudaF32Primitives.Buffer keys=cuda.upload(k);
            PhoenixCudaF32Primitives.Buffer values=cuda.upload(v);
            PhoenixCudaF32Primitives.Buffer kk=fp16.allocateKvHalf(kh,capacity,dim);
            PhoenixCudaF32Primitives.Buffer vv=fp16.allocateKvHalf(kh,capacity,dim);
            PhoenixCudaF32Primitives.Buffer scratch=cuda.allocateFloats(PhoenixCudaFlashSplitKv.scratchFloats(qh,partitions));
            PhoenixCudaF32Primitives.Buffer scores=cuda.allocateFloats(qh*capacity);
            PhoenixCudaF32Primitives.Buffer probs=cuda.allocateFloats(qh*capacity);
            PhoenixCudaF32Primitives.Buffer outSplit=cuda.allocateFloats(q.length);
            PhoenixCudaF32Primitives.Buffer outMatrix=cuda.allocateFloats(q.length)) {
            fp16.appendBatch(keys,values,kk,vv,0,fill,capacity,kh,dim);
            cuda.synchronize();
            long[] st=new long[7],mt=new long[7];
            for(int rep=0;rep<9;rep++){
                boolean splitFirst=(rep&1)==0;
                for(int p=0;p<2;p++){
                    boolean useSplit=(p==0)==splitFirst;
                    long before=System.nanoTime();
                    if(useSplit)split.causalGqa(query,kk,vv,outSplit,scratch,start,1,capacity,qh,kh,dim,partitions);
                    else fp16.matrixCausalGqa(query,kk,vv,scores,probs,outMatrix,start,1,capacity,qh,kh,dim);
                    cuda.synchronize();
                    if(rep>=2){if(useSplit)st[rep-2]=System.nanoTime()-before;else mt[rep-2]=System.nanoTime()-before;}
                }
            }
            float[] a=cuda.download(outSplit,q.length),b=cuda.download(outMatrix,q.length);
            double err=0;
            for(int i=0;i<a.length;i++){
                if(!Float.isFinite(a[i])||!Float.isFinite(b[i]))throw new AssertionError("NaN: "+i);
                err=Math.max(err,Math.abs(a[i]-ref[i]));
                err=Math.max(err,Math.abs(a[i]-b[i]));
            }
            if(err>0.003)throw new AssertionError("numerical error start="+start+" parts="+partitions+" err="+err);
            Arrays.sort(st);Arrays.sort(mt);
            double ratio=mt[3]>0?st[3]/(double)mt[3]:Double.POSITIVE_INFINITY;
            System.out.printf(Locale.ROOT,
                "[KAI-FLASH-SPLIT-PROBE] PASS start=%d parts=%d splitMs=%.3f matrixMs=%.3f ratio=%.4fx maxAbs=%.9g scratchKiB=%.1f selected=NONE_PROBE_ONLY%n",
                start,partitions,st[3]/1e6,mt[3]/1e6,ratio,err,
                PhoenixCudaFlashSplitKv.scratchFloats(qh,partitions)*4.0/1024);
        }
    }
}
