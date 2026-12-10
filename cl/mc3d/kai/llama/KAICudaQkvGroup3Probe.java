package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/** V6.32.0 quant-aware Q/K/V gate with a separate residency-aware certification. */
public final class KAICudaQkvGroup3Probe {
    private KAICudaQkvGroup3Probe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-QKV-GROUP3] RESULT=SKIP reason=kquant-not-certified");
            return false;
        }

        Map<String, Trio> routes = new LinkedHashMap<>();
        for (int layer=0; layer<model.layerCount(); layer++) {
            String base="blk."+layer+".attn_";
            if (!model.tensorStore().contains(base+"q.weight")
                    || !model.tensorStore().contains(base+"k.weight")
                    || !model.tensorStore().contains(base+"v.weight")) continue;
            KAILlamaWeightMatrix q=KAILlamaWeightMatrix.fromModel(model,base+"q.weight");
            KAILlamaWeightMatrix k=KAILlamaWeightMatrix.fromModel(model,base+"k.weight");
            KAILlamaWeightMatrix v=KAILlamaWeightMatrix.fromModel(model,base+"v.weight");
            if (q.cols()!=k.cols() || q.cols()!=v.cols() || !supported(q) || !supported(k) || !supported(v)) continue;
            String key=routeKey(q,k,v);
            routes.putIfAbsent(key,new Trio(q,k,v,key));
        }
        if (routes.isEmpty()) {
            System.out.println("[KAI-CUDA-QKV-GROUP3] RESULT=SKIP reason=no-compatible-qkv");
            return false;
        }

        int iterations=Math.max(2,Integer.getInteger("kai.cuda.qkv.group3.probe.iterations",4));
        double minGainPct=Math.max(0.0,Double.parseDouble(
                System.getProperty("kai.cuda.qkv.group3.minImprovementPct","2.0")));
        int passed=0,numericalPassed=0,index=0; double minSpeedup=Double.POSITIVE_INFINITY; long avoided=0; double sumSeq=0,sumGroup=0;
        for(Trio trio:routes.values()){
            index++;
            RouteResult result=probeRoute(trio,iterations,minGainPct,index);
            if(result.certified) passed++;
            if(result.numerical) numericalPassed++;
            minSpeedup=Math.min(minSpeedup,result.speedup);
            avoided=Math.max(avoided,result.avoidedBytes);
            sumSeq+=result.sequentialMs; sumGroup+=result.groupMs;
            System.setProperty("kai.cuda.qkv.group3.route."+index+".key",trio.key);
            System.setProperty("kai.cuda.qkv.group3.route."+index+".certified",Boolean.toString(result.certified));
            System.setProperty("kai.cuda.qkv.group3.route."+index+".numerical",Boolean.toString(result.numerical));
        }
        boolean certified=passed==routes.size();
        boolean numerical=numericalPassed==routes.size();
        double residentMinSpeedup=Math.max(0.0,Double.parseDouble(
                System.getProperty("kai.cuda.qkv.group3.residentMinSpeedup","0.95")));
        boolean residencyCertified=numerical && Double.isFinite(minSpeedup) && minSpeedup>=residentMinSpeedup;
        System.setProperty("kai.cuda.qkv.group3.certified",Boolean.toString(certified));
        System.setProperty("kai.cuda.qkv.group3.numerical",Boolean.toString(numerical));
        System.setProperty("kai.cuda.qkv.group3.residencyCertified",Boolean.toString(residencyCertified));
        System.setProperty("kai.cuda.qkv.group3.residentMinSpeedup",fmt(residentMinSpeedup));
        System.setProperty("kai.cuda.qkv.group3.routeCount",Integer.toString(routes.size()));
        System.setProperty("kai.cuda.qkv.group3.certifiedRoutes",Integer.toString(passed));
        System.setProperty("kai.cuda.qkv.group3.sequentialMs",fmt(sumSeq/routes.size()));
        System.setProperty("kai.cuda.qkv.group3.groupMs",fmt(sumGroup/routes.size()));
        System.setProperty("kai.cuda.qkv.group3.speedup",fmt(Double.isFinite(minSpeedup)?minSpeedup:0));
        System.setProperty("kai.cuda.qkv.group3.avoidedH2dBytesPerLayer",Long.toString(avoided));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-QKV-GROUP3] RESULT=%s routes=%d certifiedRoutes=%d minSpeedup=%.3fx "
                +"authority=%s dispatch=HETEROGENEOUS_Q4_Q6_DESCRIPTOR%n",
                certified?"PASS":"REJECT",routes.size(),passed,
                Double.isFinite(minSpeedup)?minSpeedup:0.0,
                certified?"PRODUCTION_GATE":(residencyCertified?"RESIDENCY_ONLY_GATE":"INDIVIDUAL_CUDA_FALLBACK"));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-QKV-GROUP3] residencyCertified=%s numericalRoutes=%d/%d residentMinSpeedup=%.3fx%n",
                residencyCertified,numericalPassed,routes.size(),residentMinSpeedup);
        return certified;
    }

    private static RouteResult probeRoute(Trio t,int iterations,double minGainPct,int routeIndex){
        KAILlamaWeightMatrix q=t.q,k=t.k,v=t.v;
        int qm=mode(q),km=mode(k),vm=mode(v);
        float[] x=new float[q.cols()];
        Random rnd=new Random(0x62260010L+routeIndex);
        for(int i=0;i<x.length;i++)x[i]=(rnd.nextFloat()-0.5f)*2f;
        try(PhoenixCudaF32MatVec cuda=PhoenixCudaF32MatVec.open();
            PhoenixCudaBuffer qw=cuda.upload(q.packedSegmentForCuda());
            PhoenixCudaBuffer kw=cuda.upload(k.packedSegmentForCuda());
            PhoenixCudaBuffer vw=cuda.upload(v.packedSegmentForCuda());
            PhoenixCudaBuffer in=cuda.upload(x);
            PhoenixCudaBuffer qo=cuda.allocateFloats(q.rows());
            PhoenixCudaBuffer ko=cuda.allocateFloats(k.rows());
            PhoenixCudaBuffer vo=cuda.allocateFloats(v.rows())){

            launchOne(cuda,qw,q,in,qo,qm); float[] qr=cuda.download(qo,q.rows());
            launchOne(cuda,kw,k,in,ko,km); float[] kr=cuda.download(ko,k.rows());
            launchOne(cuda,vw,v,in,vo,vm); float[] vr=cuda.download(vo,v.rows());
            cuda.matvecKQuantGroup3(qw,q.rows(),qm,qo,kw,k.rows(),km,ko,vw,v.rows(),vm,vo,q.cols(),in);
            Error e=compare(qr,cuda.download(qo,q.rows()),kr,cuda.download(ko,k.rows()),vr,cuda.download(vo,v.rows()));
            boolean numerical=e.maxAbs<=1e-2 || e.maxRel<=3e-3;

            sequential(cuda,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);
            cuda.matvecKQuantGroup3(qw,q.rows(),qm,qo,kw,k.rows(),km,ko,vw,v.rows(),vm,vo,q.cols(),in);
            long seq=0,grp=0;
            for(int i=0;i<iterations;i++){
                if((i&1)==0){seq+=timeSequential(cuda,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);grp+=timeGroup(cuda,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);}
                else{grp+=timeGroup(cuda,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);seq+=timeSequential(cuda,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);}
            }
            double seqMs=seq/1e6/iterations,groupMs=grp/1e6/iterations,speedup=groupMs>0?seqMs/groupMs:0;
            boolean perf=groupMs<seqMs*(1-minGainPct/100.0),cert=numerical&&perf;
            long avoided=(long)q.cols()*Float.BYTES*2L;
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-QKV-GROUP3] route=%d key=%s q=%s(%s,%d) k=%s(%s,%d) v=%s(%s,%d) cols=%d "
                    +"sequentialMs=%.6f groupMs=%.6f speedup=%.3fx maxAbs=%.9g maxRel=%.9g "
                    +"avoidedH2dBytesPerLayer=%d minGainPct=%.2f numerical=%s performance=%s RESULT=%s%n",
                    routeIndex,t.key,q.name(),modeName(qm),q.rows(),k.name(),modeName(km),k.rows(),
                    v.name(),modeName(vm),v.rows(),q.cols(),seqMs,groupMs,speedup,e.maxAbs,e.maxRel,
                    avoided,minGainPct,numerical,perf,cert?"PASS":"REJECT");
            return new RouteResult(cert,numerical,speedup,avoided,seqMs,groupMs);
        }catch(Throwable failure){
            System.out.println("[KAI-CUDA-QKV-GROUP3] route="+routeIndex+" key="+t.key+" RESULT=UNAVAILABLE reason="+rootMessage(failure));
            return new RouteResult(false,false,0,0,0,0);
        }
    }

    private static String routeKey(KAILlamaWeightMatrix q,KAILlamaWeightMatrix k,KAILlamaWeightMatrix v){
        return q.type()+"-"+modeName(mode(q))+"-"+q.rows()+"x"+q.cols()+"__"
                +k.type()+"-"+modeName(mode(k))+"-"+k.rows()+"x"+k.cols()+"__"
                +v.type()+"-"+modeName(mode(v))+"-"+v.rows()+"x"+v.cols();
    }
    private static boolean supported(KAILlamaWeightMatrix m){return m.type()==KAITensorType.Q4_K||m.type()==KAITensorType.Q6_K;}
    private static int mode(KAILlamaWeightMatrix m){return KAICudaMatrixDescriptor.of(m).kernelMode();}
    private static String modeName(int m){return KAICudaMatrixDescriptor.modeName(m);}
    private static void launchOne(PhoenixCudaF32MatVec c,PhoenixCudaBuffer w,KAILlamaWeightMatrix m,PhoenixCudaBuffer in,PhoenixCudaBuffer out,int mode){switch(mode){case PhoenixCudaF32MatVec.KERNEL_Q4_WARP->c.matvecQ4KWarp(w,m.rows(),m.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q4_TALL->c.matvecQ4KTall(w,m.rows(),m.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q4_SERIAL->c.matvecQ4K(w,m.rows(),m.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q6_WARP->c.matvecQ6KWarp(w,m.rows(),m.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q6_SERIAL->c.matvecQ6K(w,m.rows(),m.cols(),in,out);default->throw new IllegalArgumentException("mode "+mode);}}
    private static void sequential(PhoenixCudaF32MatVec c,PhoenixCudaBuffer qw,KAILlamaWeightMatrix q,PhoenixCudaBuffer qo,int qm,PhoenixCudaBuffer kw,KAILlamaWeightMatrix k,PhoenixCudaBuffer ko,int km,PhoenixCudaBuffer vw,KAILlamaWeightMatrix v,PhoenixCudaBuffer vo,int vm,PhoenixCudaBuffer in){launchOne(c,qw,q,in,qo,qm);launchOne(c,kw,k,in,ko,km);launchOne(c,vw,v,in,vo,vm);}
    private static long timeSequential(PhoenixCudaF32MatVec c,PhoenixCudaBuffer qw,KAILlamaWeightMatrix q,PhoenixCudaBuffer qo,int qm,PhoenixCudaBuffer kw,KAILlamaWeightMatrix k,PhoenixCudaBuffer ko,int km,PhoenixCudaBuffer vw,KAILlamaWeightMatrix v,PhoenixCudaBuffer vo,int vm,PhoenixCudaBuffer in){long t=System.nanoTime();sequential(c,qw,q,qo,qm,kw,k,ko,km,vw,v,vo,vm,in);return System.nanoTime()-t;}
    private static long timeGroup(PhoenixCudaF32MatVec c,PhoenixCudaBuffer qw,KAILlamaWeightMatrix q,PhoenixCudaBuffer qo,int qm,PhoenixCudaBuffer kw,KAILlamaWeightMatrix k,PhoenixCudaBuffer ko,int km,PhoenixCudaBuffer vw,KAILlamaWeightMatrix v,PhoenixCudaBuffer vo,int vm,PhoenixCudaBuffer in){long t=System.nanoTime();c.matvecKQuantGroup3(qw,q.rows(),qm,qo,kw,k.rows(),km,ko,vw,v.rows(),vm,vo,q.cols(),in);return System.nanoTime()-t;}
    private static Error compare(float[] a,float[] aa,float[] b,float[] bb,float[] c,float[] cc){double ma=0,mr=0;float[][] e={a,b,c},x={aa,bb,cc};for(int j=0;j<e.length;j++)for(int i=0;i<e[j].length;i++){double d=Math.abs((double)e[j][i]-x[j][i]);ma=Math.max(ma,d);mr=Math.max(mr,d/Math.max(1e-6,Math.abs((double)e[j][i])));}return new Error(ma,mr);}
    private static void clear(){for(String k:new String[]{"kai.cuda.qkv.group3.certified","kai.cuda.qkv.group3.numerical","kai.cuda.qkv.group3.residencyCertified"})System.setProperty(k,"false");for(String k:new String[]{"kai.cuda.qkv.group3.sequentialMs","kai.cuda.qkv.group3.groupMs","kai.cuda.qkv.group3.speedup","kai.cuda.qkv.group3.avoidedH2dBytesPerLayer","kai.cuda.qkv.group3.routeCount","kai.cuda.qkv.group3.certifiedRoutes"})System.setProperty(k,"0");}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.9f",v);}
    private static String rootMessage(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Trio(KAILlamaWeightMatrix q,KAILlamaWeightMatrix k,KAILlamaWeightMatrix v,String key){}
    private record RouteResult(boolean certified,boolean numerical,double speedup,long avoidedBytes,double sequentialMs,double groupMs){}
    private record Error(double maxAbs,double maxRel){}
}
