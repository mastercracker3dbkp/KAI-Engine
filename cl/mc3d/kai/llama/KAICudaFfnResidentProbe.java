package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/** V6.32.0 quant-aware, multi-route real-model FFN residency gate. */
public final class KAICudaFfnResidentProbe {
    private KAICudaFfnResidentProbe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-FFN-RESIDENT] RESULT=SKIP reason=kquant-not-certified");
            return false;
        }
        Map<String, Triple> routes = new LinkedHashMap<>();
        for (int layer=0; layer<model.layerCount(); layer++) {
            String base="blk."+layer+".ffn_";
            if (!model.tensorStore().contains(base+"gate.weight")
                    || !model.tensorStore().contains(base+"up.weight")
                    || !model.tensorStore().contains(base+"down.weight")) continue;
            KAILlamaWeightMatrix g=KAILlamaWeightMatrix.fromModel(model,base+"gate.weight");
            KAILlamaWeightMatrix u=KAILlamaWeightMatrix.fromModel(model,base+"up.weight");
            KAILlamaWeightMatrix d=KAILlamaWeightMatrix.fromModel(model,base+"down.weight");
            if (!supported(g)||!supported(u)||!supported(d)
                    || g.rows()!=u.rows() || g.cols()!=u.cols()
                    || d.rows()!=g.cols() || d.cols()!=g.rows()) continue;
            String key=routeKey(g,u,d);
            routes.putIfAbsent(key,new Triple(g,u,d,key));
        }
        if(routes.isEmpty()){
            System.out.println("[KAI-CUDA-FFN-RESIDENT] RESULT=SKIP reason=no-compatible-kquant-ffn");
            return false;
        }
        int iterations=Math.max(2,Integer.getInteger("kai.cuda.ffn.resident.probe.iterations",4));
        double minGainPct=Math.max(0,Double.parseDouble(System.getProperty("kai.cuda.ffn.resident.minImprovementPct","3.0")));
        int passed=0,index=0; double minSpeed=Double.POSITIVE_INFINITY; long avoided=0; double sumBase=0,sumResident=0;
        for(Triple route:routes.values()){
            index++;
            RouteResult r=probeRoute(route,iterations,minGainPct,index);
            if(r.certified)passed++;
            minSpeed=Math.min(minSpeed,r.speedup);
            avoided=Math.max(avoided,r.avoidedBytes);
            sumBase+=r.baselineMs; sumResident+=r.residentMs;
            System.setProperty("kai.cuda.ffn.resident.route."+index+".key",route.key);
            System.setProperty("kai.cuda.ffn.resident.route."+index+".certified",Boolean.toString(r.certified));
        }
        boolean certified=passed==routes.size();
        System.setProperty("kai.cuda.ffn.resident.certified",Boolean.toString(certified));
        System.setProperty("kai.cuda.ffn.resident.numerical",Boolean.toString(certified));
        System.setProperty("kai.cuda.ffn.resident.routeCount",Integer.toString(routes.size()));
        System.setProperty("kai.cuda.ffn.resident.certifiedRoutes",Integer.toString(passed));
        System.setProperty("kai.cuda.ffn.resident.baselineMs",fmt(sumBase/routes.size()));
        System.setProperty("kai.cuda.ffn.resident.residentMs",fmt(sumResident/routes.size()));
        System.setProperty("kai.cuda.ffn.resident.speedup",fmt(Double.isFinite(minSpeed)?minSpeed:0));
        System.setProperty("kai.cuda.ffn.resident.avoidedBytesPerLayer",Long.toString(avoided));
        System.setProperty("kai.cuda.ffn.resident.quantRoute",routes.size()==1?routes.keySet().iterator().next():"MULTI_ROUTE_"+routes.size());
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-FFN-RESIDENT] RESULT=%s routes=%d certifiedRoutes=%d minSpeedup=%.3fx "
                +"authority=%s dispatch=HETEROGENEOUS_Q4_Q6_DESCRIPTOR%n",
                certified?"PASS":"REJECT",routes.size(),passed,Double.isFinite(minSpeed)?minSpeed:0.0,
                certified?"PRODUCTION_GATE":"HOST_FFN_FALLBACK");
        return certified;
    }

    private static RouteResult probeRoute(Triple t,int iterations,double minGainPct,int routeIndex){
        KAICudaMatrixDescriptor gate=KAICudaMatrixDescriptor.of(t.gate);
        KAICudaMatrixDescriptor up=KAICudaMatrixDescriptor.of(t.up);
        KAICudaMatrixDescriptor down=KAICudaMatrixDescriptor.of(t.down);
        float[] vector=new float[gate.cols()];
        Random rnd=new Random(0x62260060L+routeIndex);
        for(int i=0;i<vector.length;i++)vector[i]=(rnd.nextFloat()-0.5f)*2f;
        try(PhoenixCudaF32MatVec cuda=PhoenixCudaF32MatVec.open();
            PhoenixCudaBuffer gateW=cuda.upload(t.gate.packedSegmentForCuda());
            PhoenixCudaBuffer upW=cuda.upload(t.up.packedSegmentForCuda());
            PhoenixCudaBuffer downW=cuda.upload(t.down.packedSegmentForCuda());
            PhoenixCudaBuffer input=cuda.upload(vector);
            PhoenixCudaBuffer gateOut=cuda.allocateFloats(gate.rows());
            PhoenixCudaBuffer upOut=cuda.allocateFloats(up.rows());
            PhoenixCudaBuffer activated=cuda.allocateFloats(gate.rows());
            PhoenixCudaBuffer downOut=cuda.allocateFloats(down.rows());
            Arena host=Arena.ofShared()){

            float[] hg=new float[gate.rows()],hu=new float[up.rows()],ha=new float[gate.rows()],hd=new float[down.rows()];
            MemorySegment hgs=host.allocate((long)hg.length*4,4),hus=host.allocate((long)hu.length*4,4),
                    has=host.allocate((long)ha.length*4,4),hds=host.allocate((long)hd.length*4,4);
            float[] ref=baseline(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,
                    gate,up,down,hg,hu,ha,hd,hgs,hus,has,hds);
            resident(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down);
            cuda.downloadInto(downOut,hd,hds);
            Error e=compare(ref,hd.clone());
            boolean numerical=e.maxAbs<=1e-2 || e.maxRel<=3e-3;

            baseline(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,
                    gate,up,down,hg,hu,ha,hd,hgs,hus,has,hds);
            resident(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down);
            long bn=0,rn=0;
            for(int i=0;i<iterations;i++){
                if((i&1)==0){bn+=timeBaseline(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down,hg,hu,ha,hd,hgs,hus,has,hds);rn+=timeResident(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down,hd,hds);}
                else{rn+=timeResident(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down,hd,hds);bn+=timeBaseline(cuda,gateW,upW,downW,input,gateOut,upOut,activated,downOut,gate,up,down,hg,hu,ha,hd,hgs,hus,has,hds);}
            }
            double bms=bn/1e6/iterations,rms=rn/1e6/iterations,speed=rms>0?bms/rms:0;
            boolean perf=rms<bms*(1-minGainPct/100.0),cert=numerical&&perf;
            long avoided=(long)gate.rows()*Float.BYTES*3L;
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-FFN-RESIDENT] route=%d key=%s gate=%s(%s) up=%s(%s) down=%s(%s) geometry=%d->%d->%d "
                    +"baselineMs=%.6f residentMs=%.6f speedup=%.3fx maxAbs=%.9g maxRel=%.9g avoidedBytesPerLayer=%d "
                    +"minGainPct=%.2f numerical=%s performance=%s RESULT=%s%n",
                    routeIndex,t.key,t.gate.name(),gate.kernelName(),t.up.name(),up.kernelName(),t.down.name(),down.kernelName(),
                    gate.cols(),gate.rows(),down.rows(),bms,rms,speed,e.maxAbs,e.maxRel,avoided,minGainPct,numerical,perf,cert?"PASS":"REJECT");
            return new RouteResult(cert,speed,avoided,bms,rms);
        }catch(Throwable failure){
            System.out.println("[KAI-CUDA-FFN-RESIDENT] route="+routeIndex+" key="+t.key+" RESULT=UNAVAILABLE reason="+rootMessage(failure));
            return new RouteResult(false,0,0,0,0);
        }
    }

    private static float[] baseline(PhoenixCudaF32MatVec cuda,PhoenixCudaBuffer gw,PhoenixCudaBuffer uw,PhoenixCudaBuffer dw,
            PhoenixCudaBuffer input,PhoenixCudaBuffer go,PhoenixCudaBuffer uo,PhoenixCudaBuffer act,PhoenixCudaBuffer dout,
            KAICudaMatrixDescriptor g,KAICudaMatrixDescriptor u,KAICudaMatrixDescriptor d,float[] hg,float[] hu,float[] ha,float[] hd,
            MemorySegment hgs,MemorySegment hus,MemorySegment has,MemorySegment hds){
        boolean pair=g.quantType()==KAITensorType.Q4_K&&u.quantType()==KAITensorType.Q4_K&&g.kernelMode()==u.kernelMode()
                &&(g.kernelMode()==PhoenixCudaF32MatVec.KERNEL_Q4_SERIAL||g.kernelMode()==PhoenixCudaF32MatVec.KERNEL_Q4_TALL);
        if(pair)cuda.matvecQ4KPair(gw,uw,g.rows(),g.cols(),input,go,uo,g.kernelMode()==PhoenixCudaF32MatVec.KERNEL_Q4_TALL);
        else{launch(cuda,gw,g,input,go);launch(cuda,uw,u,input,uo);}
        cuda.downloadInto(go,hg,hgs);cuda.downloadInto(uo,hu,hus);KAIDecodeWorkspace.siluMulInto(hg,hu,ha);cuda.copyFrom(ha,act,has);
        launch(cuda,dw,d,act,dout);cuda.downloadInto(dout,hd,hds);return hd.clone();
    }
    private static void resident(PhoenixCudaF32MatVec c,PhoenixCudaBuffer gw,PhoenixCudaBuffer uw,PhoenixCudaBuffer dw,PhoenixCudaBuffer input,
            PhoenixCudaBuffer go,PhoenixCudaBuffer uo,PhoenixCudaBuffer act,PhoenixCudaBuffer dout,
            KAICudaMatrixDescriptor g,KAICudaMatrixDescriptor u,KAICudaMatrixDescriptor d){c.ffnKQuantPairSiluKQuant(gw,g.kernelMode(),uw,u.kernelMode(),g.rows(),g.cols(),input,go,uo,act,dw,d.kernelMode(),dout);}
    private static void launch(PhoenixCudaF32MatVec c,PhoenixCudaBuffer w,KAICudaMatrixDescriptor d,PhoenixCudaBuffer in,PhoenixCudaBuffer out){switch(d.kernelMode()){case PhoenixCudaF32MatVec.KERNEL_Q4_SERIAL->c.matvecQ4K(w,d.rows(),d.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q4_WARP->c.matvecQ4KWarp(w,d.rows(),d.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q4_TALL->c.matvecQ4KTall(w,d.rows(),d.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q6_SERIAL->c.matvecQ6K(w,d.rows(),d.cols(),in,out);case PhoenixCudaF32MatVec.KERNEL_Q6_WARP->c.matvecQ6KWarp(w,d.rows(),d.cols(),in,out);default->throw new IllegalArgumentException("mode "+d.kernelMode());}}
    private static long timeBaseline(PhoenixCudaF32MatVec c,PhoenixCudaBuffer gw,PhoenixCudaBuffer uw,PhoenixCudaBuffer dw,PhoenixCudaBuffer in,PhoenixCudaBuffer go,PhoenixCudaBuffer uo,PhoenixCudaBuffer a,PhoenixCudaBuffer dout,KAICudaMatrixDescriptor g,KAICudaMatrixDescriptor u,KAICudaMatrixDescriptor d,float[] hg,float[] hu,float[] ha,float[] hd,MemorySegment hgs,MemorySegment hus,MemorySegment has,MemorySegment hds){long t=System.nanoTime();baseline(c,gw,uw,dw,in,go,uo,a,dout,g,u,d,hg,hu,ha,hd,hgs,hus,has,hds);return System.nanoTime()-t;}
    private static long timeResident(PhoenixCudaF32MatVec c,PhoenixCudaBuffer gw,PhoenixCudaBuffer uw,PhoenixCudaBuffer dw,PhoenixCudaBuffer in,PhoenixCudaBuffer go,PhoenixCudaBuffer uo,PhoenixCudaBuffer a,PhoenixCudaBuffer dout,KAICudaMatrixDescriptor g,KAICudaMatrixDescriptor u,KAICudaMatrixDescriptor d,float[] hd,MemorySegment hds){long t=System.nanoTime();resident(c,gw,uw,dw,in,go,uo,a,dout,g,u,d);c.downloadInto(dout,hd,hds);return System.nanoTime()-t;}
    private static String routeKey(KAILlamaWeightMatrix g,KAILlamaWeightMatrix u,KAILlamaWeightMatrix d){KAICudaMatrixDescriptor gd=KAICudaMatrixDescriptor.of(g),ud=KAICudaMatrixDescriptor.of(u),dd=KAICudaMatrixDescriptor.of(d);return g.type()+"-"+gd.kernelName()+"__"+u.type()+"-"+ud.kernelName()+"__"+d.type()+"-"+dd.kernelName()+"__"+g.rows()+"x"+g.cols()+"_"+d.rows();}
    private static boolean supported(KAILlamaWeightMatrix m){return m.type()==KAITensorType.Q4_K||m.type()==KAITensorType.Q6_K;}
    private static Error compare(float[] a,float[] b){double ma=0,mr=0;for(int i=0;i<Math.min(a.length,b.length);i++){double x=Math.abs((double)a[i]-b[i]);ma=Math.max(ma,x);mr=Math.max(mr,x/Math.max(1e-6,Math.abs((double)a[i])));}return new Error(ma,mr);}
    private static void clear(){for(String k:new String[]{"kai.cuda.ffn.resident.certified","kai.cuda.ffn.resident.numerical"})System.setProperty(k,"false");for(String k:new String[]{"kai.cuda.ffn.resident.baselineMs","kai.cuda.ffn.resident.residentMs","kai.cuda.ffn.resident.speedup","kai.cuda.ffn.resident.avoidedBytesPerLayer","kai.cuda.ffn.resident.routeCount","kai.cuda.ffn.resident.certifiedRoutes"})System.setProperty(k,"0");System.setProperty("kai.cuda.ffn.resident.quantRoute","NONE");}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.9f",v);}
    private static String rootMessage(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Triple(KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,KAILlamaWeightMatrix down,String key){}
    private record RouteResult(boolean certified,double speedup,long avoidedBytes,double baselineMs,double residentMs){}
    private record Error(double maxAbs,double maxRel){}
}
