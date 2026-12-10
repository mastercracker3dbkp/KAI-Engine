package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaAllQ;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ2KPair;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ2KFFN;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ3KDown;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaQ3KDownV2;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.ConcurrentHashMap;

/**
 * V6.32.0 accelerated experimental bridge that places every non-Q4_K/Q6_K pure GGUF Q* kernel in the
 * exact production CUDA context. Certification remains per quantizer and uses
 * a real model tensor. Successful types may then use persistent resident
 * no-sync launches in QKV/O/FFN chains; a rejected type falls back independently.
 */
final class KAICudaAllQResidentBridge implements AutoCloseable {
    private static final KAITensorType[] TYPES={
        KAITensorType.Q4_0,KAITensorType.Q4_1,KAITensorType.Q5_0,KAITensorType.Q5_1,
        KAITensorType.Q8_0,KAITensorType.Q8_1,KAITensorType.Q2_K,KAITensorType.Q3_K,
        KAITensorType.Q5_K,KAITensorType.Q8_K,KAITensorType.IQ4_NL,KAITensorType.IQ4_XS
    };
    private static final EnumMap<KAITensorType,AtomicLong> CERTS=map(),FAILS=map(),NOSYNC=map(),SYNC=map(),LAUNCH_NS=map();
    // V6.32.0: old NOSYNC/SYNC counters intentionally remain aggregate resident
    // dispatch counters for compatibility. Physical generic launches are counted
    // separately so specialized launches are no longer mistaken for generic work.
    private static final EnumMap<KAITensorType,AtomicLong> GENERIC_NOSYNC=map(),GENERIC_SYNC=map(),GENERIC_LAUNCH_NS=map();
    private static final EnumMap<KAITensorType,AtomicLong> DECODE_GENERIC_NOSYNC=map(),DECODE_GENERIC_SYNC=map(),DECODE_SPECIALIZED=map();
    private static final ConcurrentHashMap<String,AtomicLong> ROLE_DISPATCHES=new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String,AtomicLong> ROLE_LAUNCH_NS=new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String,AtomicLong> GENERIC_ROLE_PHYSICAL=new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String,AtomicLong> SPECIALIZED_ROLE_PHYSICAL=new ConcurrentHashMap<>();
    private static final AtomicLong ROUTING_VIOLATIONS=new AtomicLong();
    private enum BackendOwner { ALLQ_GENERIC, Q2_GATEUP_SPECIALIZED, Q2_FFN_SPECIALIZED, Q2_ATTN_SPECIALIZED, Q3_DOWN_SPECIALIZED, Q3_ATTNO_SPECIALIZED }
    private static final Map<String,BackendOwner> OWNERS=new java.util.HashMap<>();
    private static final AtomicLong Q2_PAIR_CERTS=new AtomicLong(),Q2_PAIR_FAILS=new AtomicLong(),Q2_PAIR_DISPATCHES=new AtomicLong(),Q2_PAIR_LAUNCH_NS=new AtomicLong();
    private static final AtomicLong Q2_FFN_CERTS=new AtomicLong(),Q2_FFN_FAILS=new AtomicLong(),Q2_FFN_DISPATCHES=new AtomicLong(),Q2_FFN_LAUNCH_NS=new AtomicLong(),Q2_FFN_RUNTIME_FALLBACKS=new AtomicLong();
    private static final AtomicLong Q2_FFN_V3_CERTS=new AtomicLong(),Q2_FFN_V3_FAILS=new AtomicLong(),Q2_FFN_V3_PAIR_DISPATCHES=new AtomicLong(),Q2_FFN_V3_PAIR_LAUNCH_NS=new AtomicLong(),Q2_FFN_V3_RUNTIME_FALLBACKS=new AtomicLong();
    private static final AtomicLong Q2_ATTN_CERTS=new AtomicLong(),Q2_ATTN_FAILS=new AtomicLong(),Q2_ATTN_DISPATCHES=new AtomicLong(),Q2_ATTN_LAUNCH_NS=new AtomicLong(),Q2_ATTN_RUNTIME_FALLBACKS=new AtomicLong();
    private static final ConcurrentHashMap<String,PhoenixCudaQ2KFFN.Variant> Q2_FFN_VARIANTS=new ConcurrentHashMap<>();
    private static final AtomicLong Q3_DOWN_CERTS=new AtomicLong(),Q3_DOWN_FAILS=new AtomicLong(),Q3_DOWN_DISPATCHES=new AtomicLong(),Q3_DOWN_LAUNCH_NS=new AtomicLong(),Q3_DOWN_RUNTIME_FALLBACKS=new AtomicLong();
    private static final AtomicLong Q3_ATTNO_CERTS=new AtomicLong(),Q3_ATTNO_FAILS=new AtomicLong(),Q3_ATTNO_DISPATCHES=new AtomicLong(),Q3_ATTNO_LAUNCH_NS=new AtomicLong(),Q3_ATTNO_RUNTIME_FALLBACKS=new AtomicLong();
    private final PhoenixCudaF32MatVec peer;
    private final PhoenixCudaAllQ pack;
    private PhoenixCudaQ2KPair q2Pair;
    private PhoenixCudaQ2KFFN q2Ffn;
    private PhoenixCudaQ3KDown q3Down;
    private PhoenixCudaQ3KDownV2 q3DownV2;
    private boolean closed;

    KAICudaAllQResidentBridge(PhoenixCudaF32MatVec peer){this.peer=peer;this.pack=PhoenixCudaAllQ.openShared(peer);publish();}
    static boolean supports(KAITensorType t){return switch(t){case Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q8_1,Q2_K,Q3_K,Q5_K,Q8_K->true;default->false;};}
    static String key(KAITensorType t){return switch(t){case Q4_0->"q4_0";case Q4_1->"q4_1";case Q5_0->"q5_0";case Q5_1->"q5_1";case Q8_0->"q8_0";case Q8_1->"q8_1";case Q2_K->"q2k";case Q3_K->"q3k";case Q5_K->"q5k";case Q8_K->"q8k";case IQ4_NL->"iq4_nl";case IQ4_XS->"iq4_xs";default->throw new IllegalArgumentException("not resident All-Q type "+t);};}
    static String certProp(KAITensorType t){return "kai.cuda.allq."+t.name().toLowerCase(Locale.ROOT)+".resident.certified";}

    boolean certify(KAILlamaWeightMatrix m,PhoenixCudaBuffer resident){
        if(!supports(m.type()))return false;
        String prop=certProp(m.type()), current=System.getProperty(prop);
        if("true".equals(current))return true; if("false".equals(current))return false;
        PhoenixCudaBuffer in=null,out=null;
        try{
            int checked=Math.min(m.rows(),Math.max(4,Integer.getInteger("kai.cuda.allq.resident.probeRows",8)));
            float[] x=new float[m.cols()];for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin((i+1)*0.017)*0.4+Math.cos((i+3)*0.011)*0.2);
            float[] ref=new float[checked];KAIAllQCodec.dotRows(m.type(),m.packedSegmentForCuda(),0,checked,m.cols(),x,ref);
            in=peer.upload(x);out=peer.allocateFloats(m.rows());
            long t=System.nanoTime();pack.matvecSyncHot(key(m.type()),resident,m.rows(),m.cols(),in,out,"cuLaunchKernel(allq-resident-cert-"+key(m.type())+")");long elapsed=System.nanoTime()-t;
            float[] got=peer.download(out,m.rows());double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(got[r]-ref[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));}
            boolean ok=Double.isFinite(ma)&&(ma<=2e-3||mr<=3e-3);System.setProperty(prop,Boolean.toString(ok));
            if(ok)CERTS.get(m.type()).incrementAndGet();else FAILS.get(m.type()).incrementAndGet();
            System.out.printf(Locale.ROOT,"[KAI-CUDA-ALLQ-RESIDENT-CERT] type=%s tensor=%s geometry=%dx%d rowsChecked=%d wallMs=%.4f maxAbs=%.9g maxRel=%.9g RESULT=%s context=SHARED_PRODUCTION%n",m.type(),m.name(),m.rows(),m.cols(),checked,elapsed/1e6,ma,mr,ok?"PASS":"REJECT");publish();return ok;
        }catch(Throwable x){System.setProperty(prop,"false");FAILS.get(m.type()).incrementAndGet();publish();return false;}
        finally{if(out!=null)try{out.close();}catch(Throwable ignored){}if(in!=null)try{in.close();}catch(Throwable ignored){}}
    }

    /**
     * V6.32.0 Q2_K Gate/Up specialized gate. Numerical correctness is followed
     * by an interleaved physical A/B against two generic All-Q launches on the
     * exact real geometry. Selection is performance-gated; certification alone
     * never grants production ownership.
     */
    boolean certifyQ2Pair(KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,
            PhoenixCudaBuffer gateResident,PhoenixCudaBuffer upResident){
        if(gate==null||up==null||gate.type()!=KAITensorType.Q2_K||up.type()!=KAITensorType.Q2_K
                ||gate.rows()!=up.rows()||gate.cols()!=up.cols()) return false;
        String prop="kai.cuda.q2k.gateUpPair.specialized.certified";
        String current=System.getProperty(prop);
        if("true".equals(current)) return Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected");
        if("false".equals(current)) return false;
        PhoenixCudaBuffer in=null,go=null,uo=null,ggo=null,guo=null;
        try{
            int checked=Math.min(gate.rows(),Math.max(8,Integer.getInteger("kai.cuda.q2k.gateUpPair.probeRows",16)));
            int samples=Math.max(2,Integer.getInteger("kai.cuda.q2k.gateUpPair.abSamples",5));
            double minGain=Math.max(0.0,Double.parseDouble(System.getProperty("kai.cuda.q2k.gateUpPair.minGainPct","1.0")));
            float[] x=new float[gate.cols()]; for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin((i+11)*0.013)*0.31+Math.cos((i+5)*0.021)*0.17);
            float[] gr=new float[checked],ur=new float[checked];
            KAIAllQCodec.dotRows(KAITensorType.Q2_K,gate.packedSegmentForCuda(),0,checked,gate.cols(),x,gr);
            KAIAllQCodec.dotRows(KAITensorType.Q2_K,up.packedSegmentForCuda(),0,checked,up.cols(),x,ur);
            in=peer.upload(x);go=peer.allocateFloats(gate.rows());uo=peer.allocateFloats(up.rows());
            ggo=peer.allocateFloats(gate.rows());guo=peer.allocateFloats(up.rows());
            PhoenixCudaQ2KPair kernel=ensureQ2Pair();
            // First-touch both candidates outside the measured A/B loop.
            kernel.launchNoSync(gateResident,upResident,gate.rows(),gate.cols(),in,go,uo,"cuLaunchKernel(q2k-gateup-pair-warm)");
            peer.download(go,gate.rows()); peer.download(uo,up.rows());
            pack.matvecNoSyncHot(key(KAITensorType.Q2_K),gateResident,gate.rows(),gate.cols(),in,ggo,"cuLaunchKernel(q2k-gate-generic-warm)");
            pack.matvecNoSyncHot(key(KAITensorType.Q2_K),upResident,up.rows(),up.cols(),in,guo,"cuLaunchKernel(q2k-up-generic-warm)");
            peer.download(ggo,gate.rows()); peer.download(guo,up.rows());
            long specNs=0,genericNs=0; float[] gg=null,ug=null;
            for(int i=0;i<samples;i++){
                if((i&1)==0){
                    long t=System.nanoTime(); kernel.launchNoSync(gateResident,upResident,gate.rows(),gate.cols(),in,go,uo,"cuLaunchKernel(q2k-gateup-pair-ab)"); gg=peer.download(go,gate.rows());ug=peer.download(uo,up.rows());specNs+=System.nanoTime()-t;
                    t=System.nanoTime(); pack.matvecNoSyncHot(key(KAITensorType.Q2_K),gateResident,gate.rows(),gate.cols(),in,ggo,"cuLaunchKernel(q2k-gate-generic-ab)"); pack.matvecNoSyncHot(key(KAITensorType.Q2_K),upResident,up.rows(),up.cols(),in,guo,"cuLaunchKernel(q2k-up-generic-ab)"); peer.download(ggo,gate.rows());peer.download(guo,up.rows());genericNs+=System.nanoTime()-t;
                } else {
                    long t=System.nanoTime(); pack.matvecNoSyncHot(key(KAITensorType.Q2_K),gateResident,gate.rows(),gate.cols(),in,ggo,"cuLaunchKernel(q2k-gate-generic-ab)"); pack.matvecNoSyncHot(key(KAITensorType.Q2_K),upResident,up.rows(),up.cols(),in,guo,"cuLaunchKernel(q2k-up-generic-ab)"); peer.download(ggo,gate.rows());peer.download(guo,up.rows());genericNs+=System.nanoTime()-t;
                    t=System.nanoTime(); kernel.launchNoSync(gateResident,upResident,gate.rows(),gate.cols(),in,go,uo,"cuLaunchKernel(q2k-gateup-pair-ab)"); gg=peer.download(go,gate.rows());ug=peer.download(uo,up.rows());specNs+=System.nanoTime()-t;
                }
            }
            double ma=0,mr=0;
            for(int r=0;r<checked;r++){
                double a=Math.abs(gg[r]-gr[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(gr[r])+1e-5));
                a=Math.abs(ug[r]-ur[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ur[r])+1e-5));
            }
            double specMs=specNs/1e6/samples, genericMs=genericNs/1e6/samples;
            double gain=genericMs>0?(genericMs-specMs)/genericMs*100.0:0.0;
            boolean numerical=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);
            boolean selected=numerical&&Double.isFinite(gain)&&gain>=minGain;
            System.setProperty(prop,Boolean.toString(numerical));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.selected",Boolean.toString(selected));
            System.setProperty("kai.cuda.q2k.gateUpPair.productionDecision",
                    selected ? "Q2_PAIR_SPECIALIZED" : "TWO_GENERIC_ALLQ");
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.maxAbs",String.format(Locale.ROOT,"%.9g",ma));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.maxRel",String.format(Locale.ROOT,"%.9g",mr));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.specialized.ms",String.format(Locale.ROOT,"%.6f",specMs));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.generic.ms",String.format(Locale.ROOT,"%.6f",genericMs));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.gainPct",String.format(Locale.ROOT,"%.3f",gain));
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.samples",Integer.toString(samples));
            if(numerical)Q2_PAIR_CERTS.incrementAndGet();else Q2_PAIR_FAILS.incrementAndGet();
            synchronized(OWNERS){ OWNERS.put(gate.name(),selected?BackendOwner.Q2_GATEUP_SPECIALIZED:BackendOwner.ALLQ_GENERIC); OWNERS.put(up.name(),selected?BackendOwner.Q2_GATEUP_SPECIALIZED:BackendOwner.ALLQ_GENERIC); }
            String profileKey=KAICudaQuantKernelProfile.key(KAITensorType.Q2_K,gate.rows(),gate.cols(),"FFN_GATE_UP_PAIR");
            KAICudaQuantKernelProfile.observe(profileKey,"Q2K_PAIR_V1",specMs,numerical);
            if(selected)KAICudaQuantKernelProfile.recommend(profileKey,"Q2K_PAIR_V1");
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.profileKey",profileKey);
            System.out.printf(Locale.ROOT,"[KAI-CUDA-Q2K-GATEUP-SPECIALIZED-CERT] gate=%s up=%s geometry=%dx%d rowsChecked=%d samples=%d specializedMs=%.4f genericMs=%.4f gainPct=%.3f minGainPct=%.3f maxAbs=%.9g maxRel=%.9g NUMERICAL=%s SELECTED=%s context=SHARED_PRODUCTION%n",
                    gate.name(),up.name(),gate.rows(),gate.cols(),checked,samples,specMs,genericMs,gain,minGain,ma,mr,numerical?"PASS":"REJECT",selected);
            publish(); return selected;
        }catch(Throwable x){
            System.setProperty(prop,"false");System.setProperty("kai.cuda.q2k.gateUpPair.specialized.selected","false");Q2_PAIR_FAILS.incrementAndGet();
            synchronized(OWNERS){ OWNERS.put(gate.name(),BackendOwner.ALLQ_GENERIC); OWNERS.put(up.name(),BackendOwner.ALLQ_GENERIC); }
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.unavailableReason",x.getClass().getSimpleName()+(x.getMessage()==null?"":":"+x.getMessage()));
            System.out.println("[KAI-CUDA-Q2K-GATEUP-SPECIALIZED-CERT] RESULT=UNAVAILABLE fallback=GENERIC_ALLQ reason="+x.getClass().getSimpleName()+(x.getMessage()==null?"":":"+x.getMessage()));
            publish();return false;
        }
        finally{if(guo!=null)try{guo.close();}catch(Throwable ignored){}if(ggo!=null)try{ggo.close();}catch(Throwable ignored){}if(uo!=null)try{uo.close();}catch(Throwable ignored){}if(go!=null)try{go.close();}catch(Throwable ignored){}if(in!=null)try{in.close();}catch(Throwable ignored){}}
    }

    /**
     * V6.32.0 Q2_K FFN single-matrix gate. V2A (64 rows/CTA) and V2B
     * (128 rows/CTA) are interleaved against the certified generic All-Q path.
     * Gate and Up are certified independently and may choose different winners.
     */
    String certifyQ2Ffn(KAILlamaWeightMatrix m, PhoenixCudaBuffer resident){
        if(m==null||m.type()!=KAITensorType.Q2_K) return "GENERIC_ALLQ";
        KAICudaMatrixDescriptor.Role role=KAICudaMatrixDescriptor.role(m.name());
        if(role!=KAICudaMatrixDescriptor.Role.FFN_GATE&&role!=KAICudaMatrixDescriptor.Role.FFN_UP) return "GENERIC_ALLQ";
        String rk=role==KAICudaMatrixDescriptor.Role.FFN_GATE?"gate":"up";
        String base="kai.cuda.q2k.ffn."+rk+".v2";
        PhoenixCudaBuffer in=null,outG=null;
        PhoenixCudaBuffer[] out=new PhoenixCudaBuffer[3];
        PhoenixCudaQ2KFFN.Variant[] vars={PhoenixCudaQ2KFFN.Variant.V2A_64,PhoenixCudaQ2KFFN.Variant.V2B_128,PhoenixCudaQ2KFFN.Variant.V2C_32};
        String[] propNames={"v2a","v2b","v2c"};
        try{
            int checked=Math.min(m.rows(),Math.max(8,Integer.getInteger("kai.cuda.q2k.ffn.v2.probeRows",16)));
            int samples=Math.max(3,Integer.getInteger("kai.cuda.q2k.ffn.v2.abSamples",7));
            double minGain=Math.max(0.0,Double.parseDouble(System.getProperty("kai.cuda.q2k.ffn.v2.minGainPct","1.0")));
            float[] x=new float[m.cols()];for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin((i+23)*0.011)*0.33+Math.cos((i+7)*0.019)*0.16);
            float[] ref=new float[checked];KAIAllQCodec.dotRows(KAITensorType.Q2_K,m.packedSegmentForCuda(),0,checked,m.cols(),x,ref);
            in=peer.upload(x);outG=peer.allocateFloats(m.rows());for(int i=0;i<out.length;i++)out[i]=peer.allocateFloats(m.rows());
            PhoenixCudaQ2KFFN k=ensureQ2Ffn();
            for(int i=0;i<vars.length;i++){k.launchNoSync(vars[i],resident,m.rows(),m.cols(),in,out[i],"cuLaunchKernel(q2ffn-"+vars[i].name()+"-warm)");peer.download(out[i],m.rows());}
            pack.matvecNoSyncHot(key(KAITensorType.Q2_K),resident,m.rows(),m.cols(),in,outG,"cuLaunchKernel(q2ffn-generic-warm)");peer.download(outG,m.rows());
            long[][] ns=new long[3][samples];long[] gn=new long[samples];float[][] got=new float[3][];
            for(int sample=0;sample<samples;sample++){
                int phase=sample%4;
                for(int j=0;j<4;j++){
                    int c=(phase+j)%4;long t=System.nanoTime();
                    if(c<3){k.launchNoSync(vars[c],resident,m.rows(),m.cols(),in,out[c],"cuLaunchKernel(q2ffn-"+vars[c].name()+"-ab)");got[c]=peer.download(out[c],m.rows());ns[c][sample]=System.nanoTime()-t;}
                    else {pack.matvecNoSyncHot(key(KAITensorType.Q2_K),resident,m.rows(),m.cols(),in,outG,"cuLaunchKernel(q2ffn-generic-ab)");peer.download(outG,m.rows());gn[sample]=System.nanoTime()-t;}
                }
            }
            double gMs=medianMs(gn);double[] ms=new double[3],gain=new double[3];boolean[] ok=new boolean[3];
            PhoenixCudaQ2KFFN.Variant winner=null;double winMs=gMs,winGain=0;
            for(int i=0;i<3;i++){
                double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(got[i][r]-ref[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));}
                ok[i]=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);ms[i]=medianMs(ns[i]);gain[i]=gMs>0?(gMs-ms[i])/gMs*100:0;
                System.setProperty(base+"."+propNames[i]+".ms",String.format(Locale.ROOT,"%.6f",ms[i]));
                System.setProperty(base+"."+propNames[i]+".gainPct",String.format(Locale.ROOT,"%.3f",gain[i]));
                System.setProperty(base+"."+propNames[i]+".numerical",Boolean.toString(ok[i]));
                if(ok[i]&&gain[i]>=minGain&&ms[i]<winMs){winner=vars[i];winMs=ms[i];winGain=gain[i];}
            }
            String decision=winner==null?"GENERIC_ALLQ":winner.name();
            if(winner!=null){Q2_FFN_VARIANTS.put(m.name(),winner);Q2_FFN_CERTS.incrementAndGet();}else Q2_FFN_VARIANTS.remove(m.name());
            System.setProperty(base+".available","true");System.setProperty(base+".selected",Boolean.toString(winner!=null));System.setProperty(base+".decision",decision);
            System.setProperty(base+".generic.ms",String.format(Locale.ROOT,"%.6f",gMs));System.setProperty(base+".winner.gainPct",String.format(Locale.ROOT,"%.3f",winGain));
            String profileKey=KAICudaQuantKernelProfile.key(KAITensorType.Q2_K,m.rows(),m.cols(),role.name());
            for(int i=0;i<3;i++)KAICudaQuantKernelProfile.observe(profileKey,"Q2K_FFN_"+vars[i].name(),ms[i],ok[i]);KAICudaQuantKernelProfile.observe(profileKey,"ALLQ_GENERIC",gMs,true);
            if(winner!=null)KAICudaQuantKernelProfile.recommend(profileKey,"Q2K_FFN_"+winner.name());System.setProperty(base+".profileKey",profileKey);
            System.out.printf(Locale.ROOT,"[KAI-CUDA-Q2K-FFN-V2-CERT] role=%s tensor=%s geometry=%dx%d samples=%d genericMs=%.4f v2aMs=%.4f v2aGainPct=%.3f v2bMs=%.4f v2bGainPct=%.3f v2c32Ms=%.4f v2c32GainPct=%.3f A_NUM=%s B_NUM=%s C_NUM=%s SELECTED=%s minGainPct=%.3f fairness=NOSYNC_PLUS_IDENTICAL_D2H_MEDIAN%n",role,m.name(),m.rows(),m.cols(),samples,gMs,ms[0],gain[0],ms[1],gain[1],ms[2],gain[2],ok[0]?"PASS":"REJECT",ok[1]?"PASS":"REJECT",ok[2]?"PASS":"REJECT",decision,minGain);
            publish();return decision;
        }catch(Throwable x){Q2_FFN_FAILS.incrementAndGet();Q2_FFN_VARIANTS.remove(m.name());System.setProperty(base+".selected","false");System.setProperty(base+".decision","GENERIC_ALLQ");System.setProperty(base+".unavailableReason",x.getClass().getSimpleName()+(x.getMessage()==null?"":":"+x.getMessage()));System.out.println("[KAI-CUDA-Q2K-FFN-V2-CERT] role="+rk+" RESULT=UNAVAILABLE fallback=GENERIC_ALLQ reason="+x.getClass().getSimpleName());publish();return "GENERIC_ALLQ";}
        finally{if(outG!=null)try{outG.close();}catch(Throwable ignored){}for(PhoenixCudaBuffer b:out)if(b!=null)try{b.close();}catch(Throwable ignored){}if(in!=null)try{in.close();}catch(Throwable ignored){}}
    }

    /**
     * V6.32.0 fused Q2_K Gate+Up V3 gate. The candidate reuses one V2A-style
     * 256-float activation tile for both matrices in one 64-row CTA launch.
     * Its physical baseline is the pair of already-selected V2 single-matrix
     * kernels, with identical no-sync launches and identical terminal D2H fences.
     */
    boolean certifyQ2FfnPairV3(KAILlamaWeightMatrix gate,KAILlamaWeightMatrix up,
            PhoenixCudaBuffer gateResident,PhoenixCudaBuffer upResident,String gateV2,String upV2){
        if(gate==null||up==null||gate.type()!=KAITensorType.Q2_K||up.type()!=KAITensorType.Q2_K
                ||gate.rows()!=up.rows()||gate.cols()!=up.cols()
                ||gateV2==null||upV2==null||"GENERIC_ALLQ".equals(gateV2)||"GENERIC_ALLQ".equals(upV2)) return false;
        String prop="kai.cuda.q2k.ffn.v3.selected";
        PhoenixCudaBuffer in=null,vg=null,vu=null,bg=null,bu=null;
        try{
            PhoenixCudaQ2KFFN.Variant gateVariant=PhoenixCudaQ2KFFN.Variant.valueOf(gateV2);
            PhoenixCudaQ2KFFN.Variant upVariant=PhoenixCudaQ2KFFN.Variant.valueOf(upV2);
            int checked=Math.min(gate.rows(),Math.max(8,Integer.getInteger("kai.cuda.q2k.ffn.v3.probeRows",16)));
            int samples=Math.max(3,Integer.getInteger("kai.cuda.q2k.ffn.v3.abSamples",7));
            double minGain=Math.max(0.0,Double.parseDouble(System.getProperty("kai.cuda.q2k.ffn.v3.minGainPct","10.0")));
            float[] x=new float[gate.cols()];for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin((i+29)*0.0107)*0.34+Math.cos((i+13)*0.0173)*0.15);
            float[] gateRef=new float[checked],upRef=new float[checked];
            KAIAllQCodec.dotRows(KAITensorType.Q2_K,gate.packedSegmentForCuda(),0,checked,gate.cols(),x,gateRef);
            KAIAllQCodec.dotRows(KAITensorType.Q2_K,up.packedSegmentForCuda(),0,checked,up.cols(),x,upRef);
            in=peer.upload(x);vg=peer.allocateFloats(gate.rows());vu=peer.allocateFloats(up.rows());bg=peer.allocateFloats(gate.rows());bu=peer.allocateFloats(up.rows());
            PhoenixCudaQ2KFFN k=ensureQ2Ffn();
            k.launchPairV3NoSync(gateResident,upResident,gate.rows(),gate.cols(),in,vg,vu,"cuLaunchKernel(q2ffn-v3-pair-warm)");peer.download(vg,gate.rows());peer.download(vu,up.rows());
            k.launchNoSync(gateVariant,gateResident,gate.rows(),gate.cols(),in,bg,"cuLaunchKernel(q2ffn-v2-gate-baseline-warm)");
            k.launchNoSync(upVariant,upResident,up.rows(),up.cols(),in,bu,"cuLaunchKernel(q2ffn-v2-up-baseline-warm)");peer.download(bg,gate.rows());peer.download(bu,up.rows());
            long[] v3Ns=new long[samples],baseNs=new long[samples];float[] gotG=null,gotU=null;
            for(int i=0;i<samples;i++){
                if((i&1)==0){
                    long t=System.nanoTime();k.launchPairV3NoSync(gateResident,upResident,gate.rows(),gate.cols(),in,vg,vu,"cuLaunchKernel(q2ffn-v3-pair-ab)");gotG=peer.download(vg,gate.rows());gotU=peer.download(vu,up.rows());v3Ns[i]=System.nanoTime()-t;
                    t=System.nanoTime();k.launchNoSync(gateVariant,gateResident,gate.rows(),gate.cols(),in,bg,"cuLaunchKernel(q2ffn-v2-gate-baseline-ab)");k.launchNoSync(upVariant,upResident,up.rows(),up.cols(),in,bu,"cuLaunchKernel(q2ffn-v2-up-baseline-ab)");peer.download(bg,gate.rows());peer.download(bu,up.rows());baseNs[i]=System.nanoTime()-t;
                }else{
                    long t=System.nanoTime();k.launchNoSync(gateVariant,gateResident,gate.rows(),gate.cols(),in,bg,"cuLaunchKernel(q2ffn-v2-gate-baseline-ab)");k.launchNoSync(upVariant,upResident,up.rows(),up.cols(),in,bu,"cuLaunchKernel(q2ffn-v2-up-baseline-ab)");peer.download(bg,gate.rows());peer.download(bu,up.rows());baseNs[i]=System.nanoTime()-t;
                    t=System.nanoTime();k.launchPairV3NoSync(gateResident,upResident,gate.rows(),gate.cols(),in,vg,vu,"cuLaunchKernel(q2ffn-v3-pair-ab)");gotG=peer.download(vg,gate.rows());gotU=peer.download(vu,up.rows());v3Ns[i]=System.nanoTime()-t;
                }
            }
            double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(gotG[r]-gateRef[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(gateRef[r])+1e-5));a=Math.abs(gotU[r]-upRef[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(upRef[r])+1e-5));}
            boolean numerical=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);
            double v3Ms=medianMs(v3Ns),baseMs=medianMs(baseNs),gain=baseMs>0?(baseMs-v3Ms)/baseMs*100.0:0.0;
            boolean selected=numerical&&Double.isFinite(gain)&&gain>=minGain;
            System.setProperty("kai.cuda.q2k.ffn.v3.available","true");System.setProperty(prop,Boolean.toString(selected));
            System.setProperty("kai.cuda.q2k.ffn.v3.decision",selected?"V3_PAIR64":"V2_INDEPENDENT");
            System.setProperty("kai.cuda.q2k.ffn.v3.baseline",gateV2+"+"+upV2);
            System.setProperty("kai.cuda.q2k.ffn.v3.baseline.ms",String.format(Locale.ROOT,"%.6f",baseMs));
            System.setProperty("kai.cuda.q2k.ffn.v3.pair.ms",String.format(Locale.ROOT,"%.6f",v3Ms));
            System.setProperty("kai.cuda.q2k.ffn.v3.gainPct",String.format(Locale.ROOT,"%.3f",gain));
            System.setProperty("kai.cuda.q2k.ffn.v3.samples",Integer.toString(samples));System.setProperty("kai.cuda.q2k.ffn.v3.maxAbs",String.format(Locale.ROOT,"%.9g",ma));System.setProperty("kai.cuda.q2k.ffn.v3.maxRel",String.format(Locale.ROOT,"%.9g",mr));
            if(numerical)Q2_FFN_V3_CERTS.incrementAndGet();else Q2_FFN_V3_FAILS.incrementAndGet();
            String profileKey=KAICudaQuantKernelProfile.key(KAITensorType.Q2_K,gate.rows(),gate.cols(),"FFN_GATE_UP_V3");
            KAICudaQuantKernelProfile.observe(profileKey,"Q2K_FFN_V3_PAIR64",v3Ms,numerical);KAICudaQuantKernelProfile.observe(profileKey,"Q2K_FFN_V2_INDEPENDENT",baseMs,true);if(selected)KAICudaQuantKernelProfile.recommend(profileKey,"Q2K_FFN_V3_PAIR64");
            System.setProperty("kai.cuda.q2k.ffn.v3.profileKey",profileKey);
            System.out.printf(Locale.ROOT,"[KAI-CUDA-Q2K-FFN-V3-CERT] gate=%s up=%s geometry=%dx%d samples=%d baseline=%s+%s baselineMedianMs=%.4f pairMedianMs=%.4f gainPct=%.3f minGainPct=%.3f maxAbs=%.9g maxRel=%.9g NUMERICAL=%s SELECTED=%s fairness=NOSYNC_PLUS_IDENTICAL_D2H%n",gate.name(),up.name(),gate.rows(),gate.cols(),samples,gateV2,upV2,baseMs,v3Ms,gain,minGain,ma,mr,numerical?"PASS":"REJECT",selected);
            publish();return selected;
        }catch(Throwable x){Q2_FFN_V3_FAILS.incrementAndGet();System.setProperty("kai.cuda.q2k.ffn.v3.available","false");System.setProperty(prop,"false");System.setProperty("kai.cuda.q2k.ffn.v3.decision","V2_INDEPENDENT");System.setProperty("kai.cuda.q2k.ffn.v3.unavailableReason",x.getClass().getSimpleName()+(x.getMessage()==null?"":":"+x.getMessage()));System.out.println("[KAI-CUDA-Q2K-FFN-V3-CERT] RESULT=UNAVAILABLE fallback=V2_INDEPENDENT reason="+x.getClass().getSimpleName());publish();return false;}
        finally{for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{bu,bg,vu,vg,in})if(b!=null)try{b.close();}catch(Throwable ignored){}}
    }

    /**
     * V6.32.0 Q3_K FFN-down candidate. Besides the numerical gate, an
     * interleaved real-geometry A/B gate compares the shared-activation kernel
     * against the already-certified generic All-Q Q3_K implementation.
     */
    /** V6.32.0 Q3_K FFN-down accelerated physical tournament: proven V1_64 versus
     * V2A_32 and V2B_128. Every contender receives the same noSync+D2H fence,
     * seven-sample median and fresh numerical gate before model-wide ownership. */
    boolean certifyQ3Down(KAILlamaWeightMatrix down, PhoenixCudaBuffer resident){
        if(down==null||down.type()!=KAITensorType.Q3_K||KAICudaMatrixDescriptor.role(down.name())!=KAICudaMatrixDescriptor.Role.FFN_DOWN)return false;
        String prop="kai.cuda.q3k.down.specialized.certified", current=System.getProperty(prop);
        if("true".equals(current))return Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected");
        if("false".equals(current))return false;
        PhoenixCudaBuffer in=null,out=null,genericOut=null;
        try{
            int checked=Math.min(down.rows(),Math.max(8,Integer.getInteger("kai.cuda.q3k.down.probeRows",16)));
            int samples=Math.max(3,Integer.getInteger("kai.cuda.q3k.down.abSamples",7));
            double minGain=Math.max(0.0,Double.parseDouble(System.getProperty("kai.cuda.q3k.down.minGainPct","1.0")));
            float[] x=new float[down.cols()];for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin((i+17)*0.009)*0.29+Math.cos((i+3)*0.015)*0.19);
            float[] ref=new float[checked];KAIAllQCodec.dotRows(KAITensorType.Q3_K,down.packedSegmentForCuda(),0,checked,down.cols(),x,ref);
            in=peer.upload(x);out=peer.allocateFloats(down.rows());genericOut=peer.allocateFloats(down.rows());
            pack.matvecNoSyncHot(key(KAITensorType.Q3_K),resident,down.rows(),down.cols(),in,genericOut,"cuLaunchKernel(q3down-generic-warm)");peer.download(genericOut,down.rows());
            long[] genericNs=new long[samples];for(int i=0;i<samples;i++){long t=System.nanoTime();pack.matvecNoSyncHot(key(KAITensorType.Q3_K),resident,down.rows(),down.cols(),in,genericOut,"cuLaunchKernel(q3down-generic-ab)");peer.download(genericOut,down.rows());genericNs[i]=System.nanoTime()-t;}
            double genericMs=medianMs(genericNs),bestMs=Double.POSITIVE_INFINITY;String best="GENERIC_ALLQ";boolean bestNumerical=false;double bestMa=0,bestMr=0;
            String[] candidates={"V1_64","V2A_32","V3A_32_VEC4","V2C_64_VEC4","V2B_128"};
            String incumbent=KAICudaGpuModelProfile.anyQIncumbent("q3DownVariant");System.setProperty("kai.cuda.q3k.down.tournament.profileIncumbent",incumbent);
            for(int i=1;i<candidates.length;i++)if(candidates[i].equals(incumbent)){String t=candidates[0];candidates[0]=candidates[i];candidates[i]=t;break;}
            System.setProperty("kai.cuda.q3k.down.tournament.order",String.join(",",candidates));
            for(String candidate:candidates){
                launchQ3Candidate(candidate,resident,down.rows(),down.cols(),in,out,"cuLaunchKernel(q3down-"+candidate+"-warm)");peer.download(out,down.rows());
                long[] ns=new long[samples];float[] got=null;for(int i=0;i<samples;i++){long t=System.nanoTime();launchQ3Candidate(candidate,resident,down.rows(),down.cols(),in,out,"cuLaunchKernel(q3down-"+candidate+"-ab)");got=peer.download(out,down.rows());ns[i]=System.nanoTime()-t;}
                double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(got[r]-ref[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));}
                boolean numerical=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);double ms=medianMs(ns);
                String k="kai.cuda.q3k.down.tournament."+candidate.toLowerCase(Locale.ROOT);System.setProperty(k+".ms",String.format(Locale.ROOT,"%.6f",ms));System.setProperty(k+".numerical",Boolean.toString(numerical));System.setProperty(k+".maxAbs",String.format(Locale.ROOT,"%.9g",ma));System.setProperty(k+".maxRel",String.format(Locale.ROOT,"%.9g",mr));
                if(numerical&&ms<bestMs){bestMs=ms;best=candidate;bestNumerical=true;bestMa=ma;bestMr=mr;}
            }
            double gain=genericMs>0?(genericMs-bestMs)/genericMs*100.0:0.0;boolean selected=bestNumerical&&Double.isFinite(gain)&&gain>=minGain;
            System.setProperty(prop,Boolean.toString(bestNumerical));System.setProperty("kai.cuda.q3k.down.specialized.selected",Boolean.toString(selected));System.setProperty("kai.cuda.q3k.down.specialized.variant",selected?best:"GENERIC_ALLQ");System.setProperty("kai.cuda.q3k.down.productionDecision",selected?"Q3_DOWN_"+best:"GENERIC_ALLQ");
            System.setProperty("kai.cuda.q3k.down.specialized.maxAbs",String.format(Locale.ROOT,"%.9g",bestMa));System.setProperty("kai.cuda.q3k.down.specialized.maxRel",String.format(Locale.ROOT,"%.9g",bestMr));System.setProperty("kai.cuda.q3k.down.specialized.specialized.ms",String.format(Locale.ROOT,"%.6f",bestMs));System.setProperty("kai.cuda.q3k.down.specialized.generic.ms",String.format(Locale.ROOT,"%.6f",genericMs));System.setProperty("kai.cuda.q3k.down.specialized.gainPct",String.format(Locale.ROOT,"%.3f",gain));System.setProperty("kai.cuda.q3k.down.specialized.samples",Integer.toString(samples));
            if(bestNumerical)Q3_DOWN_CERTS.incrementAndGet();else Q3_DOWN_FAILS.incrementAndGet();String profileKey=KAICudaQuantKernelProfile.key(KAITensorType.Q3_K,down.rows(),down.cols(),"FFN_DOWN_V3_TOURNAMENT");KAICudaQuantKernelProfile.observe(profileKey,"Q3K_DOWN_"+best,bestMs,bestNumerical);if(selected)KAICudaQuantKernelProfile.recommend(profileKey,"Q3K_DOWN_"+best);System.setProperty("kai.cuda.q3k.down.specialized.profileKey",profileKey);
            System.out.printf(Locale.ROOT,"[KAI-CUDA-Q3K-DOWN-V3-TOURNAMENT] tensor=%s geometry=%dx%d samples=%d genericMedianMs=%.4f winner=%s winnerMedianMs=%.4f gainPct=%.3f minGainPct=%.3f NUMERICAL=%s SELECTED=%s incumbent=%s fairness=NOSYNC_PLUS_IDENTICAL_D2H%n",down.name(),down.rows(),down.cols(),samples,genericMs,best,bestMs,gain,minGain,bestNumerical?"PASS":"REJECT",selected,incumbent);
            publish();return selected;
        }catch(Throwable x){System.setProperty(prop,"false");System.setProperty("kai.cuda.q3k.down.specialized.selected","false");System.setProperty("kai.cuda.q3k.down.specialized.variant","GENERIC_ALLQ");Q3_DOWN_FAILS.incrementAndGet();System.setProperty("kai.cuda.q3k.down.specialized.unavailableReason",x.getClass().getSimpleName()+(x.getMessage()==null?"":":"+x.getMessage()));System.out.println("[KAI-CUDA-Q3K-DOWN-V3-TOURNAMENT] RESULT=UNAVAILABLE fallback=GENERIC_ALLQ reason="+x.getClass().getSimpleName());publish();return false;}
        finally{for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{genericOut,out,in})if(b!=null)try{b.close();}catch(Throwable ignored){}}
    }

    private void launchQ3Candidate(String candidate,PhoenixCudaBuffer resident,int rows,int cols,PhoenixCudaBuffer in,PhoenixCudaBuffer out,String op){
        switch(candidate){case "V2A_32"->ensureQ3DownV2().launchNoSync(PhoenixCudaQ3KDownV2.Variant.V2A_32,resident,rows,cols,in,out,op);case "V2B_128"->ensureQ3DownV2().launchNoSync(PhoenixCudaQ3KDownV2.Variant.V2B_128,resident,rows,cols,in,out,op);case "V2C_64_VEC4"->ensureQ3DownV2().launchNoSync(PhoenixCudaQ3KDownV2.Variant.V2C_64_VEC4,resident,rows,cols,in,out,op);case "V3A_32_VEC4"->ensureQ3DownV2().launchNoSync(PhoenixCudaQ3KDownV2.Variant.V3A_32_VEC4,resident,rows,cols,in,out,op);default->ensureQ3Down().launchNoSync(resident,rows,cols,in,out,op);}
    }

    /** V6.32.0 accelerated Q2 Q/K production gate. Each GQA geometry is
     * certified independently against CPU reference and generic All-Q. */
    boolean[] certifyQ2QK(KAILlamaWeightMatrix q,KAILlamaWeightMatrix k,PhoenixCudaBuffer rq,PhoenixCudaBuffer rk){
        boolean qs=certifyQ2Attention("q",q,rq),ks=certifyQ2Attention("k",k,rk);
        System.setProperty("kai.cuda.q2k.qk.shadow.measured","true");
        System.setProperty("kai.cuda.q2k.qk.production.q.selected",Boolean.toString(qs));
        System.setProperty("kai.cuda.q2k.qk.production.k.selected",Boolean.toString(ks));
        return new boolean[]{qs,ks};
    }
    private boolean certifyQ2Attention(String role,KAILlamaWeightMatrix m,PhoenixCudaBuffer resident){
        if(m==null||m.type()!=KAITensorType.Q2_K)return false;PhoenixCudaBuffer in=null,os=null,og=null;
        try{
            int checked=Math.min(m.rows(),Math.max(8,Integer.getInteger("kai.cuda.q2k.qk.probeRows",16)));
            int samples=Math.max(3,Integer.getInteger("kai.cuda.q2k.qk.abSamples",7));
            double minGain=Math.max(0,Double.parseDouble(System.getProperty("kai.cuda.q2k.qk.minGainPct","10.0")));
            float[] x=new float[m.cols()];for(int i=0;i<x.length;i++)x[i]=(float)Math.sin((i+31)*0.014);
            float[] ref=new float[checked];KAIAllQCodec.dotRows(KAITensorType.Q2_K,m.packedSegmentForCuda(),0,checked,m.cols(),x,ref);
            in=peer.upload(x);os=peer.allocateFloats(m.rows());og=peer.allocateFloats(m.rows());
            ensureQ2Ffn().launchNoSync(PhoenixCudaQ2KFFN.Variant.V2A_64,resident,m.rows(),m.cols(),in,os,"cuLaunchKernel(q2"+role+"-v2a-warm)");peer.download(os,m.rows());
            pack.matvecNoSyncHot(key(KAITensorType.Q2_K),resident,m.rows(),m.cols(),in,og,"cuLaunchKernel(q2"+role+"-generic-warm)");peer.download(og,m.rows());
            long[] sn=new long[samples],gn=new long[samples];float[] got=null;
            for(int i=0;i<samples;i++){
                if((i&1)==0){long t=System.nanoTime();ensureQ2Ffn().launchNoSync(PhoenixCudaQ2KFFN.Variant.V2A_64,resident,m.rows(),m.cols(),in,os,"cuLaunchKernel(q2"+role+"-v2a-ab)");got=peer.download(os,m.rows());sn[i]=System.nanoTime()-t;t=System.nanoTime();pack.matvecNoSyncHot(key(KAITensorType.Q2_K),resident,m.rows(),m.cols(),in,og,"cuLaunchKernel(q2"+role+"-generic-ab)");peer.download(og,m.rows());gn[i]=System.nanoTime()-t;}
                else {long t=System.nanoTime();pack.matvecNoSyncHot(key(KAITensorType.Q2_K),resident,m.rows(),m.cols(),in,og,"cuLaunchKernel(q2"+role+"-generic-ab)");peer.download(og,m.rows());gn[i]=System.nanoTime()-t;t=System.nanoTime();ensureQ2Ffn().launchNoSync(PhoenixCudaQ2KFFN.Variant.V2A_64,resident,m.rows(),m.cols(),in,os,"cuLaunchKernel(q2"+role+"-v2a-ab)");got=peer.download(os,m.rows());sn[i]=System.nanoTime()-t;}
            }
            double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(got[r]-ref[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));}
            boolean numerical=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);double sm=medianMs(sn),gm=medianMs(gn),gain=gm>0?(gm-sm)/gm*100:0;boolean selected=numerical&&gain>=minGain;
            String base="kai.cuda.q2k.qk.shadow."+role;System.setProperty(base+".v2a.ms",String.format(Locale.ROOT,"%.6f",sm));System.setProperty(base+".generic.ms",String.format(Locale.ROOT,"%.6f",gm));System.setProperty(base+".gainPct",String.format(Locale.ROOT,"%.3f",gain));System.setProperty(base+".numerical",Boolean.toString(numerical));System.setProperty(base+".selected",Boolean.toString(selected));
            if(numerical)Q2_ATTN_CERTS.incrementAndGet();else Q2_ATTN_FAILS.incrementAndGet();
            System.out.printf(Locale.ROOT,"[KAI-CUDA-Q2K-%s-CERT] tensor=%s geometry=%dx%d samples=%d v2aMs=%.4f genericMs=%.4f gainPct=%.3f minGainPct=%.3f maxAbs=%.9g maxRel=%.9g NUMERICAL=%s SELECTED=%s production=true fairness=NOSYNC_PLUS_IDENTICAL_D2H%n",role.toUpperCase(Locale.ROOT),m.name(),m.rows(),m.cols(),samples,sm,gm,gain,minGain,ma,mr,numerical?"PASS":"REJECT",selected);
            return selected;
        }catch(Throwable x){Q2_ATTN_FAILS.incrementAndGet();System.setProperty("kai.cuda.q2k.qk.shadow."+role+".selected","false");System.setProperty("kai.cuda.q2k.qk.shadow."+role+".error",x.getClass().getSimpleName());return false;}
        finally{for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{og,os,in})if(b!=null)try{b.close();}catch(Throwable ignored){}}
    }

    /** V6.32.0 Q3 Attn-O fresh numerical/performance gate. */
    boolean certifyQ3AttnO(KAILlamaWeightMatrix m,PhoenixCudaBuffer resident){
        if(m==null||m.type()!=KAITensorType.Q3_K||KAICudaMatrixDescriptor.role(m.name())!=KAICudaMatrixDescriptor.Role.ATTN_O)return false;PhoenixCudaBuffer in=null,os=null,og=null;try{int checked=Math.min(m.rows(),16),samples=Math.max(3,Integer.getInteger("kai.cuda.q3k.attnO.abSamples",7));double minGain=Math.max(0,Double.parseDouble(System.getProperty("kai.cuda.q3k.attnO.minGainPct","10.0")));float[] x=new float[m.cols()];for(int i=0;i<x.length;i++)x[i]=(float)Math.cos((i+41)*0.012);float[] ref=new float[checked];KAIAllQCodec.dotRows(KAITensorType.Q3_K,m.packedSegmentForCuda(),0,checked,m.cols(),x,ref);in=peer.upload(x);os=peer.allocateFloats(m.rows());og=peer.allocateFloats(m.rows());ensureQ3Down().launchNoSync(resident,m.rows(),m.cols(),in,os,"cuLaunchKernel(q3o-spec-warm)");peer.download(os,m.rows());pack.matvecNoSyncHot(key(KAITensorType.Q3_K),resident,m.rows(),m.cols(),in,og,"cuLaunchKernel(q3o-generic-warm)");peer.download(og,m.rows());long[] sn=new long[samples],gn=new long[samples];float[] got=null;for(int i=0;i<samples;i++){long t=System.nanoTime();ensureQ3Down().launchNoSync(resident,m.rows(),m.cols(),in,os,"cuLaunchKernel(q3o-spec-ab)");got=peer.download(os,m.rows());sn[i]=System.nanoTime()-t;t=System.nanoTime();pack.matvecNoSyncHot(key(KAITensorType.Q3_K),resident,m.rows(),m.cols(),in,og,"cuLaunchKernel(q3o-generic-ab)");peer.download(og,m.rows());gn[i]=System.nanoTime()-t;}double ma=0,mr=0;for(int r=0;r<checked;r++){double a=Math.abs(got[r]-ref[r]);ma=Math.max(ma,a);mr=Math.max(mr,a/(Math.abs(ref[r])+1e-5));}boolean numerical=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=2e-3||mr<=3e-3);double sm=medianMs(sn),gm=medianMs(gn),gain=gm>0?(gm-sm)/gm*100:0;boolean selected=numerical&&gain>=minGain;System.setProperty("kai.cuda.q3k.attnO.specialized.certified",Boolean.toString(numerical));System.setProperty("kai.cuda.q3k.attnO.specialized.selected",Boolean.toString(selected));System.setProperty("kai.cuda.q3k.attnO.specialized.ms",String.format(Locale.ROOT,"%.6f",sm));System.setProperty("kai.cuda.q3k.attnO.generic.ms",String.format(Locale.ROOT,"%.6f",gm));System.setProperty("kai.cuda.q3k.attnO.gainPct",String.format(Locale.ROOT,"%.3f",gain));System.setProperty("kai.cuda.q3k.attnO.shadow.measured","true");System.setProperty("kai.cuda.q3k.attnO.shadow.specialized.ms",String.format(Locale.ROOT,"%.6f",sm));System.setProperty("kai.cuda.q3k.attnO.shadow.generic.ms",String.format(Locale.ROOT,"%.6f",gm));System.setProperty("kai.cuda.q3k.attnO.shadow.gainPct",String.format(Locale.ROOT,"%.3f",gain));if(numerical)Q3_ATTNO_CERTS.incrementAndGet();else Q3_ATTNO_FAILS.incrementAndGet();System.out.printf(Locale.ROOT,"[KAI-CUDA-Q3K-ATTNO-CERT] tensor=%s geometry=%dx%d samples=%d specializedMedianMs=%.4f genericMedianMs=%.4f gainPct=%.3f minGainPct=%.3f NUMERICAL=%s SELECTED=%s fairness=NOSYNC_PLUS_IDENTICAL_D2H%n",m.name(),m.rows(),m.cols(),samples,sm,gm,gain,minGain,numerical?"PASS":"REJECT",selected);return selected;}catch(Throwable x){Q3_ATTNO_FAILS.incrementAndGet();System.setProperty("kai.cuda.q3k.attnO.specialized.selected","false");System.setProperty("kai.cuda.q3k.attnO.shadow.measured","false");return false;}finally{for(PhoenixCudaBuffer b:new PhoenixCudaBuffer[]{og,os,in})if(b!=null)try{b.close();}catch(Throwable ignored){}}
    }

    /** V6.32.0 fused Gate+Up production surface. V3 owns the pair only when
     * both weights are already model-wide Q2_FFN_SPECIALIZED V2 owners. */
    void pairFfnV3NoSync(KAILlamaWeightMatrix a,KAILlamaWeightMatrix b,PhoenixCudaBuffer ra,PhoenixCudaBuffer rb,
            PhoenixCudaBuffer in,PhoenixCudaBuffer outA,PhoenixCudaBuffer outB,String op){
        if(closed||a==null||b==null||a.type()!=KAITensorType.Q2_K||b.type()!=KAITensorType.Q2_K
                ||!Boolean.getBoolean("kai.cuda.q2k.ffn.v3.selected"))
            throw new IllegalStateException("Q2 FFN V3 pair unavailable");
        if(owner(a)!=BackendOwner.Q2_FFN_SPECIALIZED||owner(b)!=BackendOwner.Q2_FFN_SPECIALIZED){
            routingViolation("Q2_FFN_V3_OWNER",a,b);throw new IllegalStateException("Q2 FFN V3 ownership mismatch");
        }
        if(Q2_FFN_VARIANTS.get(a.name())==null||Q2_FFN_VARIANTS.get(b.name())==null){
            routingViolation("Q2_FFN_V3_BASELINE_VARIANT_MISSING",a,b);throw new IllegalStateException("Q2 FFN V3 fallback variant missing");
        }
        long t=System.nanoTime();
        try{
            ensureQ2Ffn().launchPairV3NoSync(ra,rb,a.rows(),a.cols(),in,outA,outB,op==null?"cuLaunchKernel(q2ffn-v3-pair64)":op);
            long ns=System.nanoTime()-t;Q2_FFN_V3_PAIR_DISPATCHES.incrementAndGet();Q2_FFN_V3_PAIR_LAUNCH_NS.addAndGet(ns);
            NOSYNC.get(KAITensorType.Q2_K).addAndGet(2L);LAUNCH_NS.get(KAITensorType.Q2_K).addAndGet(ns);DECODE_SPECIALIZED.get(KAITensorType.Q2_K).addAndGet(2L);
            noteRole(a,ns/2L);noteRole(b,ns-ns/2L);noteSpecializedRole(a);noteSpecializedRole(b);publish();
        }catch(Throwable specializedFailure){
            Q2_FFN_V3_RUNTIME_FALLBACKS.incrementAndGet();System.setProperty("kai.cuda.q2k.ffn.v3.selected","false");System.setProperty("kai.cuda.q2k.ffn.v3.runtimeFallback","true");
            abortIfCheckpointActive("q2-ffn-v3-pair",specializedFailure);
            // Outside a token-wide checkpoint, retain the already-certified V2
            // ownership and immediately fall back to the two independent winners.
            noSync(a,ra,in,outA,"cuLaunchKernel(q2ffn-v3-fallback-gate-v2)");
            noSync(b,rb,in,outB,"cuLaunchKernel(q2ffn-v3-fallback-up-v2)");
        }
    }

    boolean q2FfnPairV3Owner(KAILlamaWeightMatrix a,KAILlamaWeightMatrix b){
        return Boolean.getBoolean("kai.cuda.q2k.ffn.v3.selected")&&a!=null&&b!=null
                &&owner(a)==BackendOwner.Q2_FFN_SPECIALIZED&&owner(b)==BackendOwner.Q2_FFN_SPECIALIZED;
    }

    /** V6.32.0 exclusive Q2 Gate/Up pair surface. */
    void pairNoSync(KAILlamaWeightMatrix a,KAILlamaWeightMatrix b,PhoenixCudaBuffer ra,PhoenixCudaBuffer rb,
            PhoenixCudaBuffer in,PhoenixCudaBuffer outA,PhoenixCudaBuffer outB,String op){
        if(closed||a==null||b==null||a.type()!=KAITensorType.Q2_K||b.type()!=KAITensorType.Q2_K
                ||!Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.certified")
                ||!Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected"))
            throw new IllegalStateException("specialized Q2_K pair unavailable");
        if(owner(a)!=BackendOwner.Q2_GATEUP_SPECIALIZED||owner(b)!=BackendOwner.Q2_GATEUP_SPECIALIZED){
            routingViolation("Q2_PAIR_OWNER",a,b); throw new IllegalStateException("Q2 pair ownership mismatch");
        }
        long t=System.nanoTime();
        try {
            ensureQ2Pair().launchNoSync(ra,rb,a.rows(),a.cols(),in,outA,outB,op);
            long ns=System.nanoTime()-t;
            Q2_PAIR_DISPATCHES.incrementAndGet();Q2_PAIR_LAUNCH_NS.addAndGet(ns);
            NOSYNC.get(KAITensorType.Q2_K).addAndGet(2L);LAUNCH_NS.get(KAITensorType.Q2_K).addAndGet(ns);
            DECODE_SPECIALIZED.get(KAITensorType.Q2_K).addAndGet(2L);
            noteRole(a,ns/2L);noteRole(b,ns-ns/2L);noteSpecializedRole(a);noteSpecializedRole(b);publish();
        } catch (Throwable specializedFailure) {
            // V6.32.0: a CUDA failure inside an uncommitted token never falls
            // through to another GPU route in-place; exact CPU replay owns recovery.
            abortIfCheckpointActive("q2-gateup-pair-v1",specializedFailure);
            // Outside a checkpoint, fail open to generic after transferring ownership.
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.selected","false");
            System.setProperty("kai.cuda.q2k.gateUpPair.specialized.runtimeFallback","true");
            demoteOwners(BackendOwner.Q2_GATEUP_SPECIALIZED);
            noSync(a,ra,in,outA,"cuLaunchKernel(q2k-gate-fallback-allq)");
            noSync(b,rb,in,outB,"cuLaunchKernel(q2k-up-fallback-allq)");
        }
    }

    void noSync(KAILlamaWeightMatrix m,PhoenixCudaBuffer resident,PhoenixCudaBuffer in,PhoenixCudaBuffer out,String op){
        if(closed||!Boolean.getBoolean(certProp(m.type())))throw new IllegalStateException("All-Q resident type not certified: "+m.type());
        BackendOwner owner=owner(m);
        if(owner==BackendOwner.Q2_GATEUP_SPECIALIZED){
            routingViolation("GENERIC_SINGLE_ON_Q2_PAIR_OWNER",m,null);
            throw new IllegalStateException("specialized Q2 Gate/Up weight routed through single-matrix All-Q");
        }
        long t=System.nanoTime();
        if(owner==BackendOwner.Q2_FFN_SPECIALIZED && m.type()==KAITensorType.Q2_K
                && (KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.FFN_GATE
                    || KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.FFN_UP)) {
            PhoenixCudaQ2KFFN.Variant variant=Q2_FFN_VARIANTS.get(m.name());
            if(variant==null){routingViolation("Q2_FFN_VARIANT_MISSING",m,null);throw new IllegalStateException("Q2 FFN specialized variant missing");}
            try{ensureQ2Ffn().launchNoSync(variant,resident,m.rows(),m.cols(),in,out,op==null?"cuLaunchKernel(q2ffn-v2)":op+"-q2ffn-"+variant.name());long ns=System.nanoTime()-t;Q2_FFN_DISPATCHES.incrementAndGet();Q2_FFN_LAUNCH_NS.addAndGet(ns);NOSYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_SPECIALIZED.get(m.type()).incrementAndGet();noteRole(m,ns);noteSpecializedRole(m);publish();return;}catch(Throwable specializedFailure){Q2_FFN_RUNTIME_FALLBACKS.incrementAndGet();abortIfCheckpointActive("q2-ffn-v2-"+variant.name(),specializedFailure);Q2_FFN_VARIANTS.clear();System.setProperty("kai.cuda.q2k.ffn.gate.v2.selected","false");System.setProperty("kai.cuda.q2k.ffn.up.v2.selected","false");System.setProperty("kai.cuda.q2k.ffn.v3.selected","false");demoteOwners(BackendOwner.Q2_FFN_SPECIALIZED);t=System.nanoTime();owner=BackendOwner.ALLQ_GENERIC;}
        }
        if(owner==BackendOwner.Q2_ATTN_SPECIALIZED && m.type()==KAITensorType.Q2_K
                && (KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.ATTN_Q
                    || KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.ATTN_K)) {
            try{ensureQ2Ffn().launchNoSync(PhoenixCudaQ2KFFN.Variant.V2A_64,resident,m.rows(),m.cols(),in,out,op==null?"cuLaunchKernel(q2-attn-v2a)":op+"-q2attn-v2a");long ns=System.nanoTime()-t;Q2_ATTN_DISPATCHES.incrementAndGet();Q2_ATTN_LAUNCH_NS.addAndGet(ns);NOSYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_SPECIALIZED.get(m.type()).incrementAndGet();noteRole(m,ns);noteSpecializedRole(m);publish();return;}
            catch(Throwable failure){Q2_ATTN_RUNTIME_FALLBACKS.incrementAndGet();abortIfCheckpointActive("q2-attn-v2a",failure);System.setProperty("kai.cuda.q2k.qk.production.q.selected","false");System.setProperty("kai.cuda.q2k.qk.production.k.selected","false");demoteOwners(BackendOwner.Q2_ATTN_SPECIALIZED);owner=BackendOwner.ALLQ_GENERIC;t=System.nanoTime();}
        }
        if(m.type()==KAITensorType.Q3_K && KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.ATTN_O
                && Boolean.getBoolean("kai.cuda.q3k.attnO.specialized.selected")){
            if(owner!=BackendOwner.Q3_ATTNO_SPECIALIZED){routingViolation("Q3_ATTNO_OWNER",m,null);throw new IllegalStateException("Q3 Attn-O ownership mismatch");}
            try{ensureQ3Down().launchNoSync(resident,m.rows(),m.cols(),in,out,op==null?"cuLaunchKernel(q3k-attno-specialized)":op+"-q3attno-specialized");long ns=System.nanoTime()-t;Q3_ATTNO_DISPATCHES.incrementAndGet();Q3_ATTNO_LAUNCH_NS.addAndGet(ns);NOSYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_SPECIALIZED.get(m.type()).incrementAndGet();noteRole(m,ns);noteSpecializedRole(m);publish();return;}catch(Throwable failure){Q3_ATTNO_RUNTIME_FALLBACKS.incrementAndGet();abortIfCheckpointActive("q3-attn-o-specialized",failure);System.setProperty("kai.cuda.q3k.attnO.specialized.selected","false");demoteOwners(BackendOwner.Q3_ATTNO_SPECIALIZED);owner=BackendOwner.ALLQ_GENERIC;t=System.nanoTime();}
        }
        if(m.type()==KAITensorType.Q3_K
                && KAICudaMatrixDescriptor.role(m.name())==KAICudaMatrixDescriptor.Role.FFN_DOWN
                && Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected")) {
            if(owner!=BackendOwner.Q3_DOWN_SPECIALIZED){
                routingViolation("Q3_DOWN_OWNER",m,null); throw new IllegalStateException("Q3 Down ownership mismatch");
            }
            try {
                launchQ3Candidate(System.getProperty("kai.cuda.q3k.down.specialized.variant","V1_64"),resident,m.rows(),m.cols(),in,out,op==null?"cuLaunchKernel(q3k-down-specialized)":op+"-q3down-specialized");
                long ns=System.nanoTime()-t; Q3_DOWN_DISPATCHES.incrementAndGet(); Q3_DOWN_LAUNCH_NS.addAndGet(ns);
                NOSYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_SPECIALIZED.get(m.type()).incrementAndGet();noteRole(m,ns);noteSpecializedRole(m);publish(); return;
            } catch(Throwable specializedFailure) {
                Q3_DOWN_RUNTIME_FALLBACKS.incrementAndGet();
                abortIfCheckpointActive("q3-ffn-down-specialized",specializedFailure);
                System.setProperty("kai.cuda.q3k.down.specialized.selected","false");
                System.setProperty("kai.cuda.q3k.down.specialized.runtimeFallback","true");
                demoteOwners(BackendOwner.Q3_DOWN_SPECIALIZED);
                owner=BackendOwner.ALLQ_GENERIC;
                t=System.nanoTime();
            }
        }
        if(owner!=BackendOwner.ALLQ_GENERIC){
            routingViolation("GENERIC_OWNER_MISMATCH",m,null); throw new IllegalStateException("generic All-Q ownership mismatch");
        }
        pack.matvecNoSyncHot(key(m.type()),resident,m.rows(),m.cols(),in,out,op);long ns=System.nanoTime()-t;
        NOSYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);
        GENERIC_NOSYNC.get(m.type()).incrementAndGet();GENERIC_LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_GENERIC_NOSYNC.get(m.type()).incrementAndGet();
        noteRole(m,ns);noteGenericRole(m);publish();
    }
    void sync(KAILlamaWeightMatrix m,PhoenixCudaBuffer resident,PhoenixCudaBuffer in,PhoenixCudaBuffer out,String op){
        if(closed||!Boolean.getBoolean(certProp(m.type())))throw new IllegalStateException("All-Q resident type not certified: "+m.type());
        if(owner(m)!=BackendOwner.ALLQ_GENERIC){ routingViolation("GENERIC_SYNC_OWNER_MISMATCH",m,null); throw new IllegalStateException("generic sync ownership mismatch"); }
        long t=System.nanoTime();pack.matvecSyncHot(key(m.type()),resident,m.rows(),m.cols(),in,out,op);long ns=System.nanoTime()-t;
        SYNC.get(m.type()).incrementAndGet();LAUNCH_NS.get(m.type()).addAndGet(ns);GENERIC_SYNC.get(m.type()).incrementAndGet();GENERIC_LAUNCH_NS.get(m.type()).addAndGet(ns);DECODE_GENERIC_SYNC.get(m.type()).incrementAndGet();noteRole(m,ns);noteGenericRole(m);publish();
    }

    /**
     * V6.32.0 ownership is promoted model-wide, never only on the representative
     * tensor used by the A/B certification gate. Every decoder weight first
     * returns to ALLQ_GENERIC, then selected specialized roles atomically claim
     * every matching tensor in the quantization plan.
     */
    void configureOwners(KAICudaQuantizationPlan plan, boolean q2PairSelected, boolean q2QSelected, boolean q2KSelected, boolean q3DownSelected, boolean q3AttnOSelected, String q2GateV2, String q2UpV2) {
        if (plan == null) return;
        int generic = 0, q2 = 0, q2ffn = 0, q2attn = 0, q3 = 0, q3o = 0;
        synchronized (OWNERS) {
            for (KAICudaQuantizationPlan.Entry e : plan.entries()) {
                KAILlamaWeightMatrix m = e.matrix();
                if (!supports(m.type())) continue;
                BackendOwner next = BackendOwner.ALLQ_GENERIC;
                if (q2PairSelected && m.type() == KAITensorType.Q2_K
                        && (e.role() == KAICudaQuantizationPlan.Role.FFN_GATE
                            || e.role() == KAICudaQuantizationPlan.Role.FFN_UP)) {
                    next = BackendOwner.Q2_GATEUP_SPECIALIZED;
                    q2++;
                } else if (m.type()==KAITensorType.Q2_K && e.role()==KAICudaQuantizationPlan.Role.FFN_GATE && q2GateV2!=null && !"GENERIC_ALLQ".equals(q2GateV2)) {
                    next=BackendOwner.Q2_FFN_SPECIALIZED; q2ffn++; Q2_FFN_VARIANTS.put(m.name(),PhoenixCudaQ2KFFN.Variant.valueOf(q2GateV2));
                } else if (m.type()==KAITensorType.Q2_K && e.role()==KAICudaQuantizationPlan.Role.FFN_UP && q2UpV2!=null && !"GENERIC_ALLQ".equals(q2UpV2)) {
                    next=BackendOwner.Q2_FFN_SPECIALIZED; q2ffn++; Q2_FFN_VARIANTS.put(m.name(),PhoenixCudaQ2KFFN.Variant.valueOf(q2UpV2));
                } else if (q2QSelected && m.type()==KAITensorType.Q2_K && e.role()==KAICudaQuantizationPlan.Role.ATTN_Q) {
                    next=BackendOwner.Q2_ATTN_SPECIALIZED; q2attn++;
                } else if (q2KSelected && m.type()==KAITensorType.Q2_K && e.role()==KAICudaQuantizationPlan.Role.ATTN_K) {
                    next=BackendOwner.Q2_ATTN_SPECIALIZED; q2attn++;
                } else if (q3DownSelected && m.type() == KAITensorType.Q3_K
                        && e.role() == KAICudaQuantizationPlan.Role.FFN_DOWN) {
                    next = BackendOwner.Q3_DOWN_SPECIALIZED; q3++;
                } else if (q3AttnOSelected && m.type() == KAITensorType.Q3_K
                        && e.role() == KAICudaQuantizationPlan.Role.ATTN_O) {
                    next = BackendOwner.Q3_ATTNO_SPECIALIZED; q3o++;
                } else {
                    generic++;
                }
                OWNERS.put(m.name(), next);
            }
        }
        System.setProperty("kai.cuda.allq.owners.generic", Integer.toString(generic));
        System.setProperty("kai.cuda.allq.owners.q2GateUp", Integer.toString(q2));
        System.setProperty("kai.cuda.allq.owners.q2Ffn", Integer.toString(q2ffn));
        System.setProperty("kai.cuda.allq.owners.q2Attn", Integer.toString(q2attn));
        System.setProperty("kai.cuda.allq.owners.q3Down", Integer.toString(q3));
        System.setProperty("kai.cuda.allq.owners.q3AttnO", Integer.toString(q3o));
        publishOwnerCounts();
        System.setProperty("kai.cuda.allq.owners.configured", "true");
        System.setProperty("kai.cuda.allq.owners.authority", "MODEL_WIDE_QUANT_PLAN_ACCELERATED_V6.32.0");
        publish();
    }

    boolean genericOwner(KAILlamaWeightMatrix m) {
        return m != null && owner(m) == BackendOwner.ALLQ_GENERIC;
    }

    boolean q2PairOwner(KAILlamaWeightMatrix m) {
        return m != null && owner(m) == BackendOwner.Q2_GATEUP_SPECIALIZED;
    }

    boolean q2FfnOwner(KAILlamaWeightMatrix m) { return m != null && owner(m) == BackendOwner.Q2_FFN_SPECIALIZED; }
    boolean q2AttnOwner(KAILlamaWeightMatrix m) { return m != null && owner(m) == BackendOwner.Q2_ATTN_SPECIALIZED; }
    boolean q3DownOwner(KAILlamaWeightMatrix m) { return m != null && owner(m) == BackendOwner.Q3_DOWN_SPECIALIZED; }

    /**
     * Warm one All-Q matrix without violating production ownership. Specialized
     * owners first-touch their selected kernel; generic owners retain sync warmup.
     * Q2 pair members are intentionally deferred to the FFN pair warmup because
     * a single-matrix launch would violate ONE_WEIGHT_ONE_BACKEND.
     */
    /** V6.32.0 experimental true BatchN reuse4 for Q2_K/Q3_K prefill. */
    void prefillBatchNReuse4(KAILlamaWeightMatrix m, PhoenixCudaBuffer resident, int batch,
            PhoenixCudaBuffer vectors, PhoenixCudaBuffer output, String op){
        if(m==null||resident==null||vectors==null||output==null)throw new IllegalArgumentException("null mixed BatchN argument");
        if(m.type()!=KAITensorType.Q2_K&&m.type()!=KAITensorType.Q3_K)throw new IllegalArgumentException("mixed BatchN supports Q2_K/Q3_K only");
        if(!Boolean.getBoolean(certProp(m.type())))throw new IllegalStateException("All-Q type not certified: "+m.type());
        pack.matvecBatchNReuse4(key(m.type()),resident,m.rows(),m.cols(),batch,vectors,output,op);
    }

    /** V6.32.0 experimental true BatchN reuse8 for Q2_K/Q3_K prefill. */
    void prefillBatchNReuse8(KAILlamaWeightMatrix m, PhoenixCudaBuffer resident, int batch,
            PhoenixCudaBuffer vectors, PhoenixCudaBuffer output, String op){
        if(m==null||resident==null||vectors==null||output==null)throw new IllegalArgumentException("null mixed BatchN reuse8 argument");
        if(m.type()!=KAITensorType.Q2_K&&m.type()!=KAITensorType.Q3_K)throw new IllegalArgumentException("mixed BatchN reuse8 supports Q2_K/Q3_K only");
        if(!Boolean.getBoolean(certProp(m.type())))throw new IllegalStateException("All-Q type not certified: "+m.type());
        pack.matvecBatchNReuse8(key(m.type()),resident,m.rows(),m.cols(),batch,vectors,output,op);
    }

    boolean warmOwnerAware(KAILlamaWeightMatrix m, PhoenixCudaBuffer resident,
            PhoenixCudaBuffer in, PhoenixCudaBuffer out, String op) {
        BackendOwner o = owner(m);
        if (o == BackendOwner.Q2_GATEUP_SPECIALIZED) return false;
        if (o == BackendOwner.Q2_FFN_SPECIALIZED || o == BackendOwner.Q2_ATTN_SPECIALIZED || o == BackendOwner.Q3_DOWN_SPECIALIZED || o == BackendOwner.Q3_ATTNO_SPECIALIZED) {
            noSync(m, resident, in, out, op == null ? "cuLaunchKernel(warm-q3k-down-specialized)" : op);
            return true;
        }
        sync(m, resident, in, out, op);
        return true;
    }

    private synchronized PhoenixCudaQ2KPair ensureQ2Pair(){
        if(q2Pair==null) q2Pair=PhoenixCudaQ2KPair.openShared(peer);
        return q2Pair;
    }
    private synchronized PhoenixCudaQ2KFFN ensureQ2Ffn(){ if(q2Ffn==null)q2Ffn=PhoenixCudaQ2KFFN.openShared(peer);return q2Ffn; }
    private synchronized PhoenixCudaQ3KDown ensureQ3Down(){if(q3Down==null)q3Down=PhoenixCudaQ3KDown.openShared(peer);return q3Down;}
    private synchronized PhoenixCudaQ3KDownV2 ensureQ3DownV2(){if(q3DownV2==null)q3DownV2=PhoenixCudaQ3KDownV2.openShared(peer);return q3DownV2;}

    static void reset(){for(KAITensorType t:TYPES){CERTS.get(t).set(0);FAILS.get(t).set(0);NOSYNC.get(t).set(0);SYNC.get(t).set(0);LAUNCH_NS.get(t).set(0);GENERIC_NOSYNC.get(t).set(0);GENERIC_SYNC.get(t).set(0);GENERIC_LAUNCH_NS.get(t).set(0);DECODE_GENERIC_NOSYNC.get(t).set(0);DECODE_GENERIC_SYNC.get(t).set(0);DECODE_SPECIALIZED.get(t).set(0);System.clearProperty(certProp(t));}ROLE_DISPATCHES.clear();ROLE_LAUNCH_NS.clear();GENERIC_ROLE_PHYSICAL.clear();SPECIALIZED_ROLE_PHYSICAL.clear();clearRolePhysicalProperties();synchronized(OWNERS){OWNERS.clear();}ROUTING_VIOLATIONS.set(0);Q2_PAIR_CERTS.set(0);Q2_PAIR_FAILS.set(0);Q2_PAIR_DISPATCHES.set(0);Q2_PAIR_LAUNCH_NS.set(0);Q2_FFN_CERTS.set(0);Q2_FFN_FAILS.set(0);Q2_FFN_DISPATCHES.set(0);Q2_FFN_LAUNCH_NS.set(0);Q2_FFN_RUNTIME_FALLBACKS.set(0);Q2_FFN_V3_CERTS.set(0);Q2_FFN_V3_FAILS.set(0);Q2_FFN_V3_PAIR_DISPATCHES.set(0);Q2_FFN_V3_PAIR_LAUNCH_NS.set(0);Q2_FFN_V3_RUNTIME_FALLBACKS.set(0);Q2_ATTN_CERTS.set(0);Q2_ATTN_FAILS.set(0);Q2_ATTN_DISPATCHES.set(0);Q2_ATTN_LAUNCH_NS.set(0);Q2_ATTN_RUNTIME_FALLBACKS.set(0);Q2_FFN_VARIANTS.clear();for(String k:new String[]{"available","selected","decision","baseline","baseline.ms","pair.ms","gainPct","samples","maxAbs","maxRel","profileKey","runtimeFallback","unavailableReason"})System.clearProperty("kai.cuda.q2k.ffn.v3."+k);Q3_DOWN_CERTS.set(0);Q3_DOWN_FAILS.set(0);Q3_DOWN_DISPATCHES.set(0);Q3_DOWN_LAUNCH_NS.set(0);Q3_DOWN_RUNTIME_FALLBACKS.set(0);Q3_ATTNO_CERTS.set(0);Q3_ATTNO_FAILS.set(0);Q3_ATTNO_DISPATCHES.set(0);Q3_ATTNO_LAUNCH_NS.set(0);Q3_ATTNO_RUNTIME_FALLBACKS.set(0);System.clearProperty("kai.cuda.q2k.gateUpPair.specialized.certified");System.clearProperty("kai.cuda.q3k.down.specialized.certified");System.clearProperty("kai.cuda.q3k.down.specialized.selected");System.clearProperty("kai.cuda.q3k.down.specialized.variant");System.clearProperty("kai.cuda.q3k.attnO.specialized.certified");System.clearProperty("kai.cuda.q3k.attnO.specialized.selected");System.clearProperty("kai.cuda.q2k.qk.shadow.measured");System.clearProperty("kai.cuda.q2k.qk.production.q.selected");System.clearProperty("kai.cuda.q2k.qk.production.k.selected");System.setProperty("kai.cuda.allq.owners.configured","false");System.setProperty("kai.cuda.allq.owners.generic","0");System.setProperty("kai.cuda.allq.owners.q2GateUp","0");System.setProperty("kai.cuda.allq.owners.q2Ffn","0");System.setProperty("kai.cuda.allq.owners.q2Attn","0");System.setProperty("kai.cuda.allq.owners.q3Down","0");System.setProperty("kai.cuda.allq.owners.q3AttnO","0");publish();}
    static void beginMeasurementWindow(){for(KAITensorType t:TYPES){DECODE_GENERIC_NOSYNC.get(t).set(0);DECODE_GENERIC_SYNC.get(t).set(0);DECODE_SPECIALIZED.get(t).set(0);}GENERIC_ROLE_PHYSICAL.clear();SPECIALIZED_ROLE_PHYSICAL.clear();clearRolePhysicalProperties();ROUTING_VIOLATIONS.set(0);Q2_PAIR_DISPATCHES.set(0);Q2_PAIR_LAUNCH_NS.set(0);Q2_FFN_DISPATCHES.set(0);Q2_FFN_LAUNCH_NS.set(0);Q2_FFN_RUNTIME_FALLBACKS.set(0);Q2_FFN_V3_PAIR_DISPATCHES.set(0);Q2_FFN_V3_PAIR_LAUNCH_NS.set(0);Q2_FFN_V3_RUNTIME_FALLBACKS.set(0);Q2_ATTN_DISPATCHES.set(0);Q2_ATTN_LAUNCH_NS.set(0);Q2_ATTN_RUNTIME_FALLBACKS.set(0);Q3_DOWN_DISPATCHES.set(0);Q3_DOWN_LAUNCH_NS.set(0);Q3_DOWN_RUNTIME_FALLBACKS.set(0);Q3_ATTNO_DISPATCHES.set(0);Q3_ATTNO_LAUNCH_NS.set(0);Q3_ATTNO_RUNTIME_FALLBACKS.set(0);publish();}
    static void publish(){
        long no=0,sy=0,cert=0,fail=0;
        for(KAITensorType t:TYPES){
            String n=t.name().toLowerCase(Locale.ROOT);long a=NOSYNC.get(t).get(),b=SYNC.get(t).get();
            no+=a;sy+=b;cert+=CERTS.get(t).get();fail+=FAILS.get(t).get();
            System.setProperty("kai.cuda.allq."+n+".resident.noSync.dispatches",Long.toString(a));
            System.setProperty("kai.cuda.allq."+n+".resident.sync.dispatches",Long.toString(b));
            System.setProperty("kai.cuda.allq."+n+".resident.launch.ms",String.format(Locale.ROOT,"%.6f",LAUNCH_NS.get(t).get()/1e6));
            System.setProperty("kai.cuda.allq."+n+".generic.physical.noSync",Long.toString(GENERIC_NOSYNC.get(t).get()));
            System.setProperty("kai.cuda.allq."+n+".generic.physical.sync",Long.toString(GENERIC_SYNC.get(t).get()));
            System.setProperty("kai.cuda.allq."+n+".generic.physical.launch.ms",String.format(Locale.ROOT,"%.6f",GENERIC_LAUNCH_NS.get(t).get()/1e6));
            System.setProperty("kai.cuda.allq."+n+".decode.generic.noSync",Long.toString(DECODE_GENERIC_NOSYNC.get(t).get()));
            System.setProperty("kai.cuda.allq."+n+".decode.generic.sync",Long.toString(DECODE_GENERIC_SYNC.get(t).get()));
            System.setProperty("kai.cuda.allq."+n+".decode.specialized.physical",Long.toString(DECODE_SPECIALIZED.get(t).get()));
        }
        for(var e:ROLE_DISPATCHES.entrySet()) System.setProperty("kai.cuda.allq.role."+e.getKey()+".dispatches",Long.toString(e.getValue().get()));
        for(var e:ROLE_LAUNCH_NS.entrySet()) System.setProperty("kai.cuda.allq.role."+e.getKey()+".launch.ms",String.format(Locale.ROOT,"%.6f",e.getValue().get()/1e6));
        for(var e:GENERIC_ROLE_PHYSICAL.entrySet()) System.setProperty("kai.cuda.allq.role."+e.getKey()+".generic.physical",Long.toString(e.getValue().get()));
        for(var e:SPECIALIZED_ROLE_PHYSICAL.entrySet()) System.setProperty("kai.cuda.allq.role."+e.getKey()+".specialized.physical",Long.toString(e.getValue().get()));
        System.setProperty("kai.cuda.allq.resident.noSync.dispatches",Long.toString(no));
        System.setProperty("kai.cuda.allq.resident.sync.dispatches",Long.toString(sy));
        System.setProperty("kai.cuda.allq.resident.certifications",Long.toString(cert));
        System.setProperty("kai.cuda.allq.resident.certificationFailures",Long.toString(fail));
        System.setProperty("kai.cuda.allq.routingViolations",Long.toString(ROUTING_VIOLATIONS.get()));
        System.setProperty("kai.cuda.allq.physicalCounterSemantics","GENERIC_PHYSICAL_EXCLUDES_SPECIALIZED_Q2_ATTN_Q3_TOURNAMENT_ATTN_O_ROLE_COUNTS_V6.32.0");
        long q2GateGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q2_k.ffn_gate"),q2UpGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q2_k.ffn_up");
        long q2QGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q2_k.attn_q"),q2KGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q2_k.attn_k");
        long q3DownGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q3_k.ffn_down"),q3AttnOGeneric=roleCount(GENERIC_ROLE_PHYSICAL,"q3_k.attn_o");
        long q2GateSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q2_k.ffn_gate"),q2UpSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q2_k.ffn_up");
        long q2QSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q2_k.attn_q"),q2KSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q2_k.attn_k");
        long q3DownSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q3_k.ffn_down"),q3AttnOSpec=roleCount(SPECIALIZED_ROLE_PHYSICAL,"q3_k.attn_o");
        boolean q2Selected=Boolean.getBoolean("kai.cuda.q2k.gateUpPair.specialized.selected");
        boolean q2FfnGateSelected=Boolean.getBoolean("kai.cuda.q2k.ffn.gate.v2.selected"),q2FfnUpSelected=Boolean.getBoolean("kai.cuda.q2k.ffn.up.v2.selected");
        boolean q2QSelected=Boolean.getBoolean("kai.cuda.q2k.qk.production.q.selected"),q2KSelected=Boolean.getBoolean("kai.cuda.q2k.qk.production.k.selected");
        boolean q3Selected=Boolean.getBoolean("kai.cuda.q3k.down.specialized.selected");
        boolean q3AttnOSelected=Boolean.getBoolean("kai.cuda.q3k.attnO.specialized.selected");
        boolean q2Exclusive=((!q2Selected&& !q2FfnGateSelected && !q2FfnUpSelected) || ((!q2FfnGateSelected||q2GateGeneric==0)&&(!q2FfnUpSelected||q2UpGeneric==0)&&(!q2Selected||(q2GateGeneric==0&&q2UpGeneric==0))))
                &&(!q2QSelected||q2QGeneric==0)&&(!q2KSelected||q2KGeneric==0);
        boolean q3Exclusive=(!q3Selected||q3DownGeneric==0)&&(!q3AttnOSelected||q3AttnOGeneric==0);
        boolean exercised=(!q2Selected||(q2GateSpec>0&&q2UpSpec>0))&&(!q2FfnGateSelected||q2GateSpec>0)&&(!q2FfnUpSelected||q2UpSpec>0)
                &&(!q2QSelected||q2QSpec>0)&&(!q2KSelected||q2KSpec>0)&&(!q3Selected||q3DownSpec>0)&&(!q3AttnOSelected||q3AttnOSpec>0);
        String invariant=(ROUTING_VIOLATIONS.get()>0||!q2Exclusive||!q3Exclusive)?"FAIL":(exercised?"PASS":"PENDING");
        System.setProperty("kai.cuda.allq.routingInvariant.status",invariant);
        System.setProperty("kai.cuda.allq.routingInvariant.q2Exclusive",Boolean.toString(q2Exclusive));
        System.setProperty("kai.cuda.allq.routingInvariant.q3Exclusive",Boolean.toString(q3Exclusive));
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.certifications",Long.toString(Q2_PAIR_CERTS.get()));
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.certificationFailures",Long.toString(Q2_PAIR_FAILS.get()));
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.dispatches",Long.toString(Q2_PAIR_DISPATCHES.get()));
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.launch.ms",String.format(Locale.ROOT,"%.6f",Q2_PAIR_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q2k.gateUpPair.specialized.timing","HOST_ENQUEUE_NO_SYNC; COMPLETION_CHARGED_AT_DOWNSTREAM_FENCE");
        System.setProperty("kai.cuda.q2k.ffn.v2.certifications",Long.toString(Q2_FFN_CERTS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v2.certificationFailures",Long.toString(Q2_FFN_FAILS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v2.dispatches",Long.toString(Q2_FFN_DISPATCHES.get()));
        System.setProperty("kai.cuda.q2k.ffn.v2.launch.ms",String.format(Locale.ROOT,"%.6f",Q2_FFN_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q2k.ffn.v2.runtimeFallbacks",Long.toString(Q2_FFN_RUNTIME_FALLBACKS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v3.certifications",Long.toString(Q2_FFN_V3_CERTS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v3.certificationFailures",Long.toString(Q2_FFN_V3_FAILS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v3.pair.dispatches",Long.toString(Q2_FFN_V3_PAIR_DISPATCHES.get()));
        System.setProperty("kai.cuda.q2k.ffn.v3.pair.launch.ms",String.format(Locale.ROOT,"%.6f",Q2_FFN_V3_PAIR_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q2k.ffn.v3.runtimeFallbacks",Long.toString(Q2_FFN_V3_RUNTIME_FALLBACKS.get()));
        System.setProperty("kai.cuda.q2k.ffn.v3.timing","HOST_ENQUEUE_NO_SYNC; A_B_MEDIAN_INCLUDES_IDENTICAL_PAIR_D2H_FENCE");
        System.setProperty("kai.cuda.q2k.qk.production.certifications",Long.toString(Q2_ATTN_CERTS.get()));
        System.setProperty("kai.cuda.q2k.qk.production.certificationFailures",Long.toString(Q2_ATTN_FAILS.get()));
        System.setProperty("kai.cuda.q2k.qk.production.dispatches",Long.toString(Q2_ATTN_DISPATCHES.get()));
        System.setProperty("kai.cuda.q2k.qk.production.launch.ms",String.format(Locale.ROOT,"%.6f",Q2_ATTN_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q2k.qk.production.runtimeFallbacks",Long.toString(Q2_ATTN_RUNTIME_FALLBACKS.get()));
        System.setProperty("kai.cuda.q3k.down.specialized.certifications",Long.toString(Q3_DOWN_CERTS.get()));
        System.setProperty("kai.cuda.q3k.down.specialized.certificationFailures",Long.toString(Q3_DOWN_FAILS.get()));
        System.setProperty("kai.cuda.q3k.down.specialized.dispatches",Long.toString(Q3_DOWN_DISPATCHES.get()));
        System.setProperty("kai.cuda.q3k.down.specialized.launch.ms",String.format(Locale.ROOT,"%.6f",Q3_DOWN_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q3k.down.specialized.runtimeFallbacks",Long.toString(Q3_DOWN_RUNTIME_FALLBACKS.get()));
        System.setProperty("kai.cuda.q3k.down.specialized.timing","HOST_ENQUEUE_NO_SYNC; V2_TOURNAMENT_MEDIAN_IDENTICAL_D2H");
        System.setProperty("kai.cuda.q3k.attnO.specialized.certifications",Long.toString(Q3_ATTNO_CERTS.get()));
        System.setProperty("kai.cuda.q3k.attnO.specialized.certificationFailures",Long.toString(Q3_ATTNO_FAILS.get()));
        System.setProperty("kai.cuda.q3k.attnO.specialized.dispatches",Long.toString(Q3_ATTNO_DISPATCHES.get()));
        System.setProperty("kai.cuda.q3k.attnO.specialized.launch.ms",String.format(Locale.ROOT,"%.6f",Q3_ATTNO_LAUNCH_NS.get()/1e6));
        System.setProperty("kai.cuda.q3k.attnO.specialized.runtimeFallbacks",Long.toString(Q3_ATTNO_RUNTIME_FALLBACKS.get()));
        System.setProperty("kai.cuda.allq.resident.context","SHARED_MATVEC_PRODUCTION_CONTEXT_V6.32.0");
    }
    private static void clearRolePhysicalProperties(){
        for(KAITensorType t:TYPES) for(KAICudaMatrixDescriptor.Role r:KAICudaMatrixDescriptor.Role.values()){
            String k=t.name().toLowerCase(Locale.ROOT)+"."+r.name().toLowerCase(Locale.ROOT);
            System.setProperty("kai.cuda.allq.role."+k+".generic.physical","0");
            System.setProperty("kai.cuda.allq.role."+k+".specialized.physical","0");
        }
    }
    private static long roleCount(ConcurrentHashMap<String,AtomicLong> map,String key){AtomicLong v=map.get(key);return v==null?0:v.get();}
    private static void demoteOwners(BackendOwner target) {
        synchronized (OWNERS) {
            OWNERS.replaceAll((name, owner) -> owner == target ? BackendOwner.ALLQ_GENERIC : owner);
        }
        publishOwnerCounts();
    }

    private static void publishOwnerCounts() {
        int generic=0,q2=0,q2ffn=0,q2attn=0,q3=0,q3o=0;
        synchronized (OWNERS) {
            for (BackendOwner o : OWNERS.values()) {
                if (o == BackendOwner.Q2_GATEUP_SPECIALIZED) q2++;
                else if (o == BackendOwner.Q2_FFN_SPECIALIZED) q2ffn++;
                else if (o == BackendOwner.Q2_ATTN_SPECIALIZED) q2attn++;
                else if (o == BackendOwner.Q3_DOWN_SPECIALIZED) q3++;
                else if (o == BackendOwner.Q3_ATTNO_SPECIALIZED) q3o++;
                else generic++;
            }
        }
        System.setProperty("kai.cuda.allq.owners.generic", Integer.toString(generic));
        System.setProperty("kai.cuda.allq.owners.q2GateUp", Integer.toString(q2));
        System.setProperty("kai.cuda.allq.owners.q2Ffn", Integer.toString(q2ffn));
        System.setProperty("kai.cuda.allq.owners.q2Attn", Integer.toString(q2attn));
        System.setProperty("kai.cuda.allq.owners.q3Down", Integer.toString(q3));
        System.setProperty("kai.cuda.allq.owners.q3AttnO", Integer.toString(q3o));
    }

    private static BackendOwner owner(KAILlamaWeightMatrix m){ synchronized(OWNERS){ return OWNERS.getOrDefault(m.name(),BackendOwner.ALLQ_GENERIC); } }
    private static void routingViolation(String reason,KAILlamaWeightMatrix a,KAILlamaWeightMatrix b){
        ROUTING_VIOLATIONS.incrementAndGet();
        System.setProperty("kai.cuda.allq.routingViolation.last",reason+":"+(a==null?"":a.name())+(b==null?"":"+"+b.name()));
        System.out.println("[KAI-CUDA-ROUTING-VIOLATION] reason="+reason+" a="+(a==null?"":a.name())+" b="+(b==null?"":b.name()));
    }
    private static void noteGenericRole(KAILlamaWeightMatrix m){ String k=m.type().name().toLowerCase(Locale.ROOT)+"."+KAICudaMatrixDescriptor.role(m.name()).name().toLowerCase(Locale.ROOT);GENERIC_ROLE_PHYSICAL.computeIfAbsent(k,x->new AtomicLong()).incrementAndGet(); }
    private static void noteSpecializedRole(KAILlamaWeightMatrix m){ String k=m.type().name().toLowerCase(Locale.ROOT)+"."+KAICudaMatrixDescriptor.role(m.name()).name().toLowerCase(Locale.ROOT);SPECIALIZED_ROLE_PHYSICAL.computeIfAbsent(k,x->new AtomicLong()).incrementAndGet(); }
    private static void noteRole(KAILlamaWeightMatrix m,long ns){
        String role=KAICudaMatrixDescriptor.role(m.name()).name().toLowerCase(Locale.ROOT);
        String k=m.type().name().toLowerCase(Locale.ROOT)+"."+role;
        ROLE_DISPATCHES.computeIfAbsent(k,x->new AtomicLong()).incrementAndGet();
        ROLE_LAUNCH_NS.computeIfAbsent(k,x->new AtomicLong()).addAndGet(ns);
    }
    void publishRoleCostRanking(KAICudaQuantizationPlan plan){
        if(plan==null)return;
        java.util.ArrayList<String> ranked=new java.util.ArrayList<>();
        addRoleCost(ranked,"q3_down",parseMs("kai.cuda.q3k.down.specialized.specialized.ms"),countRole(plan,KAICudaQuantizationPlan.Role.FFN_DOWN,KAITensorType.Q3_K));
        addRoleCost(ranked,"q2_gate",selectedQ2Ms("gate"),countRole(plan,KAICudaQuantizationPlan.Role.FFN_GATE,KAITensorType.Q2_K));
        addRoleCost(ranked,"q2_up",selectedQ2Ms("up"),countRole(plan,KAICudaQuantizationPlan.Role.FFN_UP,KAITensorType.Q2_K));
        addRoleCost(ranked,Boolean.getBoolean("kai.cuda.q2k.qk.production.q.selected")?"q2_q":"q2_q_generic",parseMs(Boolean.getBoolean("kai.cuda.q2k.qk.production.q.selected")?"kai.cuda.q2k.qk.shadow.q.v2a.ms":"kai.cuda.q2k.qk.shadow.q.generic.ms"),countRole(plan,KAICudaQuantizationPlan.Role.ATTN_Q,KAITensorType.Q2_K));
        addRoleCost(ranked,Boolean.getBoolean("kai.cuda.q2k.qk.production.k.selected")?"q2_k":"q2_k_generic",parseMs(Boolean.getBoolean("kai.cuda.q2k.qk.production.k.selected")?"kai.cuda.q2k.qk.shadow.k.v2a.ms":"kai.cuda.q2k.qk.shadow.k.generic.ms"),countRole(plan,KAICudaQuantizationPlan.Role.ATTN_K,KAITensorType.Q2_K));
        double o=Boolean.getBoolean("kai.cuda.q3k.attnO.specialized.selected")?parseMs("kai.cuda.q3k.attnO.specialized.ms"):parseMs("kai.cuda.q3k.attnO.generic.ms");
        addRoleCost(ranked,"q3_attn_o",o,countRole(plan,KAICudaQuantizationPlan.Role.ATTN_O,KAITensorType.Q3_K));
        ranked.sort((a,b)->Double.compare(projected(b),projected(a)));
        System.setProperty("kai.cuda.roleCost.ranking",String.join(";",ranked));
        System.setProperty("kai.cuda.roleCost.authority","PHYSICAL_AB_MEDIAN_X_MODEL_ROLE_COUNT_V6.32.0");
    }
    private static void addRoleCost(java.util.List<String> out,String role,double ms,int count){if(!Double.isFinite(ms)||ms<=0||count<=0)return;double projected=ms*count;System.setProperty("kai.cuda.roleCost."+role+".msPerMatrix",String.format(Locale.ROOT,"%.6f",ms));System.setProperty("kai.cuda.roleCost."+role+".projectedMsPerToken",String.format(Locale.ROOT,"%.3f",projected));out.add(role+"="+String.format(Locale.ROOT,"%.3f",projected)+"ms");}
    private static double projected(String s){int a=s.indexOf('=');int b=s.lastIndexOf("ms");try{return Double.parseDouble(s.substring(a+1,b));}catch(Throwable x){return 0;}}
    private static double parseMs(String k){try{return Double.parseDouble(System.getProperty(k,"0"));}catch(Throwable x){return 0;}}
    private static double selectedQ2Ms(String role){String v=System.getProperty("kai.cuda.q2k.ffn."+role+".v2.decision","GENERIC_ALLQ");String suffix="V2A_64".equals(v)?"v2a.ms":"V2B_128".equals(v)?"v2b.ms":"V2C_32".equals(v)?"v2c.ms":"generic.ms";return parseMs("kai.cuda.q2k.ffn."+role+".v2."+suffix);}
    private static int countRole(KAICudaQuantizationPlan plan,KAICudaQuantizationPlan.Role role,KAITensorType type){int n=0;for(KAICudaQuantizationPlan.Entry e:plan.entries())if(e.role()==role&&e.matrix().type()==type)n++;return n;}

    private static double medianMs(long[] ns){long[] c=ns.clone();Arrays.sort(c);int n=c.length;if(n==0)return Double.NaN;double v=(n&1)==1?c[n/2]:(c[n/2-1]+c[n/2])/2.0;return v/1e6;}
    private static void abortIfCheckpointActive(String stage,Throwable failure){
        if(!KAICudaAttentionGqaRuntime.tokenCheckpointInFlight())return;
        String detail=failure==null||failure.getMessage()==null?"":": "+failure.getMessage();
        KAICudaAttentionGqaRuntime.abortTokenForCudaFailure(stage+detail,failure);
        throw new KAICudaTokenCheckpointAbortException(stage+" failed; replay current token on CPU",failure);
    }
    private static EnumMap<KAITensorType,AtomicLong> map(){EnumMap<KAITensorType,AtomicLong> m=new EnumMap<>(KAITensorType.class);for(KAITensorType t:TYPES)m.put(t,new AtomicLong());return m;}
    @Override public synchronized void close(){if(closed)return;closed=true;if(q2Pair!=null)try{q2Pair.close();}catch(Throwable ignored){}if(q2Ffn!=null)try{q2Ffn.close();}catch(Throwable ignored){}if(q3Down!=null)try{q3Down.close();}catch(Throwable ignored){}if(q3DownV2!=null)try{q3DownV2.close();}catch(Throwable ignored){}pack.close();}
}
