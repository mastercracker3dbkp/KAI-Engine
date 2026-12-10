package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaAllQ;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.EnumMap;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 CUDA candidate/runtime for every pure GGML Q* format that is not
 * already owned by the optimized Q4_K/Q6_K runtime. Each quantizer is gated
 * independently on the first real tensor. Any failure disables only that type
 * and immediately returns to its CPU codec.
 */
public final class KAICudaAllQRuntime implements AutoCloseable {
    private static final KAITensorType[] TYPES = {
        KAITensorType.Q4_0, KAITensorType.Q4_1, KAITensorType.Q5_0, KAITensorType.Q5_1,
        KAITensorType.Q8_0, KAITensorType.Q8_1, KAITensorType.Q2_K, KAITensorType.Q3_K,
        KAITensorType.Q5_K, KAITensorType.Q8_K, KAITensorType.IQ4_NL, KAITensorType.IQ4_XS
    };
    private static final EnumMap<KAITensorType, AtomicLong> EXEC = counters();
    private static final EnumMap<KAITensorType, AtomicLong> FALLBACK = counters();
    private static final EnumMap<KAITensorType, AtomicLong> KERNEL_NS = counters();
    private static volatile KAICudaAllQRuntime INSTANCE;
    private static boolean shutdownHook;

    private final PhoenixCudaAllQ cuda;
    private final IdentityHashMap<KAILlamaWeightMatrix, Long> resident = new IdentityHashMap<>();
    private final IdentityHashMap<KAILlamaWeightMatrix, Long> residentBytes = new IdentityHashMap<>();
    private final Map<Long, Workspace> workspaces = new java.util.HashMap<>();
    private boolean closed;

    private KAICudaAllQRuntime(){ cuda=PhoenixCudaAllQ.open(); }

    static boolean supported(KAITensorType t){
        return switch(t){
            case Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q8_1,Q2_K,Q3_K,Q5_K,Q8_K,IQ4_NL,IQ4_XS -> true;
            default -> false;
        };
    }

    static boolean execute(KAILlamaWeightMatrix m,float[] x,float[] y){
        if(!Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))) return false;
        if(m==null||!supported(m.type())||x==null||y==null
                || KAICudaAttentionGqaRuntime.recoveryTokenActive()) return false;
        if(!Boolean.getBoolean("kai.cuda.driver.certified") || Boolean.getBoolean("kai.cuda.production.failed")) return false;
        try{
            if(!certifyIfNeeded(m)) return false;
            return instance().executeLocked(m,x,y);
        }catch(Throwable t){
            FALLBACK.get(m.type()).incrementAndGet();
            System.setProperty(typeProp(m.type()),"false");
            System.out.println("[KAI-CUDA-ALLQ] type="+m.type()+" RESULT=FALLBACK tensor="+m.name()+" reason="+root(t));
            publish();
            return false;
        }
    }

    static boolean executeBatch(KAILlamaWeightMatrix m, float[][] vectors, float[][] output) {
        if (!Boolean.parseBoolean(System.getProperty("kai.llm.cuda.enabled", "true"))) return false;
        if (m == null || !supported(m.type()) || vectors == null || output == null || output.length != vectors.length
                || KAICudaAttentionGqaRuntime.recoveryTokenActive()) return false;
        if (!Boolean.getBoolean("kai.cuda.driver.certified") || Boolean.getBoolean("kai.cuda.production.failed")) return false;
        try {
            if (!certifyIfNeeded(m)) return false;
            for (int b = 0; b < vectors.length; b++) {
                if (vectors[b] == null || vectors[b].length != m.cols() || output[b] == null || output[b].length != m.rows()) return false;
                instance().executeLocked(m, vectors[b], output[b]);
            }
            return true;
        } catch (Throwable t) {
            FALLBACK.get(m.type()).incrementAndGet();
            System.setProperty(typeProp(m.type()), "false");
            publish();
            return false;
        }
    }

    private static synchronized boolean certifyIfNeeded(KAILlamaWeightMatrix m){
        String p=typeProp(m.type()); String v=System.getProperty(p);
        if("true".equals(v)) return true; if("false".equals(v)) return false;
        try{
            int rows=Math.min(m.rows(),Math.max(4,Integer.getInteger("kai.cuda.allq.probeRows",8)));
            float[] x=new float[m.cols()];
            for(int i=0;i<x.length;i++) x[i]=(float)(Math.sin((i+1)*0.017)*0.4+Math.cos((i+3)*0.011)*0.2);
            float[] ref=new float[rows];
            MemorySegment packed=m.packedSegmentForCuda();
            KAIAllQCodec.dotRows(m.type(),packed,0,rows,m.cols(),x,ref);
            float[] got=new float[m.rows()];
            long t0=System.nanoTime(); instance().executeRaw(m,x,got); double gpu=(System.nanoTime()-t0)/1e6;
            double maxAbs=0,maxRel=0; for(int r=0;r<rows;r++){double a=Math.abs(got[r]-ref[r]);maxAbs=Math.max(maxAbs,a);maxRel=Math.max(maxRel,a/(Math.abs(ref[r])+1e-5));}
            boolean ok=Double.isFinite(maxAbs) && (maxAbs<=2e-3 || maxRel<=3e-3);
            System.setProperty(p,Boolean.toString(ok));
            System.setProperty("kai.cuda.allq."+m.type().name().toLowerCase()+".probe.maxAbs",Double.toString(maxAbs));
            System.out.printf("[KAI-CUDA-ALLQ-PROBE] type=%s tensor=%s geometry=%dx%d rowsChecked=%d gpuMs=%.4f maxAbs=%.9g maxRel=%.9g RESULT=%s authority=%s%n",
                    m.type(),m.name(),m.rows(),m.cols(),rows,gpu,maxAbs,maxRel,ok?"PASS":"REJECT",ok?"GPU_WITH_CPU_FAILOVER":"CPU_ONLY");
            publish(); return ok;
        }catch(Throwable t){
            System.setProperty(p,"false"); FALLBACK.get(m.type()).incrementAndGet();
            System.out.println("[KAI-CUDA-ALLQ-PROBE] type="+m.type()+" RESULT=UNAVAILABLE reason="+root(t)+" authority=CPU_ONLY");
            publish(); return false;
        }
    }

    private synchronized boolean executeLocked(KAILlamaWeightMatrix m,float[] x,float[] y){
        if(x.length!=m.cols()||y.length!=m.rows()) throw new IllegalArgumentException("all-Q shape mismatch");
        executeRaw(m,x,y); EXEC.get(m.type()).incrementAndGet(); publish(); return true;
    }

    private synchronized void executeRaw(KAILlamaWeightMatrix m,float[] x,float[] y){
        if(closed)throw new IllegalStateException("all-Q runtime closed");
        long w=ensureResident(m); Workspace ws=workspace(m.rows(),m.cols());
        cuda.copyFrom(x,ws.x,ws.hostX); long k=System.nanoTime();
        cuda.matvec(kernelKey(m.type()),w,m.rows(),m.cols(),ws.x,ws.y);
        KERNEL_NS.get(m.type()).addAndGet(System.nanoTime()-k); cuda.copyTo(ws.y,y,ws.hostY);
    }

    private long ensureResident(KAILlamaWeightMatrix m){
        Long p=resident.get(m); if(p!=null)return p;
        MemorySegment src=m.packedSegmentForCuda(); long addr=cuda.upload(src); resident.put(m,addr); residentBytes.put(m,src.byteSize()); return addr;
    }
    private Workspace workspace(int rows,int cols){
        long key=((long)rows<<32)|(cols&0xffffffffL); Workspace w=workspaces.get(key);if(w!=null)return w;
        w=new Workspace(cols,rows);workspaces.put(key,w);return w;
    }

    private static String kernelKey(KAITensorType t){return switch(t){
        case Q4_0->"q4_0";case Q4_1->"q4_1";case Q5_0->"q5_0";case Q5_1->"q5_1";case Q8_0->"q8_0";case Q8_1->"q8_1";
        case Q2_K->"q2k";case Q3_K->"q3k";case Q5_K->"q5k";case Q8_K->"q8k";
        case IQ4_NL->"iq4_nl";case IQ4_XS->"iq4_xs";default->throw new IllegalArgumentException("not all-Q type "+t);};}
    private static String typeProp(KAITensorType t){return "kai.cuda.allq."+t.name().toLowerCase()+".certified";}

    public static void resetForNewModel(){closeInstance();for(var c:EXEC.values())c.set(0);for(var c:FALLBACK.values())c.set(0);for(var c:KERNEL_NS.values())c.set(0);for(KAITensorType t:TYPES)System.clearProperty(typeProp(t));publish();}
    static void publish(){for(KAITensorType t:TYPES){String n=t.name().toLowerCase();System.setProperty("kai.cuda.allq."+n+".executions",Long.toString(EXEC.get(t).get()));System.setProperty("kai.cuda.allq."+n+".fallbacks",Long.toString(FALLBACK.get(t).get()));System.setProperty("kai.cuda.allq."+n+".kernel.ms",String.format(java.util.Locale.ROOT,"%.6f",KERNEL_NS.get(t).get()/1e6));}}
    private static EnumMap<KAITensorType,AtomicLong> counters(){EnumMap<KAITensorType,AtomicLong> m=new EnumMap<>(KAITensorType.class);for(KAITensorType t:TYPES)m.put(t,new AtomicLong());return m;}
    private static synchronized KAICudaAllQRuntime instance(){if(INSTANCE==null){INSTANCE=new KAICudaAllQRuntime();if(!shutdownHook){Runtime.getRuntime().addShutdownHook(new Thread(KAICudaAllQRuntime::closeInstance,"KAI-CUDA-ALLQ-Shutdown"));shutdownHook=true;}}return INSTANCE;}
    private static synchronized void closeInstance(){if(INSTANCE!=null){try{INSTANCE.close();}catch(Throwable ignored){}INSTANCE=null;}}
    private static String root(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+":"+String.valueOf(r.getMessage());}

    private final class Workspace implements AutoCloseable{
        final Arena arena=Arena.ofShared();final MemorySegment hostX,hostY;final long x,y;
        Workspace(int cols,int rows){hostX=arena.allocate((long)cols*4,4);hostY=arena.allocate((long)rows*4,4);x=cuda.allocFloats(cols);y=cuda.allocFloats(rows);}
        public void close(){try{cuda.free(x);}catch(Throwable ignored){}try{cuda.free(y);}catch(Throwable ignored){}arena.close();}
    }
    public synchronized void close(){if(closed)return;closed=true;for(Workspace w:workspaces.values())try{w.close();}catch(Throwable ignored){}for(long p:resident.values())try{cuda.free(p);}catch(Throwable ignored){}resident.clear();workspaces.clear();cuda.close();}
}
