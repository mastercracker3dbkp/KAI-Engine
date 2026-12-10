package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Certifies v6.48.0 deterministic host-RAM eviction across CPU/GPU residents. */
public final class KAIModelEvictionPolicySelfTest {
    private KAIModelEvictionPolicySelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home");
        String oldInstance=System.getProperty("kai.instance.id");
        String oldNode=System.getProperty("kai.node.id");
        Path tmp=Files.createTempDirectory("kai-eviction-policy-selftest-");
        KAINodeRuntime runtime=null;
        List<KAIModelLease> leases=new ArrayList<>();
        KAIModelUse busyUse=null;
        try {
            System.setProperty("kai.home",tmp.toString());
            System.setProperty("kai.instance.id","kai-eviction-owner");
            System.setProperty("kai.node.id","node-eviction-policy-selftest");
            runtime=KAINodeRuntime.start();

            Entry oldLow=create(tmp,runtime,leases,"old-low.gguf",200,0,false,true);
            Thread.sleep(8L);
            Entry newLow=create(tmp,runtime,leases,"new-low.gguf",300,0,false,true);
            Thread.sleep(8L);
            Entry high=create(tmp,runtime,leases,"high-priority.gguf",700,50,false,true);
            Entry pinned=create(tmp,runtime,leases,"pinned.gguf",900,-100,true,true);
            Entry noEvict=create(tmp,runtime,leases,"no-evict.gguf",900,-100,false,false);
            Entry gpu=create(tmp,runtime,leases,"gpu.gguf",900,100,false,true);
            gpu.lease.markState(KAIModelResidencyState.GPU_RESIDENT);
            Entry busy=create(tmp,runtime,leases,"busy.gguf",900,-100,false,true);
            busyUse=busy.lease.beginTask();

            KAIModelEvictionPlan plan=KAIModelEvictionPolicy.planForRam(450,null);
            if(!plan.satisfiable())throw new AssertionError("450-byte plan should be satisfiable: "+plan);
            if(plan.candidates().size()!=2)throw new AssertionError("expected 2 candidates: "+plan);
            if(!plan.candidates().get(0).modelKey().id().equals(oldLow.key.id()))throw new AssertionError("old LRU low-priority model must rank first: "+plan);
            if(!plan.candidates().get(1).modelKey().id().equals(newLow.key.id()))throw new AssertionError("newer low-priority model must rank second: "+plan);
            if(plan.releasableBytes()!=500L)throw new AssertionError("unexpected releasable bytes: "+plan.releasableBytes());
            if(plan.eligibleCount()!=4)throw new AssertionError("CPU and GPU idle evictable host residents should be eligible: "+plan.eligibleCount());

            KAIModelEvictionPlan excluding=KAIModelEvictionPolicy.planForRam(500,oldLow.key);
            if(excluding.candidates().stream().anyMatch(c->c.modelKey().id().equals(oldLow.key.id())))throw new AssertionError("required model must never be an eviction candidate");
            if(excluding.candidates().isEmpty()||!excluding.candidates().get(0).modelKey().id().equals(newLow.key.id()))throw new AssertionError("exclusion should promote next eligible model: "+excluding);

            KAIModelEvictionPlan impossible=KAIModelEvictionPolicy.planForRam(5_000,null);
            if(impossible.satisfiable())throw new AssertionError("oversized request must be unsatisfied");
            if(impossible.candidates().size()!=4)throw new AssertionError("unsatisfied plan should expose all eligible candidates: "+impossible);
            if(!impossible.candidates().get(2).modelKey().id().equals(high.key.id()))throw new AssertionError("higher-priority model should rank after all priority=0 candidates: "+impossible);
            if(!impossible.candidates().get(3).modelKey().id().equals(gpu.key.id()))throw new AssertionError("GPU resident host mapping must be RAM-evictable and respect priority ordering: "+impossible);

            if(KAIModelEvictionPolicy.planForRam(0,null).candidates().size()!=0)throw new AssertionError("zero pressure should require no candidates");

            System.out.println("[KAI-MODEL-EVICTION-POLICY-SELFTEST] PASS eligible="+plan.eligibleCount()+" selected="+plan.candidates().size()+" version="+KAIVersion.VERSION);
        } finally {
            if(busyUse!=null)busyUse.close();
            for(int i=leases.size()-1;i>=0;i--)try{leases.get(i).close();}catch(Exception ignored){}
            if(runtime!=null)runtime.close();
            restore("kai.home",oldHome);restore("kai.instance.id",oldInstance);restore("kai.node.id",oldNode);
        }
    }

    private static Entry create(Path tmp,KAINodeRuntime runtime,List<KAIModelLease> leases,String name,int bytes,int priority,boolean pinned,boolean evictable)throws Exception{
        Path file=tmp.resolve(name);
        Files.write(file,new byte[bytes]);
        KAIModelKey key=KAIModelKey.of("LLM_GGUF",file);
        KAIModelLease lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow();
        leases.add(lease);
        lease.markState(KAIModelResidencyState.CPU_RESIDENT);
        lease.configureEvictionPolicy(pinned,evictable,priority);
        return new Entry(key,lease);
    }

    private record Entry(KAIModelKey key,KAIModelLease lease){}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
