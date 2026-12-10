package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;

/** Certifies V6.43.0 live usage counters and eviction-policy metadata. */
public final class KAIModelUsageSelfTest {
    private KAIModelUsageSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home");
        String oldInstance=System.getProperty("kai.instance.id");
        String oldNode=System.getProperty("kai.node.id");
        Path tmp=Files.createTempDirectory("kai-model-usage-selftest-");
        KAINodeRuntime runtime=null; KAIModelLease lease=null;
        try {
            System.setProperty("kai.home",tmp.toString());
            System.setProperty("kai.instance.id","kai-usage-owner");
            System.setProperty("kai.node.id","node-usage-selftest");
            Path model=tmp.resolve("usage-model.gguf"); Files.writeString(model,"usage-model");
            runtime=KAINodeRuntime.start();
            KAIModelKey key=KAIModelKey.of("LLM_GGUF",model);
            lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow();
            lease.markState(KAIModelResidencyState.CPU_RESIDENT);

            assertSnapshot(key,0,0,0,true,false,true,0);
            long before=KAIModelResidencyManager.find(key).orElseThrow().lastUsedEpochMs();
            try(KAIModelUse task=lease.beginTask(); KAIModelUse session=lease.beginSession(); KAIModelUse remote=lease.beginRemoteTask()) {
                KAIModelResidency r=KAIModelResidencyManager.find(key).orElseThrow();
                if(r.activeTasks()!=2||r.activeSessions()!=1||r.activeConsumers()!=1)throw new AssertionError("active usage mismatch: "+r);
                if(r.canEvict())throw new AssertionError("active model must not be evictable");
                if(r.totalTasks()!=2||r.totalSessions()!=1||r.totalConsumers()!=1)throw new AssertionError("totals mismatch");
                if(r.lastUsedEpochMs()<before)throw new AssertionError("lastUsed moved backwards");
            }
            KAIModelResidency idle=KAIModelResidencyManager.find(key).orElseThrow();
            if(!idle.idle()||!idle.canEvict())throw new AssertionError("idle default model should be eviction candidate: "+idle);

            lease.configureEvictionPolicy(true,true,100);
            assertSnapshot(key,0,0,0,false,true,true,100);
            lease.configureEvictionPolicy(false,false,50);
            assertSnapshot(key,0,0,0,false,false,false,50);
            lease.configureEvictionPolicy(false,true,-5);
            assertSnapshot(key,0,0,0,true,false,true,-5);

            lease.markState(KAIModelResidencyState.EVICTING);
            if(KAIModelResidencyManager.find(key).orElseThrow().state()!=KAIModelResidencyState.EVICTING)throw new AssertionError("EVICTING not persisted");
            lease.markState(KAIModelResidencyState.EVICTED);
            if(KAIModelResidencyManager.find(key).orElseThrow().state()!=KAIModelResidencyState.EVICTED)throw new AssertionError("EVICTED not persisted");

            System.out.println("[KAI-MODEL-USAGE-SELFTEST] PASS model="+key.id()+" version="+KAIVersion.VERSION);
        } finally {
            if(lease!=null)lease.close();
            if(runtime!=null)runtime.close();
            restore("kai.home",oldHome);restore("kai.instance.id",oldInstance);restore("kai.node.id",oldNode);
        }
    }

    private static void assertSnapshot(KAIModelKey key,int tasks,int sessions,int consumers,boolean canEvict,boolean pinned,boolean evictable,int priority){
        KAIModelResidency r=KAIModelResidencyManager.find(key).orElseThrow();
        if(r.activeTasks()!=tasks||r.activeSessions()!=sessions||r.activeConsumers()!=consumers)throw new AssertionError("usage mismatch: "+r);
        if(r.canEvict()!=canEvict||r.pinned()!=pinned||r.evictable()!=evictable||r.priority()!=priority)throw new AssertionError("eviction policy mismatch: "+r);
    }
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
