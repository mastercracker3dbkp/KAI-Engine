package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;

/** Certifies bounded recovery of an idle owner stuck in LOADING_GPU. */
public final class KAIStaleLoadingOwnerRecoverySelfTest {
    private KAIStaleLoadingOwnerRecoverySelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys={"kai.home","kai.instance.id","kai.node.id","kai.model.loading.stale.ms"};
        String[] old=new String[keys.length];
        for(int i=0;i<keys.length;i++) old[i]=System.getProperty(keys[i]);
        Path root=Files.createTempDirectory("kai-stale-loading-owner-");
        KAINodeRuntime runtime=null; KAIModelLease lease=null; KAIModelRuntimeRegistry.Registration reg=null;
        try {
            System.setProperty("kai.home",root.toString());
            System.setProperty("kai.instance.id","kai-stale-loading-test");
            System.setProperty("kai.node.id","node-stale-loading-test");
            System.setProperty("kai.model.loading.stale.ms","5000");
            Path model=root.resolve("stale.gguf"); Files.writeString(model,"stale-owner");
            runtime=KAINodeRuntime.start();
            KAIModelKey key=KAIModelKey.of("LLM_GGUF",model);
            lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow();
            lease.markPlacement(new KAIModelPlacementDecision(KAIModelPlacement.GPU,0,"TEST",key.size(),key.size(),0,0,0,0,"SELFTEST"));
            AtomicBoolean unloaded=new AtomicBoolean(false);
            reg=KAIModelRuntimeRegistry.register(lease,()->unloaded.set(true));
            check(!KAIModelRuntimeRegistry.evictStaleLoadingLocal(key.id()),"healthy LOADING owner must not be evicted before threshold");
            Thread.sleep(5100L);
            check(KAIModelRuntimeRegistry.evictStaleLoadingLocal(key.id()),"stale LOADING owner must be recovered");
            check(unloaded.get(),"stale owner cleanup callback must run");
            check(!lease.isOpen(),"stale owner lease must close");
            check(KAIModelResidencyManager.find(key).isEmpty(),"stale owner metadata must disappear");
            System.out.println("[KAI-STALE-LOADING-OWNER-SELFTEST] PASS version="+KAIVersion.VERSION);
        } finally {
            if(reg!=null) try{reg.close();}catch(Throwable ignored){}
            if(lease!=null && lease.isOpen()) try{lease.close();}catch(Throwable ignored){}
            if(runtime!=null) try{runtime.close();}catch(Throwable ignored){}
            for(int i=0;i<keys.length;i++) restore(keys[i],old[i]);
        }
    }
    private static void check(boolean ok,String msg){if(!ok)throw new AssertionError(msg);}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
