package cl.mc3d.kai;

import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Iteration-5 certification of model-type-neutral residency under a sequential
 * VL -> LLM -> Kokoro style working set. The test proves that PINNED residency
 * remains protected while an idle CACHED GPU resident can be fully reclaimed
 * for host-RAM admission of the next model in the chain.
 */
public final class KAIMultimodelResidencyChainSelfTest {
    private KAIMultimodelResidencyChainSelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys={"kai.home","kai.instance.id","kai.node.id",
                "kai.ram.freeBytes.override","kai.ram.totalBytes.override",
                "kai.model.ram.systemReserveBytes","kai.model.ram.operationalReserveBytes",
                "kai.model.ram.emergencyReserveBytes","kai.model.ram.safetyMarginBytes",
                "kai.model.retention.default","kai.model.retention.kind.LLAMA_VLM_GGUF",
                "kai.model.retention.kind.LLM_GGUF"};
        String[] old=new String[keys.length]; for(int i=0;i<keys.length;i++)old[i]=System.getProperty(keys[i]);
        Path root=Files.createTempDirectory("kai-e2e-residency-chain-");
        KAINodeRuntime runtime=null;
        List<KAIModelLease> leases=new ArrayList<>();
        List<KAIModelRuntimeRegistry.Registration> registrations=new ArrayList<>();
        try {
            System.setProperty("kai.home",root.toString());
            System.setProperty("kai.instance.id","kai-e2e-residency-chain");
            System.setProperty("kai.node.id","node-e2e-residency-chain");
            System.setProperty("kai.ram.totalBytes.override",Long.toString(8L<<30));
            System.setProperty("kai.ram.freeBytes.override",Long.toString(1L<<30));
            System.setProperty("kai.model.ram.systemReserveBytes",Long.toString(256L<<20));
            System.setProperty("kai.model.ram.operationalReserveBytes",Long.toString(256L<<20));
            System.setProperty("kai.model.ram.emergencyReserveBytes",Long.toString(128L<<20));
            System.setProperty("kai.model.ram.safetyMarginBytes",Long.toString(128L<<20));
            System.setProperty("kai.model.retention.default","CACHED");
            System.setProperty("kai.model.retention.kind.LLAMA_VLM_GGUF","PINNED");
            System.setProperty("kai.model.retention.kind.LLM_GGUF","CACHED");

            KAIHome.initialize(); runtime=KAINodeRuntime.start();
            Entry vl=create(root,runtime,leases,"LLAMA_VLM_GGUF","vision-language.gguf",3L<<30,true);
            Entry llm=create(root,runtime,leases,"LLM_GGUF","reasoning.gguf",2L<<30,true);
            Path kokoroFile=root.resolve("kokoro.bin"); sparse(kokoroFile,1L<<30);
            KAIModelKey kokoro=KAIModelKey.of("KOKORO",kokoroFile);

            check(vl.lease.retentionMode()==KAIModelRetentionMode.PINNED,"VL must be pinned");
            check(!vl.lease.canEvict(),"pinned VL must be protected");
            check(llm.lease.retentionMode()==KAIModelRetentionMode.CACHED&&llm.lease.canEvict(),"LLM must be cached/evictable");

            AtomicBoolean llmUnloaded=new AtomicBoolean(false);
            registrations.add(KAIModelRuntimeRegistry.register(llm.lease,()->llmUnloaded.set(true)));

            KAIModelEvictionPlan preview=KAIModelEvictionPolicy.planForRam(512L<<20,kokoro);
            check(preview.candidates().stream().noneMatch(c->c.modelKey().id().equals(vl.key.id())),"pinned VL leaked into RAM eviction plan");
            check(preview.candidates().stream().anyMatch(c->c.modelKey().id().equals(llm.key.id())),"cached LLM missing from RAM eviction plan");

            KAIResourceManager.RamAdmission admission=KAIResourceManager.ensureHostRam(kokoro,kokoro.size());
            check(admission.evictionNeeded()&&admission.admitted(),"Kokoro must be admitted after reclaim");
            check(llmUnloaded.get()&&!llm.lease.isOpen(),"cached LLM GPU resident must be fully evicted under host-RAM pressure");
            check(vl.lease.isOpen()&&vl.lease.state()==KAIModelResidencyState.GPU_RESIDENT,"pinned VL must remain resident");
            check(admission.eviction()!=null&&admission.eviction().evictedModelIds().contains(llm.key.id()),"eviction audit missing cached LLM");

            KAINodeResourceSnapshot snapshot=KAINodeResourceSnapshot.capture(0);
            check(snapshot.pinnedModels()>=1,"snapshot must retain pinned model accounting");
            check(snapshot.reclaimableHostModelBytes()==0L,"only pinned model should remain after cached LLM eviction");

            System.out.println("[KAI-E2E-MULTIMODEL-RESIDENCY-SELFTEST] PASS version="+KAIVersion.VERSION
                    +" chain=VL->LLM->KOKORO pinnedVlProtected=true cachedLlmEvicted=true kokoroAdmitted=true");
        } finally {
            for(int i=registrations.size()-1;i>=0;i--)try{registrations.get(i).close();}catch(Throwable ignored){}
            for(int i=leases.size()-1;i>=0;i--)try{if(leases.get(i).isOpen())leases.get(i).close();}catch(Throwable ignored){}
            if(runtime!=null)try{runtime.close();}catch(Throwable ignored){}
            for(int i=0;i<keys.length;i++)restore(keys[i],old[i]);
        }
    }

    private static Entry create(Path root,KAINodeRuntime runtime,List<KAIModelLease> leases,
            String kind,String name,long bytes,boolean gpu)throws Exception{
        Path file=root.resolve(name); sparse(file,bytes); KAIModelKey key=KAIModelKey.of(kind,file);
        KAIModelLease lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow(); leases.add(lease);
        if(gpu){lease.markPlacement(new KAIModelPlacementDecision(KAIModelPlacement.GPU,0,"TEST",bytes,bytes,0,8L<<30,0,0,"SELFTEST"));lease.markState(KAIModelResidencyState.GPU_RESIDENT);}
        else {lease.markPlacement(KAIModelPlacementPolicy.cpuFallback(key,0,"SELFTEST"));lease.markState(KAIModelResidencyState.CPU_RESIDENT);}
        return new Entry(key,lease);
    }
    private static void sparse(Path p,long bytes)throws Exception{try(FileChannel c=FileChannel.open(p,StandardOpenOption.CREATE,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)){if(bytes>0){c.position(bytes-1);c.write(ByteBuffer.wrap(new byte[]{0}));}}}
    private static void check(boolean value,String message){if(!value)throw new AssertionError(message);}
    private static void restore(String key,String value){if(value==null)System.clearProperty(key);else System.setProperty(key,value);}
    private record Entry(KAIModelKey key,KAIModelLease lease){}
}
