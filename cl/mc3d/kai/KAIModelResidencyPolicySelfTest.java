package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Certifies v6.48.0 model-type-neutral CACHED/PINNED/TRANSIENT policy. */
public final class KAIModelResidencyPolicySelfTest {
    private KAIModelResidencyPolicySelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home"), oldInstance=System.getProperty("kai.instance.id"),
                oldNode=System.getProperty("kai.node.id"), oldDefault=System.getProperty("kai.model.retention.default");
        String oldKokoro=System.getProperty("kai.model.retention.kind.KOKORO");
        String oldWhisper=System.getProperty("kai.model.retention.kind.WHISPER_GGML");
        Path tmp=Files.createTempDirectory("kai-generic-residency-selftest-");
        KAINodeRuntime runtime=null; List<KAIModelLease> leases=new ArrayList<>();
        try {
            System.setProperty("kai.home",tmp.toString());
            System.setProperty("kai.instance.id","generic-residency-selftest");
            System.setProperty("kai.node.id","node-generic-residency-selftest");
            System.setProperty("kai.model.retention.default","CACHED");
            System.setProperty("kai.model.retention.kind.KOKORO","PINNED");
            System.setProperty("kai.model.retention.kind.WHISPER_GGML","TRANSIENT");
            runtime=KAINodeRuntime.start();

            Entry llm=create(tmp,runtime,leases,"LLM_GGUF","llm.gguf",256);
            Entry kokoro=create(tmp,runtime,leases,"KOKORO","kokoro.bin",512);
            Entry whisper=create(tmp,runtime,leases,"WHISPER_GGML","whisper.bin",384);

            check(llm.lease.retentionMode()==KAIModelRetentionMode.CACHED,"LLM default cached");
            check(llm.lease.retainOnHandleClose()&&!llm.lease.pinned()&&llm.lease.canEvict(),"cached semantics");
            check(kokoro.lease.retentionMode()==KAIModelRetentionMode.PINNED,"Kokoro pinned by kind");
            check(kokoro.lease.retainOnHandleClose()&&kokoro.lease.pinned()&&!kokoro.lease.canEvict(),"pinned semantics");
            check(whisper.lease.retentionMode()==KAIModelRetentionMode.TRANSIENT,"Whisper transient by kind");
            check(!whisper.lease.retainOnHandleClose()&&whisper.lease.canEvict(),"transient semantics");
            check(KAIModelResidencyManager.find(kokoro.key).orElseThrow().retentionMode()==KAIModelRetentionMode.PINNED,
                    "retention persisted in owner metadata");

            // ID policy must override kind/default without any model-family special case.
            String idKey="kai.model.retention.id."+llm.key.id();
            String oldId=System.getProperty(idKey);
            try {
                System.setProperty(idKey,"PINNED");
                KAIModelResidencyPolicy.Decision d=KAIModelResidencyPolicy.resolve(llm.key);
                check(d.mode()==KAIModelRetentionMode.PINNED,"id override");
            } finally { restore(idKey,oldId); }

            KAIModelEvictionPlan plan=KAIModelEvictionPolicy.planForRam(600,null);
            check(plan.candidates().stream().noneMatch(c->c.modelKey().id().equals(kokoro.key.id())),"pinned excluded from RAM eviction");
            check(plan.candidates().stream().anyMatch(c->c.modelKey().id().equals(llm.key.id())),"cached eligible");
            check(plan.candidates().stream().anyMatch(c->c.modelKey().id().equals(whisper.key.id())),"transient eligible");

            System.out.println("[KAI-GENERIC-RESIDENCY-SELFTEST] PASS version="+KAIVersion.VERSION
                    +" llm="+llm.lease.retentionMode()+" kokoro="+kokoro.lease.retentionMode()
                    +" whisper="+whisper.lease.retentionMode());
        } finally {
            for(int i=leases.size()-1;i>=0;i--)try{leases.get(i).close();}catch(Exception ignored){}
            if(runtime!=null)runtime.close();
            restore("kai.home",oldHome); restore("kai.instance.id",oldInstance); restore("kai.node.id",oldNode);
            restore("kai.model.retention.default",oldDefault); restore("kai.model.retention.kind.KOKORO",oldKokoro);
            restore("kai.model.retention.kind.WHISPER_GGML",oldWhisper);
        }
    }

    private static Entry create(Path tmp,KAINodeRuntime runtime,List<KAIModelLease> leases,String kind,String name,int bytes)throws Exception{
        Path file=tmp.resolve(name); Files.write(file,new byte[bytes]);
        KAIModelKey key=KAIModelKey.of(kind,file); KAIModelLease lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow();
        leases.add(lease); lease.markState(KAIModelResidencyState.CPU_RESIDENT); return new Entry(key,lease);
    }
    private record Entry(KAIModelKey key,KAIModelLease lease){}
    private static void check(boolean ok,String what){if(!ok)throw new AssertionError(what);}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
