package cl.mc3d.kai;

import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** Headless certification for real CPU/RAM eviction and admission. */
public final class KAIModelEvictionExecutorSelfTest {
    private KAIModelEvictionExecutorSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home"), oldInstance=System.getProperty("kai.instance.id"), oldNode=System.getProperty("kai.node.id");
        String oldFree=System.getProperty("kai.ram.freeBytes.override"), oldTotal=System.getProperty("kai.ram.totalBytes.override"), oldMargin=System.getProperty("kai.model.ram.safetyMarginBytes");
        String oldSystem=System.getProperty("kai.model.ram.systemReserveBytes"), oldOperational=System.getProperty("kai.model.ram.operationalReserveBytes"), oldEmergency=System.getProperty("kai.model.ram.emergencyReserveBytes");
        Path root=Files.createTempDirectory("kai-eviction-exec-");
        try {
            System.setProperty("kai.home",root.toString()); System.setProperty("kai.instance.id","kai-evict-test"); System.setProperty("kai.node.id","node-evict-test");
            System.setProperty("kai.ram.freeBytes.override","0"); System.setProperty("kai.ram.totalBytes.override",Long.toString(1024L*1024L*1024L)); System.setProperty("kai.model.ram.safetyMarginBytes","0");
            System.setProperty("kai.model.ram.systemReserveBytes","0"); System.setProperty("kai.model.ram.operationalReserveBytes","0"); System.setProperty("kai.model.ram.emergencyReserveBytes","0");
            KAIHome.initialize(); KAINodeRuntime runtime=KAINodeRuntime.start();

            Path candidateFile=root.resolve("candidate.gguf"); sparse(candidateFile,64L*1024L*1024L);
            Path requiredFile=root.resolve("required.gguf"); sparse(requiredFile,32L*1024L*1024L);
            KAIModelKey candidate=KAIModelKey.of("LLM_GGUF",candidateFile), required=KAIModelKey.of("LLM_GGUF",requiredFile);
            KAIModelLease lease=KAIModelResidencyManager.tryAcquire(candidate,runtime).orElseThrow();
            lease.markPlacement(cpu(candidate)); lease.markState(KAIModelResidencyState.CPU_RESIDENT);
            AtomicBoolean unloaded=new AtomicBoolean(false);
            KAIModelRuntimeRegistry.Registration registration=KAIModelRuntimeRegistry.register(lease,()->unloaded.set(true));

            KAIResourceManager.RamAdmission admission=KAIResourceManager.ensureHostRam(required,Files.size(requiredFile));
            check(admission.evictionNeeded(),"eviction should be needed");
            check(admission.admitted(),"required model should be admitted after eviction");
            check(unloaded.get(),"owner unload callback did not execute");
            check(!lease.isOpen(),"evicted lease should release OS lock");
            check(Files.isRegularFile(KAIModelResidencyManager.residencyHome(candidate).resolve("eviction.properties")),"eviction audit missing");
            registration.close();

            // Certify authenticated V2 owner-side eviction command as well.
            Path remoteFile=root.resolve("remote.bin"); sparse(remoteFile,8L*1024L*1024L);
            KAIModelKey remoteKey=KAIModelKey.of("TEST_RESOURCE",remoteFile);
            KAIModelLease remoteLease=KAIModelResidencyManager.tryAcquire(remoteKey,runtime).orElseThrow();
            remoteLease.markPlacement(cpu(remoteKey)); remoteLease.markState(KAIModelResidencyState.CPU_RESIDENT);
            AtomicBoolean remoteUnloaded=new AtomicBoolean(false);
            final KAILocalResourceServer[] holder=new KAILocalResourceServer[1];
            KAIModelRuntimeRegistry.Registration remoteReg=KAIModelRuntimeRegistry.register(remoteLease,()->{remoteUnloaded.set(true); if(holder[0]!=null)holder[0].close();});
            holder[0]=KAILocalResourceServer.start(remoteLease,req->KAILocalResourceResponse.ok(req,Map.of(),new byte[0],runtime.instanceId(),runtime.runtimeId(),0));
            KAIModelResidency owner=KAIModelResidencyManager.find(remoteKey).orElseThrow();
            check(KAILocalResourceClient.requestCpuEviction(owner),"V2 eviction command not accepted");
            long deadline=System.nanoTime()+5_000_000_000L;
            while(!remoteUnloaded.get()&&System.nanoTime()<deadline)Thread.sleep(10);
            check(remoteUnloaded.get(),"V2 owner unload did not execute");
            remoteReg.close();

            // Certify the textual LLM V1 control path used by GGUF owners.
            Path llmFile=root.resolve("llm-owner.gguf"); sparse(llmFile,8L*1024L*1024L);
            KAIModelKey llmKey=KAIModelKey.of("LLM_GGUF",llmFile);
            KAIModelLease llmLease=KAIModelResidencyManager.tryAcquire(llmKey,runtime).orElseThrow();
            llmLease.markPlacement(cpu(llmKey)); llmLease.markState(KAIModelResidencyState.CPU_RESIDENT);
            AtomicBoolean llmUnloaded=new AtomicBoolean(false);
            final KAILocalModelServer[] llmServer=new KAILocalModelServer[1];
            KAIModelRuntimeRegistry.Registration llmReg=KAIModelRuntimeRegistry.register(llmLease,()->{llmUnloaded.set(true);if(llmServer[0]!=null)llmServer[0].close();});
            llmServer[0]=KAILocalModelServer.start(llmLease,req->new KAILocalInferenceResponse(req.requestId(),true,"ok","",runtime.instanceId(),runtime.runtimeId(),0));
            KAIModelResidency llmOwner=KAIModelResidencyManager.find(llmKey).orElseThrow();
            check(KAILocalModelClient.requestCpuEviction(llmOwner),"V1 LLM eviction command not accepted");
            deadline=System.nanoTime()+5_000_000_000L;
            while(!llmUnloaded.get()&&System.nanoTime()<deadline)Thread.sleep(10);
            check(llmUnloaded.get(),"V1 LLM owner unload did not execute");
            llmReg.close();

            System.out.println("[KAI-MODEL-EVICTION-EXECUTOR-SELFTEST] PASS version="+KAIVersion.VERSION);
        } finally {
            try { KAINodeRuntime cur=KAINodeRuntime.current(); if(cur!=null)cur.close(); } catch(Throwable ignored){}
            restore("kai.home",oldHome);restore("kai.instance.id",oldInstance);restore("kai.node.id",oldNode);restore("kai.ram.freeBytes.override",oldFree);restore("kai.ram.totalBytes.override",oldTotal);restore("kai.model.ram.safetyMarginBytes",oldMargin);restore("kai.model.ram.systemReserveBytes",oldSystem);restore("kai.model.ram.operationalReserveBytes",oldOperational);restore("kai.model.ram.emergencyReserveBytes",oldEmergency);
        }
    }

    private static KAIModelPlacementDecision cpu(KAIModelKey key){return new KAIModelPlacementDecision(KAIModelPlacement.CPU,0,"",key.size(),0,0,0,0,0,"SELFTEST");}
    private static void sparse(Path path,long bytes)throws Exception{try(FileChannel ch=FileChannel.open(path,StandardOpenOption.CREATE,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)){if(bytes>0){ch.position(bytes-1);ch.write(java.nio.ByteBuffer.wrap(new byte[]{0}));}}}
    private static void check(boolean value,String message){if(!value)throw new AssertionError(message);}
    private static void restore(String key,String value){if(value==null)System.clearProperty(key);else System.setProperty(key,value);}
}
