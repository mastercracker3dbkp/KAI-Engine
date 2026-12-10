package cl.mc3d.kai;

import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** Headless certification of GPU -> CPU -> EVICTED hierarchy and VRAM admission. */
public final class KAIModelVramDemotionSelfTest {
    private KAIModelVramDemotionSelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys={"kai.home","kai.instance.id","kai.node.id","kai.ram.freeBytes.override","kai.ram.totalBytes.override",
                "kai.model.ram.safetyMarginBytes","kai.model.ram.systemReserveBytes","kai.model.ram.operationalReserveBytes","kai.model.ram.emergencyReserveBytes",
                "kai.cuda.memory.freeBytes.override","kai.cuda.memory.totalBytes.override",
                "kai.model.vram.minRuntimeOverheadBytes","kai.model.vram.runtimeOverheadRatio","kai.model.vram.safetyMarginBytes"};
        String[] old=new String[keys.length]; for(int i=0;i<keys.length;i++)old[i]=System.getProperty(keys[i]);
        Path root=Files.createTempDirectory("kai-vram-demotion-");
        try {
            System.setProperty("kai.home",root.toString()); System.setProperty("kai.instance.id","kai-vram-test"); System.setProperty("kai.node.id","node-vram-test");
            System.setProperty("kai.ram.freeBytes.override",Long.toString(2L*1024*1024*1024)); System.setProperty("kai.ram.totalBytes.override",Long.toString(4L*1024*1024*1024));
            System.setProperty("kai.model.ram.safetyMarginBytes","0");
            System.setProperty("kai.model.ram.systemReserveBytes","0"); System.setProperty("kai.model.ram.operationalReserveBytes","0"); System.setProperty("kai.model.ram.emergencyReserveBytes","0");
            System.setProperty("kai.cuda.memory.freeBytes.override","0"); System.setProperty("kai.cuda.memory.totalBytes.override",Long.toString(2L*1024*1024*1024));
            System.setProperty("kai.model.vram.minRuntimeOverheadBytes","0"); System.setProperty("kai.model.vram.runtimeOverheadRatio","0"); System.setProperty("kai.model.vram.safetyMarginBytes","0");
            KAIHome.initialize(); KAINodeRuntime runtime=KAINodeRuntime.start();

            Path gpuFile=root.resolve("gpu-idle.gguf"); sparse(gpuFile,64L*1024*1024);
            Path requiredFile=root.resolve("required.gguf"); sparse(requiredFile,16L*1024*1024);
            KAIModelKey gpuKey=KAIModelKey.of("LLM_GGUF",gpuFile), required=KAIModelKey.of("LLM_GGUF",requiredFile);
            KAIModelLease gpuLease=KAIModelResidencyManager.tryAcquire(gpuKey,runtime).orElseThrow();
            gpuLease.markPlacement(gpu(gpuKey)); gpuLease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean demoted=new AtomicBoolean(false), evicted=new AtomicBoolean(false);
            KAIModelRuntimeRegistry.Registration reg=KAIModelRuntimeRegistry.register(gpuLease,()->evicted.set(true),()->demoted.set(true));

            KAIModelEvictionPlan plan=KAIModelEvictionPolicy.planForVram(8L*1024*1024,required);
            check(plan.satisfiable()&&!plan.candidates().isEmpty(),"VRAM plan should select idle GPU model");
            KAIModelEvictionResult result=KAIModelEvictionExecutor.execute(plan);
            check(result.satisfied(),"VRAM reclaim should satisfy pressure");
            check(demoted.get()&&!evicted.get(),"candidate should demote before full eviction");
            check(gpuLease.isOpen()&&gpuLease.state()==KAIModelResidencyState.CPU_RESIDENT,"demotion must preserve lease as CPU_RESIDENT");
            check(Files.isRegularFile(KAIModelResidencyManager.residencyHome(gpuKey).resolve("demotion.properties")),"demotion audit missing");
            reg.close(); gpuLease.close();

            // Runtime without demoter falls back to full GPU eviction.
            Path noDemoteFile=root.resolve("gpu-no-demoter.gguf"); sparse(noDemoteFile,32L*1024*1024);
            KAIModelKey noDemoteKey=KAIModelKey.of("LLM_GGUF",noDemoteFile);
            KAIModelLease noDemoteLease=KAIModelResidencyManager.tryAcquire(noDemoteKey,runtime).orElseThrow();
            noDemoteLease.markPlacement(gpu(noDemoteKey)); noDemoteLease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean fullEvicted=new AtomicBoolean(false);
            KAIModelRuntimeRegistry.Registration noDemoteReg=KAIModelRuntimeRegistry.register(noDemoteLease,()->fullEvicted.set(true));
            result=KAIModelEvictionExecutor.execute(KAIModelEvictionPolicy.planForVram(1,noDemoteKey.equals(required)?null:required));
            check(fullEvicted.get(),"GPU runtime without demoter should be fully evicted");
            check(!noDemoteLease.isOpen(),"full GPU eviction must release lease");
            noDemoteReg.close();

            // End-to-end placement admission reclaims VRAM instead of immediately falling back to CPU.
            Path reclaimFile=root.resolve("gpu-reclaim.gguf"); sparse(reclaimFile,48L*1024*1024);
            KAIModelKey reclaimKey=KAIModelKey.of("LLM_GGUF",reclaimFile);
            KAIModelLease reclaimLease=KAIModelResidencyManager.tryAcquire(reclaimKey,runtime).orElseThrow();
            reclaimLease.markPlacement(gpu(reclaimKey)); reclaimLease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean reclaimDemoted=new AtomicBoolean(false);
            KAIModelRuntimeRegistry.Registration reclaimReg=KAIModelRuntimeRegistry.register(reclaimLease,()->{},()->reclaimDemoted.set(true));
            KAIResourceManager.PlacementAdmission admission=KAIResourceManager.admitPlacement(required,0);
            check(admission.decision().gpu(),"required model should be admitted to GPU after reclaim");
            check(admission.reclaimedVram()&&reclaimDemoted.get(),"placement admission should demote idle GPU owner");
            reclaimReg.close(); if(reclaimLease.isOpen())reclaimLease.close();

            // V2 authenticated demotion command.
            Path v2File=root.resolve("v2.bin"); sparse(v2File,4L*1024*1024); KAIModelKey v2Key=KAIModelKey.of("TEST_RESOURCE",v2File);
            KAIModelLease v2Lease=KAIModelResidencyManager.tryAcquire(v2Key,runtime).orElseThrow(); v2Lease.markPlacement(gpu(v2Key)); v2Lease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean v2Demoted=new AtomicBoolean(false); KAIModelRuntimeRegistry.Registration v2Reg=KAIModelRuntimeRegistry.register(v2Lease,()->{},()->v2Demoted.set(true));
            KAILocalResourceServer v2Server=KAILocalResourceServer.start(v2Lease,req->KAILocalResourceResponse.ok(req,Map.of(),new byte[0],runtime.instanceId(),runtime.runtimeId(),0));
            check(KAILocalResourceClient.requestGpuDemotion(KAIModelResidencyManager.find(v2Key).orElseThrow()),"V2 demotion request rejected"); await(v2Demoted); awaitState(v2Lease,KAIModelResidencyState.CPU_RESIDENT);
            v2Server.close();v2Reg.close();if(v2Lease.isOpen())v2Lease.close();

            // V1 textual LLM demotion command used by the general LLM owner.
            Path v1File=root.resolve("v1-llm.gguf"); sparse(v1File,4L*1024*1024); KAIModelKey v1Key=KAIModelKey.of("LLM_GGUF",v1File);
            KAIModelLease v1Lease=KAIModelResidencyManager.tryAcquire(v1Key,runtime).orElseThrow(); v1Lease.markPlacement(gpu(v1Key)); v1Lease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean v1Demoted=new AtomicBoolean(false); KAIModelRuntimeRegistry.Registration v1Reg=KAIModelRuntimeRegistry.register(v1Lease,()->{},()->v1Demoted.set(true));
            KAILocalModelServer v1Server=KAILocalModelServer.start(v1Lease,req->new KAILocalInferenceResponse(req.requestId(),true,"ok","",runtime.instanceId(),runtime.runtimeId(),0));
            check(KAILocalModelClient.requestGpuDemotion(KAIModelResidencyManager.find(v1Key).orElseThrow()),"V1 demotion request rejected"); await(v1Demoted); awaitState(v1Lease,KAIModelResidencyState.CPU_RESIDENT);
            v1Server.close();v1Reg.close();if(v1Lease.isOpen())v1Lease.close();

            System.out.println("[KAI-MODEL-VRAM-DEMOTION-SELFTEST] PASS version="+KAIVersion.VERSION);
        } finally {
            try{KAINodeRuntime cur=KAINodeRuntime.current();if(cur!=null)cur.close();}catch(Throwable ignored){}
            for(int i=0;i<keys.length;i++)restore(keys[i],old[i]);
        }
    }
    private static KAIModelPlacementDecision gpu(KAIModelKey key){return new KAIModelPlacementDecision(KAIModelPlacement.GPU,0,"TEST",key.size(),key.size(),0,2L*1024*1024*1024,0,0,"SELFTEST");}
    private static void await(AtomicBoolean b)throws Exception{long d=System.nanoTime()+5_000_000_000L;while(!b.get()&&System.nanoTime()<d)Thread.sleep(10);check(b.get(),"async control timeout");}
    private static void awaitState(KAIModelLease lease,KAIModelResidencyState state)throws Exception{long d=System.nanoTime()+5_000_000_000L;while(lease.state()!=state&&System.nanoTime()<d)Thread.sleep(10);check(lease.state()==state,"async state timeout: "+lease.state());}
    private static void sparse(Path p,long n)throws Exception{try(FileChannel c=FileChannel.open(p,StandardOpenOption.CREATE,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)){if(n>0){c.position(n-1);c.write(ByteBuffer.wrap(new byte[]{0}));}}}
    private static void check(boolean x,String m){if(!x)throw new AssertionError(m);} private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
