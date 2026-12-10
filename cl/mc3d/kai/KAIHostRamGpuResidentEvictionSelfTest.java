package cl.mc3d.kai;

import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.atomic.AtomicBoolean;

/** Certifies v6.48.0 full eviction of an idle GPU resident under host-RAM pressure. */
public final class KAIHostRamGpuResidentEvictionSelfTest {
    private KAIHostRamGpuResidentEvictionSelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys = {"kai.home","kai.instance.id","kai.node.id",
                "kai.ram.freeBytes.override","kai.ram.totalBytes.override",
                "kai.model.ram.systemReserveBytes","kai.model.ram.operationalReserveBytes",
                "kai.model.ram.emergencyReserveBytes","kai.model.ram.safetyMarginBytes"};
        String[] old = new String[keys.length];
        for (int i=0;i<keys.length;i++) old[i]=System.getProperty(keys[i]);
        Path root = Files.createTempDirectory("kai-host-ram-gpu-evict-");
        try {
            System.setProperty("kai.home", root.toString());
            System.setProperty("kai.instance.id", "kai-host-ram-gpu-test");
            System.setProperty("kai.node.id", "node-host-ram-gpu-test");
            System.setProperty("kai.ram.freeBytes.override", "0");
            System.setProperty("kai.ram.totalBytes.override", Long.toString(1024L*1024L*1024L));
            System.setProperty("kai.model.ram.systemReserveBytes", "0");
            System.setProperty("kai.model.ram.operationalReserveBytes", "0");
            System.setProperty("kai.model.ram.emergencyReserveBytes", "0");
            System.setProperty("kai.model.ram.safetyMarginBytes", "0");

            KAIHome.initialize();
            KAINodeRuntime runtime = KAINodeRuntime.start();
            Path residentFile = root.resolve("gpu-resident.gguf"); sparse(residentFile, 64L*1024L*1024L);
            Path requestedFile = root.resolve("requested.gguf"); sparse(requestedFile, 32L*1024L*1024L);
            KAIModelKey resident = KAIModelKey.of("LLM_GGUF", residentFile);
            KAIModelKey requested = KAIModelKey.of("KOKORO", requestedFile);

            KAIModelLease lease = KAIModelResidencyManager.tryAcquire(resident, runtime).orElseThrow();
            lease.markPlacement(new KAIModelPlacementDecision(KAIModelPlacement.GPU,0,"TEST",resident.size(),resident.size(),0,0,0,0,"SELFTEST"));
            lease.markState(KAIModelResidencyState.GPU_RESIDENT);
            AtomicBoolean unloaded = new AtomicBoolean(false);
            KAIModelRuntimeRegistry.Registration reg = KAIModelRuntimeRegistry.register(lease, () -> unloaded.set(true));

            KAIResourceManager.RamAdmission admission = KAIResourceManager.ensureHostRam(requested, requested.size());
            check(admission.evictionNeeded(), "host RAM pressure must require eviction");
            check(admission.admitted(), "requested model must be admitted");
            check(unloaded.get(), "GPU resident unload callback must execute");
            check(!lease.isOpen(), "GPU resident lease must be closed by RAM eviction");
            check(admission.eviction().evictedModelIds().contains(resident.id()), "GPU resident must be reported evicted");
            reg.close();
            System.out.println("[KAI-HOST-RAM-GPU-EVICTION-SELFTEST] PASS version=" + KAIVersion.VERSION);
        } finally {
            try { KAINodeRuntime cur=KAINodeRuntime.current(); if(cur!=null)cur.close(); } catch(Throwable ignored) { }
            for (int i=0;i<keys.length;i++) restore(keys[i],old[i]);
        }
    }

    private static void sparse(Path path,long bytes)throws Exception {
        try(FileChannel ch=FileChannel.open(path,StandardOpenOption.CREATE,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)) {
            if(bytes>0){ch.position(bytes-1);ch.write(java.nio.ByteBuffer.wrap(new byte[]{0}));}
        }
    }
    private static void check(boolean ok,String message){if(!ok)throw new AssertionError(message);}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
