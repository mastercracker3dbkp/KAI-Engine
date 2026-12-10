package cl.mc3d.kai;

import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Certifies structured local rejection and node resource snapshot for v6.51.2. */
public final class KAILocalAdmissionContractSelfTest {
    private KAILocalAdmissionContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        String[] keys={"kai.home","kai.instance.id","kai.node.id","kai.ram.freeBytes.override",
                "kai.ram.totalBytes.override","kai.cuda.memory.freeBytes.override",
                "kai.cuda.memory.totalBytes.override","kai.model.ram.systemReserveBytes",
                "kai.model.ram.operationalReserveBytes","kai.model.ram.emergencyReserveBytes",
                "kai.model.ram.safetyMarginBytes"};
        String[] old=new String[keys.length]; for(int i=0;i<keys.length;i++)old[i]=System.getProperty(keys[i]);
        Path root=Files.createTempDirectory("kai-local-admission-");
        try {
            System.setProperty("kai.home",root.toString());
            System.setProperty("kai.instance.id","local-admission-test");
            System.setProperty("kai.node.id","node-local-admission-test");
            System.setProperty("kai.ram.freeBytes.override","128");
            System.setProperty("kai.ram.totalBytes.override","1024");
            System.setProperty("kai.cuda.memory.freeBytes.override","512");
            System.setProperty("kai.cuda.memory.totalBytes.override","1024");
            System.setProperty("kai.model.ram.systemReserveBytes","200");
            System.setProperty("kai.model.ram.operationalReserveBytes","200");
            System.setProperty("kai.model.ram.emergencyReserveBytes","100");
            System.setProperty("kai.model.ram.safetyMarginBytes","0");
            KAIHome.initialize();
            Path model=root.resolve("requested.gguf"); sparse(model,256);
            KAIModelKey key=KAIModelKey.of("LLM_GGUF",model);
            Throwable seen=null;
            try { KAIResourceManager.ensureHostRam(key,key.size()); }
            catch(Throwable t){ seen=t; }
            check(seen instanceof KAILocalResourceAdmissionException,"structured local rejection type");
            KAILocalResourceAdmissionException e=(KAILocalResourceAdmissionException)seen;
            check("HOST_RAM".equals(e.resourceKind()),"resource kind");
            check("INSUFFICIENT_SAFE_HOST_RAM".equals(e.reasonCode()),"reason code");
            check(e.deficitBytes()>0,"deficit");
            KAINodeResourceSnapshot s=KAINodeResourceSnapshot.capture(0);
            check(s.ramTotalBytes()==1024,"ram total");
            check(s.ramProtectedBytes()==500,"protected ram");
            check(s.ramModelBudgetBytes()==524,"model budget");
            check(s.vramTotalBytes()==1024,"vram total");
            check(s.effectiveRamHeadroomBytes()>=s.ramModelHeadroomBytes(),"effective RAM headroom");
            check(s.effectiveVramHeadroomBytes()>=s.vramFreeBytes(),"effective VRAM headroom");
            System.out.println("[KAI-LOCAL-ADMISSION-CONTRACT-SELFTEST] PASS version="+KAIVersion.VERSION+" "+s.compact());
        } finally {
            for(int i=0;i<keys.length;i++)restore(keys[i],old[i]);
        }
    }
    private static void sparse(Path p,long bytes)throws Exception{try(FileChannel ch=FileChannel.open(p,StandardOpenOption.CREATE,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)){if(bytes>0){ch.position(bytes-1);ch.write(java.nio.ByteBuffer.wrap(new byte[]{0}));}}}
    private static void check(boolean v,String m){if(!v)throw new AssertionError(m);}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
}
