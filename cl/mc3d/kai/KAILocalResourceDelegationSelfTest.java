package cl.mc3d.kai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

/** Certifies the V2 binary loopback protocol without external models/GPU/Ignite. */
public final class KAILocalResourceDelegationSelfTest {
    private KAILocalResourceDelegationSelfTest() { }
    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home"), oldInstance=System.getProperty("kai.instance.id"), oldNode=System.getProperty("kai.node.id");
        Path root=Files.createTempDirectory("kai-local-resource-");
        try {
            System.setProperty("kai.home",root.toString()); System.setProperty("kai.instance.id","resource-owner"); System.setProperty("kai.node.id","resource-node");
            Path model=Files.write(root.resolve("resource.bin"),new byte[]{1,2,3,4});
            KAINodeRuntime runtime=KAINodeRuntime.start(); KAIModelKey key=KAIModelKey.of("SELFTEST_BINARY",model);
            KAIModelLease lease=KAIModelResidencyManager.tryAcquire(key,runtime).orElseThrow();
            lease.markPlacement(new KAIModelPlacementDecision(KAIModelPlacement.CPU,0,"",4,4,0,0,0,0,"SELFTEST"));
            try(KAILocalResourceServer server=KAILocalResourceServer.start(lease,request -> {
                if(lease.activeTasks()!=1||lease.activeConsumers()!=1)throw new AssertionError("resource IPC usage counters not active");
                byte[] p=request.payload(); for(int i=0;i<p.length;i++)p[i]=(byte)(p[i]^0x5a);
                return KAILocalResourceResponse.ok(request,Map.of("operation",request.operation()),p,runtime.instanceId(),runtime.runtimeId(),1L);
            })) {
                lease.markState(KAIModelResidencyState.CPU_RESIDENT);
                KAIModelResidency owner=KAIModelResidencyManager.find(key).orElseThrow();
                byte[] source=new byte[]{9,8,7,6,5};
                KAILocalResourceResponse response=KAILocalResourceClient.invoke(owner,KAILocalResourceRequest.of(key.id(),"binary.echo",Map.of("x","y"),source));
                if(!response.success())throw new AssertionError(response.error());
                byte[] got=response.payload(); if(got.length!=source.length)throw new AssertionError("length");
                for(int i=0;i<got.length;i++)if(got[i]!=(byte)(source[i]^0x5a))throw new AssertionError("payload mismatch");
                if(lease.activeTasks()!=0||lease.activeConsumers()!=0)throw new AssertionError("resource IPC usage counters did not return to zero");
            } finally { lease.close(); runtime.close(); }
            System.out.println("[KAI-LOCAL-RESOURCE-SELFTEST] PASS version="+KAIVersion.VERSION);
        } finally {
            restore("kai.home",oldHome);restore("kai.instance.id",oldInstance);restore("kai.node.id",oldNode);
            deleteTree(root);
        }
    }
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
    private static void deleteTree(Path p)throws Exception{if(!Files.exists(p))return;try(var s=Files.walk(p)){s.sorted(java.util.Comparator.reverseOrder()).forEach(x->{try{Files.deleteIfExists(x);}catch(Exception ignored){}});}}
}
