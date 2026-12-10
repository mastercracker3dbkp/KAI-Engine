package cl.mc3d.kai;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;

/** Binary-capable client for a heavy resource owned by a sibling KAI JVM. */
public final class KAILocalResourceClient {
    private KAILocalResourceClient() { }

    public static boolean requestCpuEviction(KAIModelResidency owner) { return requestEviction(owner); }

    public static boolean requestEviction(KAIModelResidency owner) {
        KAILocalResourceResponse response = invoke(owner, KAILocalResourceRequest.of(
                owner.modelKey().id(), KAIModelRuntimeRegistry.CONTROL_EVICT_ANY, java.util.Map.of(), new byte[0]));
        return response.success() && Boolean.parseBoolean(response.metadata().getOrDefault("accepted", "false"));
    }

    public static boolean requestGpuDemotion(KAIModelResidency owner) {
        KAILocalResourceResponse response = invoke(owner, KAILocalResourceRequest.of(
                owner.modelKey().id(), KAIModelRuntimeRegistry.CONTROL_DEMOTE_GPU_TO_CPU, java.util.Map.of(), new byte[0]));
        return response.success() && Boolean.parseBoolean(response.metadata().getOrDefault("accepted", "false"));
    }

    public static KAILocalResourceResponse invoke(KAIModelResidency owner, KAILocalResourceRequest request) {
        if(owner==null) throw new IllegalArgumentException("owner is null");
        if(request==null) throw new IllegalArgumentException("request is null");
        if(!owner.hasLocalEndpoint()) throw new IllegalStateException("Resource owner has no local endpoint");
        if(!owner.modelKey().id().equals(request.resourceId())) throw new IllegalArgumentException("request resource does not match owner");
        if(!KAILocalResourceProtocol.NAME.equals(owner.localEndpointProtocol())) throw new IllegalStateException("Resource owner protocol is not V2: "+owner.localEndpointProtocol());
        int connectTimeout=Math.max(1000,Integer.getInteger("kai.local.ipc.connectTimeoutMs",5000));
        int socketTimeout=Math.max(5000,Integer.getInteger("kai.local.ipc.socketTimeoutMs",360000));
        try(Socket socket=new Socket()) {
            socket.connect(new InetSocketAddress(owner.localEndpointHost(),owner.localEndpointPort()),connectTimeout); socket.setSoTimeout(socketTimeout);
            try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()));
                DataInputStream in=new DataInputStream(new BufferedInputStream(socket.getInputStream()))) {
                out.writeInt(KAILocalResourceProtocol.MAGIC_REQUEST); out.writeInt(KAILocalResourceProtocol.VERSION);
                KAILocalResourceProtocol.writeString(out,owner.localEndpointToken());
                KAILocalResourceProtocol.writeString(out,request.resourceId());
                KAILocalResourceProtocol.writeString(out,request.requestId());
                KAILocalResourceProtocol.writeString(out,request.operation());
                KAILocalResourceProtocol.writeMap(out,request.metadata());
                KAILocalResourceProtocol.writeBytes(out,request.payload()); out.flush();
                int magic=in.readInt(),version=in.readInt();
                if(magic!=KAILocalResourceProtocol.MAGIC_RESPONSE||version!=KAILocalResourceProtocol.VERSION) throw new IllegalStateException("Unsupported KAI local resource response");
                boolean success=in.readBoolean(); String requestId=KAILocalResourceProtocol.readString(in);
                var metadata=KAILocalResourceProtocol.readMap(in); byte[] payload=KAILocalResourceProtocol.readBytes(in);
                String error=KAILocalResourceProtocol.readString(in); String ownerInstance=KAILocalResourceProtocol.readString(in); String ownerRuntime=KAILocalResourceProtocol.readString(in); long elapsed=in.readLong();
                return new KAILocalResourceResponse(requestId,success,metadata,payload,error,ownerInstance,ownerRuntime,elapsed);
            }
        } catch(Exception e) { throw new IllegalStateException("KAI local resource delegation failed to "+owner.ownerInstanceId()+"/"+owner.ownerRuntimeId()+": "+e,e); }
    }
}
