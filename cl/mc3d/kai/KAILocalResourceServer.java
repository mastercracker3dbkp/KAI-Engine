package cl.mc3d.kai;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketException;
import java.util.Objects;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Loopback-only binary IPC endpoint for any node-local KAI model/resource owner. */
public final class KAILocalResourceServer implements AutoCloseable {
    private final KAIModelLease lease;
    private final KAILocalResourceHandler handler;
    private final ServerSocket serverSocket;
    private final ExecutorService requestExecutor;
    private final Thread acceptThread;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final String token = UUID.randomUUID().toString();

    private KAILocalResourceServer(KAIModelLease lease, KAILocalResourceHandler handler) throws IOException {
        this.lease = Objects.requireNonNull(lease, "lease");
        this.handler = Objects.requireNonNull(handler, "handler");
        if (!lease.isOpen()) throw new IllegalStateException("resource lease is closed");
        serverSocket = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
        requestExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "KAI-LocalResource-Worker-" + shortId(lease.modelKey().id())); t.setDaemon(true); return t;
        });
        acceptThread = new Thread(this::acceptLoop, "KAI-LocalResource-Accept-" + shortId(lease.modelKey().id()));
        acceptThread.setDaemon(true);
        lease.markLocalEndpoint("127.0.0.1", serverSocket.getLocalPort(), KAILocalResourceProtocol.NAME, token);
        acceptThread.start();
    }

    public static KAILocalResourceServer start(KAIModelLease lease, KAILocalResourceHandler handler) {
        try { return new KAILocalResourceServer(lease, handler); }
        catch (IOException e) { throw new IllegalStateException("Cannot start KAI local resource endpoint", e); }
    }

    public int port() { return serverSocket.getLocalPort(); }
    public boolean isOpen() { return !closed.get() && !serverSocket.isClosed(); }

    private void acceptLoop() {
        while (!closed.get()) {
            try { Socket socket = serverSocket.accept(); requestExecutor.execute(() -> handle(socket)); }
            catch (SocketException e) { if (!closed.get()) System.err.println("[KAI-LOCAL-RESOURCE] accept warning: " + e.getMessage()); return; }
            catch (IOException e) { if (!closed.get()) System.err.println("[KAI-LOCAL-RESOURCE] accept warning: " + e.getMessage()); }
        }
    }

    private void handle(Socket socket) {
        long start = System.nanoTime();
        try (socket;
             DataInputStream in = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()))) {
            socket.setSoTimeout(Math.max(5_000, Integer.getInteger("kai.local.ipc.socketTimeoutMs", 360_000)));
            int magic=in.readInt(), version=in.readInt();
            if (magic != KAILocalResourceProtocol.MAGIC_REQUEST || version != KAILocalResourceProtocol.VERSION) throw new IOException("Unsupported KAI local resource request");
            String suppliedToken = KAILocalResourceProtocol.readString(in);
            String resourceId = KAILocalResourceProtocol.readString(in);
            String requestId = KAILocalResourceProtocol.readString(in);
            String operation = KAILocalResourceProtocol.readString(in);
            var metadata = KAILocalResourceProtocol.readMap(in);
            byte[] payload = KAILocalResourceProtocol.readBytes(in);
            KAILocalResourceRequest request = new KAILocalResourceRequest(requestId, resourceId, operation, metadata, payload);
            KAILocalResourceResponse response;
            boolean evictAfterResponse = false;
            if (!token.equals(suppliedToken)) {
                response=KAILocalResourceResponse.error(request,"LOCAL_ENDPOINT_AUTH_FAILED",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
            } else if (!lease.modelKey().id().equals(resourceId)) {
                response=KAILocalResourceResponse.error(request,"RESOURCE_ID_MISMATCH",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
            } else if (KAIModelRuntimeRegistry.CONTROL_DEMOTE_GPU_TO_CPU.equals(request.operation())) {
                if (lease.state()!=KAIModelResidencyState.GPU_RESIDENT || !lease.canEvict()
                        || !KAIModelRuntimeRegistry.supportsDemotion(lease.modelKey().id())) {
                    response=KAILocalResourceResponse.error(request,"MODEL_NOT_DEMOTABLE",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                } else {
                    lease.markState(KAIModelResidencyState.DEMOTING_GPU_TO_CPU);
                    final String mid=lease.modelKey().id();
                    Thread t=new Thread(()->{try{KAIModelRuntimeRegistry.demoteLocal(mid);}catch(Throwable x){System.err.println("[KAI-DEMOTION] "+x);}},"KAI-Demote-"+shortId(mid));
                    t.setDaemon(true);t.start();
                    response=KAILocalResourceResponse.ok(request,java.util.Map.of("accepted","true"),new byte[0],lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                }
            } else if (KAIModelRuntimeRegistry.CONTROL_EVICT_CPU.equals(request.operation())
                    || KAIModelRuntimeRegistry.CONTROL_EVICT_ANY.equals(request.operation())) {
                boolean stateOk=lease.state()==KAIModelResidencyState.CPU_RESIDENT||lease.state()==KAIModelResidencyState.GPU_RESIDENT;
                if (!stateOk || !lease.canEvict() || !KAIModelRuntimeRegistry.registered(lease.modelKey().id())) {
                    response=KAILocalResourceResponse.error(request,"MODEL_NOT_EVICTABLE",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                } else {
                    lease.markState(KAIModelResidencyState.EVICTING);
                    evictAfterResponse = true;
                    response=KAILocalResourceResponse.ok(request,java.util.Map.of("accepted","true"),new byte[0],lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                }
            } else if (lease.state()!=KAIModelResidencyState.CPU_RESIDENT && lease.state()!=KAIModelResidencyState.GPU_RESIDENT) {
                response=KAILocalResourceResponse.error(request,"OWNER_RESOURCE_NOT_READY:"+lease.state(),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
            } else {
                try (KAIModelUse use = lease.beginRemoteTask()) {
                    response=handler.handle(request);
                    if(response==null) response=KAILocalResourceResponse.error(request,"NULL_HANDLER_RESPONSE",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                } catch(Throwable t) {
                    response=KAILocalResourceResponse.error(request,t.toString(),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-start);
                }
            }
            out.writeInt(KAILocalResourceProtocol.MAGIC_RESPONSE); out.writeInt(KAILocalResourceProtocol.VERSION);
            out.writeBoolean(response.success());
            KAILocalResourceProtocol.writeString(out,response.requestId());
            KAILocalResourceProtocol.writeMap(out,response.metadata());
            KAILocalResourceProtocol.writeBytes(out,response.payload());
            KAILocalResourceProtocol.writeString(out,response.error());
            KAILocalResourceProtocol.writeString(out,response.ownerInstanceId());
            KAILocalResourceProtocol.writeString(out,response.ownerRuntimeId());
            out.writeLong(response.elapsedNanos()); out.flush();
            if (evictAfterResponse) {
                Thread t = new Thread(() -> {
                    try { KAIModelRuntimeRegistry.evictLocal(lease.modelKey().id()); }
                    catch (Throwable failure) { System.err.println("[KAI-EVICTION] owner eviction warning: " + failure); }
                }, "KAI-Evict-" + shortId(lease.modelKey().id()));
                t.setDaemon(true); t.start();
            }
        } catch(Throwable t) { if(!closed.get()) System.err.println("[KAI-LOCAL-RESOURCE] request warning: "+t); }
    }

    @Override public void close() {
        if(!closed.compareAndSet(false,true)) return;
        try{serverSocket.close();}catch(IOException ignored){}
        requestExecutor.shutdownNow();
        if(lease.isOpen()) try{lease.clearLocalEndpoint();}catch(RuntimeException ignored){}
    }

    private static String shortId(String id) { return id == null ? "unknown" : id.substring(0, Math.min(8,id.length())); }
}
