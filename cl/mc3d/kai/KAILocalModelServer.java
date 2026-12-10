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

/**
 * Loopback-only IPC endpoint owned by the JVM that holds a model residency lease.
 * Apache Ignite is intentionally not involved in this node-local delegation path.
 */
public final class KAILocalModelServer implements AutoCloseable {
    private final KAIModelLease lease;
    private final KAILocalInferenceHandler handler;
    private final ServerSocket serverSocket;
    private final ExecutorService requestExecutor;
    private final Thread acceptThread;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final String token = UUID.randomUUID().toString();

    private KAILocalModelServer(KAIModelLease lease, KAILocalInferenceHandler handler) throws IOException {
        this.lease = Objects.requireNonNull(lease, "lease");
        this.handler = Objects.requireNonNull(handler, "handler");
        if (!lease.isOpen()) throw new IllegalStateException("model lease is closed");
        this.serverSocket = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
        this.requestExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "KAI-LocalModel-Worker-" + lease.modelKey().id().substring(0, 8));
            t.setDaemon(true);
            return t;
        });
        this.acceptThread = new Thread(this::acceptLoop,
                "KAI-LocalModel-Accept-" + lease.modelKey().id().substring(0, 8));
        this.acceptThread.setDaemon(true);
        lease.markLocalEndpoint("127.0.0.1", serverSocket.getLocalPort(), KAILocalModelProtocol.NAME, token);
        this.acceptThread.start();
    }

    public static KAILocalModelServer start(KAIModelLease lease, KAILocalInferenceHandler handler) {
        try { return new KAILocalModelServer(lease, handler); }
        catch (IOException e) { throw new IllegalStateException("Cannot start KAI local model endpoint", e); }
    }

    public int port() { return serverSocket.getLocalPort(); }
    public String protocol() { return KAILocalModelProtocol.NAME; }
    public boolean isOpen() { return !closed.get() && !serverSocket.isClosed(); }

    private void acceptLoop() {
        while (!closed.get()) {
            try {
                Socket socket = serverSocket.accept();
                requestExecutor.execute(() -> handle(socket));
            } catch (SocketException e) {
                if (!closed.get()) System.err.println("[KAI-LOCAL-IPC] accept warning: " + e.getMessage());
                return;
            } catch (IOException e) {
                if (!closed.get()) System.err.println("[KAI-LOCAL-IPC] accept warning: " + e.getMessage());
            }
        }
    }

    private void handle(Socket socket) {
        long start = System.nanoTime();
        try (socket;
             DataInputStream in = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
             DataOutputStream out = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()))) {
            socket.setSoTimeout(Math.max(5_000, Integer.getInteger("kai.local.ipc.socketTimeoutMs", 360_000)));
            int magic = in.readInt();
            int version = in.readInt();
            if (magic != KAILocalModelProtocol.MAGIC_REQUEST || version != KAILocalModelProtocol.VERSION) {
                throw new IOException("Unsupported KAI local IPC request");
            }
            String suppliedToken = KAILocalModelProtocol.readString(in);
            String modelId = KAILocalModelProtocol.readString(in);
            String requestId = KAILocalModelProtocol.readString(in);
            boolean fullResponse = in.readBoolean();
            long deadlineEpochMillis = in.readLong();
            String prompt = KAILocalModelProtocol.readString(in);
            String mmprojPath = KAILocalModelProtocol.readString(in);
            int imageCount = in.readInt();
            if (imageCount < 0 || imageCount > KAILocalModelProtocol.MAX_IMAGE_PATHS) {
                throw new IOException("Invalid KAI local IPC image count: " + imageCount);
            }
            java.util.List<String> imagePaths = new java.util.ArrayList<>(imageCount);
            for (int i = 0; i < imageCount; i++) imagePaths.add(KAILocalModelProtocol.readString(in));
            KAILocalInferenceRequest request = new KAILocalInferenceRequest(
                    requestId, modelId, prompt, fullResponse, mmprojPath, imagePaths, deadlineEpochMillis);
            if (deadlineEpochMillis > 0L) {
                long remaining = deadlineEpochMillis - System.currentTimeMillis();
                if (remaining <= 0L) {
                    KAILocalInferenceResponse response = KAILocalInferenceResponse.error(request,
                            "KAI_SYNC_TRANSACTION_DEADLINE_EXCEEDED:LOCAL_OWNER_RECEIVE",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                    writeResponse(out, response);
                    return;
                }
                socket.setSoTimeout((int)Math.max(1L, Math.min(remaining, Integer.MAX_VALUE)));
            }
            KAILocalInferenceResponse response;
            boolean evictAfterResponse = false;
            if (!token.equals(suppliedToken)) {
                response = KAILocalInferenceResponse.error(request, "LOCAL_ENDPOINT_AUTH_FAILED",
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
            } else if (!lease.modelKey().id().equals(modelId)) {
                response = KAILocalInferenceResponse.error(request, "MODEL_ID_MISMATCH",
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
            } else if (KAILocalModelProtocol.CONTROL_DEMOTE_GPU_TO_CPU_PROMPT.equals(prompt)) {
                if (lease.state() != KAIModelResidencyState.GPU_RESIDENT || !lease.canEvict()
                        || !KAIModelRuntimeRegistry.supportsDemotion(lease.modelKey().id())) {
                    response = KAILocalInferenceResponse.error(request, "MODEL_NOT_DEMOTABLE",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                } else {
                    lease.markState(KAIModelResidencyState.DEMOTING_GPU_TO_CPU);
                    final String mid = lease.modelKey().id();
                    Thread t = new Thread(() -> { try { KAIModelRuntimeRegistry.demoteLocal(mid); } catch (Throwable x) { System.err.println("[KAI-DEMOTION] " + x); } },
                            "KAI-Demote-" + mid.substring(0, Math.min(8, mid.length())));
                    t.setDaemon(true); t.start();
                    response = new KAILocalInferenceResponse(request.requestId(), true, "DEMOTE_ACCEPTED", "",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                }
            } else if (KAILocalModelProtocol.CONTROL_EVICT_CPU_PROMPT.equals(prompt)
                    || KAILocalModelProtocol.CONTROL_EVICT_ANY_PROMPT.equals(prompt)) {
                boolean stateOk = lease.state() == KAIModelResidencyState.CPU_RESIDENT
                        || lease.state() == KAIModelResidencyState.GPU_RESIDENT;
                if (!stateOk || !lease.canEvict() || !KAIModelRuntimeRegistry.registered(lease.modelKey().id())) {
                    response = KAILocalInferenceResponse.error(request, "MODEL_NOT_EVICTABLE",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                } else {
                    lease.markState(KAIModelResidencyState.EVICTING);
                    evictAfterResponse = true;
                    response = new KAILocalInferenceResponse(request.requestId(), true, "EVICT_ACCEPTED", "",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                }
            } else if (lease.state() != KAIModelResidencyState.CPU_RESIDENT
                    && lease.state() != KAIModelResidencyState.GPU_RESIDENT) {
                response = KAILocalInferenceResponse.error(request, "OWNER_MODEL_NOT_READY:" + lease.state(),
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
            } else {
                try (KAIModelUse use = lease.beginRemoteTask()) {
                    response = handler.handle(request);
                    if (response == null) response = KAILocalInferenceResponse.error(request, "NULL_HANDLER_RESPONSE",
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                } catch (Throwable t) {
                    response = KAILocalInferenceResponse.error(request, t.toString(),
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - start);
                }
            }
            writeResponse(out, response);
            if (evictAfterResponse) {
                Thread t = new Thread(() -> {
                    try { KAIModelRuntimeRegistry.evictLocal(lease.modelKey().id()); }
                    catch (Throwable failure) { System.err.println("[KAI-EVICTION] owner eviction warning: " + failure); }
                }, "KAI-Evict-" + lease.modelKey().id().substring(0, Math.min(8, lease.modelKey().id().length())));
                t.setDaemon(true); t.start();
            }
        } catch (Throwable t) {
            if (!closed.get()) System.err.println("[KAI-LOCAL-IPC] request warning: " + t);
        }
    }

    private static void writeResponse(DataOutputStream out, KAILocalInferenceResponse response) throws IOException {
        out.writeInt(KAILocalModelProtocol.MAGIC_RESPONSE);
        out.writeInt(KAILocalModelProtocol.VERSION);
        out.writeBoolean(response.success());
        KAILocalModelProtocol.writeString(out, response.requestId());
        KAILocalModelProtocol.writeString(out, response.output());
        KAILocalModelProtocol.writeString(out, response.error());
        KAILocalModelProtocol.writeString(out, response.ownerInstanceId());
        KAILocalModelProtocol.writeString(out, response.ownerRuntimeId());
        out.writeLong(response.elapsedNanos());
        out.writeBoolean(response.complete());
        KAILocalModelProtocol.writeString(out, response.stopReason());
        out.flush();
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try { serverSocket.close(); } catch (IOException ignored) { }
        requestExecutor.shutdownNow();
        if (lease.isOpen()) {
            try { lease.clearLocalEndpoint(); } catch (RuntimeException ignored) { }
        }
    }
}
