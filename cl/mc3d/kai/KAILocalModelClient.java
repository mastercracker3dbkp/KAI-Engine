package cl.mc3d.kai;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;

/** Client for a model endpoint owned by another KAI JVM on the same physical node. */
public final class KAILocalModelClient {
    private KAILocalModelClient() { }

    public static boolean requestCpuEviction(KAIModelResidency owner) { return requestEviction(owner); }

    public static boolean requestEviction(KAIModelResidency owner) {
        KAILocalInferenceResponse response = inferRaw(owner, new KAILocalInferenceRequest(
                java.util.UUID.randomUUID().toString(), owner.modelKey().id(),
                KAILocalModelProtocol.CONTROL_EVICT_ANY_PROMPT, false));
        return response.success() && "EVICT_ACCEPTED".equals(response.output());
    }

    public static boolean requestGpuDemotion(KAIModelResidency owner) {
        KAILocalInferenceResponse response = inferRaw(owner, new KAILocalInferenceRequest(
                java.util.UUID.randomUUID().toString(), owner.modelKey().id(),
                KAILocalModelProtocol.CONTROL_DEMOTE_GPU_TO_CPU_PROMPT, false));
        return response.success() && "DEMOTE_ACCEPTED".equals(response.output());
    }

    /**
     * Executes one local delegated inference. V6.51.6 uses an authoritative
     * transient-release barrier: if adaptive RAM admission downgraded the owner
     * to TRANSIENT, this call does not return to the next model stage until the
     * just-finished owner has released its mmap/context/CUDA residency.
     */
    public static KAILocalInferenceResponse infer(KAIModelResidency owner, KAILocalInferenceRequest request) {
        KAILocalInferenceResponse response = inferRaw(owner, request);
        if (response.success() && !isControlRequest(request)) {
            enforceTransientReleaseBarrier(owner, request.deadlineEpochMillis());
        }
        return response;
    }

    private static KAILocalInferenceResponse inferRaw(KAIModelResidency owner, KAILocalInferenceRequest request) {
        if (owner == null) throw new IllegalArgumentException("owner is null");
        if (request == null) throw new IllegalArgumentException("request is null");
        if (!owner.hasLocalEndpoint()) throw new IllegalStateException("Model owner has no local inference endpoint");
        if (!owner.modelKey().id().equals(request.modelId())) throw new IllegalArgumentException("request model does not match owner");
        int connectTimeout = Math.max(1_000, Integer.getInteger("kai.local.ipc.connectTimeoutMs", 5_000));
        int socketTimeout = Math.max(5_000, Integer.getInteger("kai.local.ipc.socketTimeoutMs", 360_000));
        // Planner JSON can take substantially longer than interactive chat. Keep
        // normal CSF transactions unchanged, and honor explicit deadlines below.
        if (request.requestId().startsWith("planner-")) {
            socketTimeout = Math.max(socketTimeout,
                    Integer.getInteger("kai.taskbuilder.planning.inferenceTimeoutMs", 1_200_000));
        }
        if (request.deadlineEpochMillis() > 0L) {
            long remaining = Math.max(1L, request.deadlineEpochMillis() - System.currentTimeMillis());
            connectTimeout = (int)Math.max(1L, Math.min((long)connectTimeout, Math.min(remaining, Integer.MAX_VALUE)));
            socketTimeout = (int)Math.max(1L, Math.min((long)socketTimeout, Math.min(remaining, Integer.MAX_VALUE)));
        }
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress(owner.localEndpointHost(), owner.localEndpointPort()), connectTimeout);
            socket.setSoTimeout(socketTimeout);
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()));
                 DataInputStream in = new DataInputStream(new BufferedInputStream(socket.getInputStream()))) {
                out.writeInt(KAILocalModelProtocol.MAGIC_REQUEST);
                out.writeInt(KAILocalModelProtocol.VERSION);
                KAILocalModelProtocol.writeString(out, owner.localEndpointToken());
                KAILocalModelProtocol.writeString(out, request.modelId());
                KAILocalModelProtocol.writeString(out, request.requestId());
                out.writeBoolean(request.fullResponse());
                out.writeLong(request.deadlineEpochMillis());
                KAILocalModelProtocol.writeString(out, request.prompt());
                KAILocalModelProtocol.writeString(out, request.mmprojPath());
                if (request.imagePaths().size() > KAILocalModelProtocol.MAX_IMAGE_PATHS) {
                    throw new IllegalArgumentException("Too many KAI local IPC images: " + request.imagePaths().size());
                }
                out.writeInt(request.imagePaths().size());
                for (String imagePath : request.imagePaths()) KAILocalModelProtocol.writeString(out, imagePath);
                out.flush();

                int magic = in.readInt();
                int version = in.readInt();
                if (magic != KAILocalModelProtocol.MAGIC_RESPONSE || version != KAILocalModelProtocol.VERSION) {
                    throw new IllegalStateException("Unsupported KAI local IPC response");
                }
                boolean success = in.readBoolean();
                String requestId = KAILocalModelProtocol.readString(in);
                String output = KAILocalModelProtocol.readString(in);
                String error = KAILocalModelProtocol.readString(in);
                String ownerInstance = KAILocalModelProtocol.readString(in);
                String ownerRuntime = KAILocalModelProtocol.readString(in);
                long elapsed = in.readLong();
                boolean complete = in.readBoolean();
                String stopReason = KAILocalModelProtocol.readString(in);
                return new KAILocalInferenceResponse(requestId, success, output, error, ownerInstance, ownerRuntime, elapsed, complete, stopReason);
            }
        } catch (Exception e) {
            throw new IllegalStateException("KAI local model delegation failed to "
                    + owner.ownerInstanceId() + "/" + owner.ownerRuntimeId() + ": " + e, e);
        }
    }

    private static boolean isControlRequest(KAILocalInferenceRequest request) {
        String prompt = request == null ? null : request.prompt();
        return KAILocalModelProtocol.CONTROL_EVICT_CPU_PROMPT.equals(prompt)
                || KAILocalModelProtocol.CONTROL_EVICT_ANY_PROMPT.equals(prompt)
                || KAILocalModelProtocol.CONTROL_DEMOTE_GPU_TO_CPU_PROMPT.equals(prompt);
    }

    /**
     * The server closes beginRemoteTask() before serializing the inference
     * response, so by the time inferRaw() returns it is safe to evict a
     * TRANSIENT owner. The second control request intentionally happens here,
     * after the remote-use counter reached zero, avoiding the UI/IPC race that
     * previously produced POST_INFERENCE_TRANSIENT_EVICT evicted=false.
     */
    private static void enforceTransientReleaseBarrier(KAIModelResidency originalOwner, long transactionDeadlineEpochMillis) {
        if (originalOwner == null) return;
        KAIModelKey key = originalOwner.modelKey();
        KAIModelResidency current = KAIModelResidencyManager.find(key).orElse(null);
        if (current == null || current.retentionMode() != KAIModelRetentionMode.TRANSIENT) return;

        long timeoutMs = Math.max(500L, Long.getLong("kai.model.transient.release.timeout.ms",
                Long.getLong("kai.model.eviction.timeout.ms", 15_000L)));
        if (transactionDeadlineEpochMillis > 0L) {
            long remaining = Math.max(0L, transactionDeadlineEpochMillis - System.currentTimeMillis());
            if (remaining <= 0L) throw new IllegalStateException("KAI_SYNC_TRANSACTION_DEADLINE_EXCEEDED phase=TRANSIENT_RELEASE_BARRIER");
            timeoutMs = Math.min(timeoutMs, remaining);
        }
        long deadline = System.nanoTime() + Math.max(1L, timeoutMs) * 1_000_000L;

        // A tiny bounded wait tolerates the owner thread's final metadata flush.
        while (current != null && !current.canEvict() && System.nanoTime() < deadline) {
            sleep25();
            current = KAIModelResidencyManager.find(key).orElse(null);
        }
        if (current == null) {
            System.out.println("[KAI-MODEL-RETENTION] model=" + key.id()
                    + " stage=TRANSIENT_RELEASE_BARRIER status=ALREADY_RELEASED");
            return;
        }
        if (!current.canEvict()) {
            throw new IllegalStateException("TRANSIENT_OWNER_NOT_IDLE model=" + key.id()
                    + " active=" + current.activeTasks() + "/" + current.activeSessions()
                    + "/" + current.activeConsumers());
        }

        boolean accepted = requestEviction(current);
        System.out.println("[KAI-MODEL-RETENTION] model=" + key.id()
                + " stage=TRANSIENT_RELEASE_BARRIER status=" + (accepted ? "EVICT_ACCEPTED" : "EVICT_REJECTED")
                + " active=" + current.activeTasks() + "/" + current.activeSessions()
                + "/" + current.activeConsumers());
        if (!accepted) {
            throw new IllegalStateException("TRANSIENT_OWNER_EVICTION_REJECTED model=" + key.id());
        }

        while (System.nanoTime() < deadline) {
            // V6.51.6: owner.properties is observability only. Under heartbeat
            // contention it can be transiently absent/stale, so metadata alone
            // must never prove release. The OS lease lock is authoritative and
            // becomes available only after the eviction callback (mmap/CUDA
            // cleanup) and lease.close() have completed.
            if (KAIModelResidencyManager.ownerLeaseReleased(key)) {
                KAIModelResidency residual = KAIModelResidencyManager.find(key).orElse(null);
                System.out.println("[KAI-MODEL-RETENTION] model=" + key.id()
                        + " stage=TRANSIENT_RELEASE_BARRIER status=RELEASED"
                        + " authority=LEASE_LOCK"
                        + " residualMetadata=" + (residual != null));
                return;
            }
            sleep25();
        }
        throw new IllegalStateException("TRANSIENT_OWNER_RELEASE_TIMEOUT model=" + key.id()
                + " timeoutMs=" + timeoutMs);
    }

    private static void sleep25() {
        try { Thread.sleep(25L); }
        catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for transient model release", e);
        }
    }
}
