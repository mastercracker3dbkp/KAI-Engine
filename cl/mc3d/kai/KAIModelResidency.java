package cl.mc3d.kai;

import java.nio.file.Path;
import java.time.Instant;
import java.util.Objects;

/** Snapshot of node-local ownership, placement, live usage and eviction metadata for one model resource. */
public final class KAIModelResidency {
    private final KAIModelKey modelKey;
    private final String nodeId;
    private final String ownerInstanceId;
    private final String ownerRuntimeId;
    private final long ownerPid;
    private final KAIModelResidencyState state;
    private final long claimedAtEpochMs;
    private final long heartbeatEpochMs;
    private final KAIModelPlacement placement;
    private final int deviceOrdinal;
    private final String deviceName;
    private final long requiredVramBytes;
    private final long freeVramBytes;
    private final long totalVramBytes;
    private final String placementReason;
    private final String localEndpointHost;
    private final int localEndpointPort;
    private final String localEndpointProtocol;
    private final String localEndpointToken;
    private final int activeTasks;
    private final int activeSessions;
    private final int activeConsumers;
    private final long totalTasks;
    private final long totalSessions;
    private final long totalConsumers;
    private final long lastUsedEpochMs;
    private final KAIModelRetentionMode retentionMode;
    private final boolean pinned;
    private final boolean evictable;
    private final int priority;
    private final Path home;

    KAIModelResidency(KAIModelKey modelKey, String nodeId, String ownerInstanceId,
            String ownerRuntimeId, long ownerPid, KAIModelResidencyState state,
            long claimedAtEpochMs, long heartbeatEpochMs, KAIModelPlacement placement,
            int deviceOrdinal, String deviceName, long requiredVramBytes,
            long freeVramBytes, long totalVramBytes, String placementReason,
            String localEndpointHost, int localEndpointPort, String localEndpointProtocol,
            String localEndpointToken, int activeTasks, int activeSessions,
            int activeConsumers, long totalTasks, long totalSessions, long totalConsumers,
            long lastUsedEpochMs, KAIModelRetentionMode retentionMode, boolean pinned,
            boolean evictable, int priority, Path home) {
        this.modelKey = Objects.requireNonNull(modelKey, "modelKey");
        this.nodeId = Objects.requireNonNull(nodeId, "nodeId");
        this.ownerInstanceId = Objects.requireNonNull(ownerInstanceId, "ownerInstanceId");
        this.ownerRuntimeId = Objects.requireNonNull(ownerRuntimeId, "ownerRuntimeId");
        this.ownerPid = ownerPid;
        this.state = Objects.requireNonNull(state, "state");
        this.claimedAtEpochMs = claimedAtEpochMs;
        this.heartbeatEpochMs = heartbeatEpochMs;
        this.placement = placement;
        this.deviceOrdinal = deviceOrdinal;
        this.deviceName = deviceName == null ? "" : deviceName;
        this.requiredVramBytes = requiredVramBytes;
        this.freeVramBytes = freeVramBytes;
        this.totalVramBytes = totalVramBytes;
        this.placementReason = placementReason == null ? "" : placementReason;
        this.localEndpointHost = localEndpointHost == null ? "" : localEndpointHost;
        this.localEndpointPort = localEndpointPort;
        this.localEndpointProtocol = localEndpointProtocol == null ? "" : localEndpointProtocol;
        this.localEndpointToken = localEndpointToken == null ? "" : localEndpointToken;
        this.activeTasks = Math.max(0, activeTasks);
        this.activeSessions = Math.max(0, activeSessions);
        this.activeConsumers = Math.max(0, activeConsumers);
        this.totalTasks = Math.max(0L, totalTasks);
        this.totalSessions = Math.max(0L, totalSessions);
        this.totalConsumers = Math.max(0L, totalConsumers);
        this.lastUsedEpochMs = lastUsedEpochMs;
        this.retentionMode = retentionMode == null ? KAIModelRetentionMode.CACHED : retentionMode;
        this.pinned = pinned;
        this.evictable = evictable;
        this.priority = priority;
        this.home = Objects.requireNonNull(home, "home");
    }

    public KAIModelKey modelKey() { return modelKey; }
    public String nodeId() { return nodeId; }
    public String ownerInstanceId() { return ownerInstanceId; }
    public String ownerRuntimeId() { return ownerRuntimeId; }
    public long ownerPid() { return ownerPid; }
    public KAIModelResidencyState state() { return state; }
    public long claimedAtEpochMs() { return claimedAtEpochMs; }
    public long heartbeatEpochMs() { return heartbeatEpochMs; }
    public KAIModelPlacement placement() { return placement; }
    public int deviceOrdinal() { return deviceOrdinal; }
    public String deviceName() { return deviceName; }
    public long requiredVramBytes() { return requiredVramBytes; }
    public long freeVramBytes() { return freeVramBytes; }
    public long totalVramBytes() { return totalVramBytes; }
    public String placementReason() { return placementReason; }
    public String localEndpointHost() { return localEndpointHost; }
    public int localEndpointPort() { return localEndpointPort; }
    public String localEndpointProtocol() { return localEndpointProtocol; }
    public String localEndpointToken() { return localEndpointToken; }
    public int activeTasks() { return activeTasks; }
    public int activeSessions() { return activeSessions; }
    public int activeConsumers() { return activeConsumers; }
    public long totalTasks() { return totalTasks; }
    public long totalSessions() { return totalSessions; }
    public long totalConsumers() { return totalConsumers; }
    public long lastUsedEpochMs() { return lastUsedEpochMs; }
    public KAIModelRetentionMode retentionMode() { return retentionMode; }
    public boolean retainOnHandleClose() { return retentionMode.retainOnHandleClose(); }
    public boolean pinned() { return pinned; }
    public boolean evictable() { return evictable; }
    public int priority() { return priority; }
    public boolean idle() { return activeTasks == 0 && activeSessions == 0 && activeConsumers == 0; }
    public boolean canEvict() { return idle() && evictable && !pinned; }
    public boolean hasLocalEndpoint() {
        return localEndpointPort > 0 && !localEndpointHost.isBlank()
                && !localEndpointProtocol.isBlank() && !localEndpointToken.isBlank();
    }
    public Path home() { return home; }
    public Instant claimedAt() { return Instant.ofEpochMilli(claimedAtEpochMs); }
    public Instant heartbeatAt() { return Instant.ofEpochMilli(heartbeatEpochMs); }
    public Instant lastUsedAt() { return Instant.ofEpochMilli(lastUsedEpochMs); }

    public boolean ownedBy(KAINodeRuntime runtime) {
        return runtime != null && ownerRuntimeId.equals(runtime.runtimeId());
    }

    @Override
    public String toString() {
        return modelKey.id() + " owner=" + ownerInstanceId + "/" + ownerRuntimeId
                + " state=" + state + " placement=" + placement
                + " active=" + activeTasks + "/" + activeSessions + "/" + activeConsumers
                + " retention=" + retentionMode + " pinned=" + pinned + " evictable=" + evictable + " priority=" + priority;
    }
}
