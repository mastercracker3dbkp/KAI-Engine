package cl.mc3d.kai;

import java.nio.file.Path;
import java.time.Instant;
import java.util.Objects;

/** Snapshot of one JVM KAI presence on the local physical node. */
public final class KAINodeInstance {
    private final String nodeId;
    private final String instanceId;
    private final String runtimeId;
    private final long pid;
    private final long startedAtEpochMs;
    private final long heartbeatEpochMs;
    private final String javaVersion;
    private final Path heartbeatFile;

    KAINodeInstance(String nodeId, String instanceId, String runtimeId, long pid,
            long startedAtEpochMs, long heartbeatEpochMs, String javaVersion,
            Path heartbeatFile) {
        this.nodeId = Objects.requireNonNull(nodeId, "nodeId");
        this.instanceId = Objects.requireNonNull(instanceId, "instanceId");
        this.runtimeId = Objects.requireNonNull(runtimeId, "runtimeId");
        this.pid = pid;
        this.startedAtEpochMs = startedAtEpochMs;
        this.heartbeatEpochMs = heartbeatEpochMs;
        this.javaVersion = javaVersion == null ? "" : javaVersion;
        this.heartbeatFile = heartbeatFile;
    }

    public String nodeId() { return nodeId; }
    public String instanceId() { return instanceId; }
    public String runtimeId() { return runtimeId; }
    public long pid() { return pid; }
    public long startedAtEpochMs() { return startedAtEpochMs; }
    public long heartbeatEpochMs() { return heartbeatEpochMs; }
    public String javaVersion() { return javaVersion; }
    public Path heartbeatFile() { return heartbeatFile; }
    public Instant startedAt() { return Instant.ofEpochMilli(startedAtEpochMs); }
    public Instant heartbeatAt() { return Instant.ofEpochMilli(heartbeatEpochMs); }

    @Override
    public String toString() {
        return instanceId + "[pid=" + pid + ",runtime=" + runtimeId + "]";
    }
}
