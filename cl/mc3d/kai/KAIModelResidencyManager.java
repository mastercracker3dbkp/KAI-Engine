package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.FileSystemException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Properties;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Node-local model ownership registry.
 *
 * <p>Ownership is enforced by an OS file lock held for the lifetime of the
 * {@link KAIModelLease}. Metadata/heartbeat files are descriptive; the lock is
 * authoritative for preventing two JVMs from becoming owner simultaneously.</p>
 *
 * <p>The owner lease also publishes the GPU/CPU placement selected by
 * {@link KAIModelPlacementPolicy} and, when present, the loopback endpoint
 * used by sibling JVMs for local inference delegation. The lease remains the
 * exclusion authority for the model weights.</p>
 */
public final class KAIModelResidencyManager {
    private static final ConcurrentHashMap<String, KAIModelLease> OWNED = new ConcurrentHashMap<>();
    /**
     * Serializes metadata mutations per target file inside this JVM. The OS lease
     * lock remains the model-ownership authority; this lock only prevents two
     * local threads (heartbeat/endUse/state changes/release) from racing the
     * owner.properties replace/delete sequence on Windows.
     */
    private static final ConcurrentHashMap<String, Object> METADATA_LOCKS = new ConcurrentHashMap<>();
    private static final int METADATA_MOVE_RETRIES = Math.max(1, Integer.getInteger(
            "kai.model.metadata.moveRetries", 8));
    private static final long METADATA_RETRY_BASE_MS = Math.max(1L, Long.getLong(
            "kai.model.metadata.retryBaseMs", 5L));
    private static final long METADATA_RETRY_MAX_MS = Math.max(METADATA_RETRY_BASE_MS, Long.getLong(
            "kai.model.metadata.retryMaxMs", 100L));

    private KAIModelResidencyManager() { }

    public static Path getModelsHome() {
        return KAINodeManager.currentNode().modelsHome();
    }

    public static Path residencyHome(KAIModelKey key) {
        return getModelsHome().resolve(key.id());
    }

    public static Optional<KAIModelLease> tryAcquire(KAIModelKey key, KAINodeRuntime runtime) {
        if (key == null) throw new IllegalArgumentException("model key is null");
        if (runtime == null) throw new IllegalArgumentException("KAINodeRuntime is null");
        KAIModelLease already = OWNED.get(key.id());
        if (already != null && already.isOpen()) return Optional.of(already);

        KAINodeManager.initializeNode();
        Path home = residencyHome(key);
        Path lockFile = home.resolve("lease.lock");
        try {
            Files.createDirectories(home);
            writeModelProperties(key, home);
            FileChannel channel = FileChannel.open(lockFile,
                    StandardOpenOption.CREATE, StandardOpenOption.WRITE);
            FileLock fileLock;
            try {
                fileLock = channel.tryLock();
            } catch (OverlappingFileLockException e) {
                channel.close();
                return Optional.empty();
            }
            if (fileLock == null) {
                channel.close();
                return Optional.empty();
            }

            long now = System.currentTimeMillis();
            KAIModelLease lease = new KAIModelLease(key, runtime, channel, fileLock, now);
            KAIModelLease previous = OWNED.putIfAbsent(key.id(), lease);
            if (previous != null && previous.isOpen()) {
                try { fileLock.release(); } finally { channel.close(); }
                return Optional.of(previous);
            }
            refresh(lease);
            System.out.println("[KAI-MODEL-RETENTION] model=" + key.id()
                    + " kind=" + key.kind()
                    + " mode=" + lease.retentionMode()
                    + " pinned=" + lease.pinned()
                    + " evictable=" + lease.evictable()
                    + " priority=" + lease.priority()
                    + " retainOnHandleClose=" + lease.retainOnHandleClose());
            return Optional.of(lease);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot acquire model residency lease for " + key, e);
        }
    }

    /** Current owner metadata, if a live lease appears to exist. */
    public static Optional<KAIModelResidency> find(KAIModelKey key) {
        if (key == null) return Optional.empty();
        Path home = residencyHome(key);
        Path owner = home.resolve("owner.properties");
        if (!Files.isRegularFile(owner)) return Optional.empty();
        KAIModelResidency residency = readResidency(key, home, owner);
        if (residency == null) return Optional.empty();
        if (!ownerAppearsAlive(residency)) return Optional.empty();
        return Optional.of(residency);
    }

    /**
     * Returns true only when the authoritative OS ownership lock can be acquired.
     * Metadata files are descriptive and can be temporarily stale or contended;
     * the lease.lock is the proof that the previous runtime has completed its
     * eviction callback and released model ownership.
     */
    public static boolean ownerLeaseReleased(KAIModelKey key) {
        if (key == null) return true;
        Path home = residencyHome(key);
        Path lockFile = home.resolve("lease.lock");
        if (!Files.exists(lockFile)) return true;
        try (FileChannel channel = FileChannel.open(lockFile,
                StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
            FileLock probe;
            try { probe = channel.tryLock(); }
            catch (OverlappingFileLockException e) { return false; }
            if (probe == null) return false;
            try { return true; }
            finally { try { probe.release(); } catch (IOException ignored) { } }
        } catch (IOException | SecurityException e) {
            return false;
        }
    }

    /** Reads owner metadata even when the recorded owner is stale/dead. */
    public static Optional<KAIModelResidency> findSnapshot(KAIModelKey key) {
        if (key == null) return Optional.empty();
        Path home = residencyHome(key);
        Path owner = home.resolve("owner.properties");
        if (!Files.isRegularFile(owner)) return Optional.empty();
        return Optional.ofNullable(readResidency(key, home, owner));
    }

    /** True only while heartbeat/PID evidence still indicates a live local owner. */
    public static boolean isOwnerActive(KAIModelResidency residency) {
        return residency != null && ownerAppearsAlive(residency);
    }

    public static List<KAIModelResidency> listOwnedByNode() {
        List<KAIModelResidency> out = new ArrayList<>();
        Path root = getModelsHome();
        if (!Files.isDirectory(root)) return out;
        try (var stream = Files.list(root)) {
            stream.filter(Files::isDirectory).forEach(home -> {
                Path modelFile = home.resolve("model.properties");
                Path ownerFile = home.resolve("owner.properties");
                if (!Files.isRegularFile(modelFile) || !Files.isRegularFile(ownerFile)) return;
                KAIModelKey key = readModelKey(modelFile);
                if (key == null) return;
                KAIModelResidency residency = readResidency(key, home, ownerFile);
                if (residency != null && ownerAppearsAlive(residency)) out.add(residency);
            });
        } catch (IOException e) {
            throw new IllegalStateException("Cannot list node model residencies at " + root, e);
        }
        out.sort(java.util.Comparator.comparing(r -> r.modelKey().id()));
        return out;
    }

    static void refresh(KAIModelLease lease) {
        if (lease == null || !lease.isOpen()) return;
        Path home = residencyHome(lease.modelKey());
        Path owner = home.resolve("owner.properties");
        Object ownerMetadataLock = metadataLock(owner);
        synchronized (ownerMetadataLock) {
            // V6.51.6: the open check must happen while holding the same lock as
            // release(). A heartbeat may have observed isOpen=true before close;
            // without this second check it could recreate owner.properties after
            // release deleted it, producing a ghost owner.
            if (!lease.isOpen()) return;

            Properties p = new Properties();
            p.setProperty("kai.node.id", KAINodeManager.getNodeId());
            p.setProperty("kai.instance.id", lease.runtime().instanceId());
            p.setProperty("kai.runtime.id", lease.runtime().runtimeId());
            p.setProperty("process.pid", Long.toString(lease.runtime().pid()));
            p.setProperty("model.id", lease.modelKey().id());
            p.setProperty("model.fingerprint", lease.modelKey().fingerprint());
            p.setProperty("residency.state", lease.state().name());
            KAIModelPlacementDecision placement = lease.placement();
            if (placement != null) {
                p.setProperty("placement.target", placement.placement().name());
                p.setProperty("placement.deviceOrdinal", Integer.toString(placement.deviceOrdinal()));
                p.setProperty("placement.deviceName", placement.deviceName());
                p.setProperty("placement.modelBytes", Long.toString(placement.modelBytes()));
                p.setProperty("placement.requiredVramBytes", Long.toString(placement.requiredVramBytes()));
                p.setProperty("placement.freeVramBytes", Long.toString(placement.freeVramBytes()));
                p.setProperty("placement.totalVramBytes", Long.toString(placement.totalVramBytes()));
                p.setProperty("placement.runtimeOverheadBytes", Long.toString(placement.runtimeOverheadBytes()));
                p.setProperty("placement.safetyMarginBytes", Long.toString(placement.safetyMarginBytes()));
                p.setProperty("placement.reason", placement.reason());
            }
            if (lease.failoverRecovery()) {
                p.setProperty("failover.recovery", "true");
                p.setProperty("failover.recoveredFromInstance", lease.recoveredFromInstanceId());
                p.setProperty("failover.recoveredFromRuntime", lease.recoveredFromRuntimeId());
                p.setProperty("failover.recoveredFromState", lease.recoveredFromState());
                p.setProperty("failover.recoveredAtEpochMs", Long.toString(lease.recoveredAtEpochMs()));
            }
            if (lease.localEndpointPort() > 0) {
                p.setProperty("local.endpoint.host", lease.localEndpointHost());
                p.setProperty("local.endpoint.port", Integer.toString(lease.localEndpointPort()));
                p.setProperty("local.endpoint.protocol", lease.localEndpointProtocol());
                p.setProperty("local.endpoint.token", lease.localEndpointToken());
            }
            p.setProperty("usage.activeTasks", Integer.toString(lease.activeTasks()));
            p.setProperty("usage.activeSessions", Integer.toString(lease.activeSessions()));
            p.setProperty("usage.activeConsumers", Integer.toString(lease.activeConsumers()));
            p.setProperty("usage.totalTasks", Long.toString(lease.totalTasks()));
            p.setProperty("usage.totalSessions", Long.toString(lease.totalSessions()));
            p.setProperty("usage.totalConsumers", Long.toString(lease.totalConsumers()));
            p.setProperty("usage.lastUsedEpochMs", Long.toString(lease.lastUsedEpochMs()));
            p.setProperty("residency.retention", lease.retentionMode().name());
            p.setProperty("eviction.pinned", Boolean.toString(lease.pinned()));
            p.setProperty("eviction.evictable", Boolean.toString(lease.evictable()));
            p.setProperty("eviction.priority", Integer.toString(lease.priority()));
            p.setProperty("eviction.canEvict", Boolean.toString(lease.canEvict()));
            p.setProperty("claimedAtEpochMs", Long.toString(lease.claimedAtEpochMs()));
            p.setProperty("heartbeat.epochMs", Long.toString(System.currentTimeMillis()));
            try {
                // storeAtomic re-enters the same monitor; Java intrinsic locks are
                // reentrant. Keeping this call central preserves retry behavior.
                storeAtomic(owner, p, "KAI node-local model owner");
            } catch (IOException e) {
                throw new IllegalStateException("Cannot refresh model owner metadata for " + lease.modelKey(), e);
            }
        }
    }

    /**
     * Best-effort metadata refresh for lifecycle cleanup paths. Metadata is
     * descriptive; a temporary owner.properties write failure must never keep a
     * use counter open or prevent a TRANSIENT model from being evicted.
     */
    static boolean refreshBestEffort(KAIModelLease lease, String stage) {
        if (lease == null || !lease.isOpen()) return true;
        try {
            refresh(lease);
            return true;
        } catch (RuntimeException e) {
            System.err.println("[KAI-MODEL-RESIDENCY] stage="
                    + (stage == null || stage.isBlank() ? "BEST_EFFORT_REFRESH" : stage)
                    + " status=METADATA_WARNING model=" + lease.modelKey().id()
                    + " active=" + lease.activeTasks() + "/" + lease.activeSessions() + "/" + lease.activeConsumers()
                    + " state=" + lease.state()
                    + " error=" + e.getClass().getSimpleName() + ": " + e.getMessage());
            return false;
        }
    }

    public static void refreshOwnedLeases(String runtimeId) {
        for (KAIModelLease lease : OWNED.values()) {
            if (lease.isOpen() && lease.runtime().runtimeId().equals(runtimeId)) {
                try { refresh(lease); }
                catch (RuntimeException e) {
                    System.err.println("[KAI-MODEL-RESIDENCY] heartbeat warning model="
                            + lease.modelKey().id() + " error=" + e.getMessage());
                }
            }
        }
    }


    /** Persist an audit record for an in-place GPU -> CPU demotion. */
    public static void recordDemotion(KAIModelLease lease, String reason) {
        if (lease == null) return;
        Path home = residencyHome(lease.modelKey());
        Properties p = new Properties();
        p.setProperty("model.id", lease.modelKey().id());
        p.setProperty("kai.instance.id", lease.runtime().instanceId());
        p.setProperty("kai.runtime.id", lease.runtime().runtimeId());
        p.setProperty("residency.state", KAIModelResidencyState.CPU_RESIDENT.name());
        p.setProperty("demotion.from", KAIModelResidencyState.GPU_RESIDENT.name());
        p.setProperty("demotion.to", KAIModelResidencyState.CPU_RESIDENT.name());
        p.setProperty("demotion.reason", reason == null ? "" : reason);
        p.setProperty("demotion.epochMs", Long.toString(System.currentTimeMillis()));
        try { storeAtomic(home.resolve("demotion.properties"), p, "KAI model GPU to CPU demotion audit"); }
        catch (IOException e) { System.err.println("[KAI-DEMOTION] audit warning model=" + lease.modelKey().id() + " error=" + e); }
    }

    /** Persist an audit tombstone before an evicted lease releases its OS lock. */
    public static void recordEviction(KAIModelLease lease, String reason) {
        if (lease == null) return;
        Path home = residencyHome(lease.modelKey());
        Properties p = new Properties();
        p.setProperty("model.id", lease.modelKey().id());
        p.setProperty("kai.instance.id", lease.runtime().instanceId());
        p.setProperty("kai.runtime.id", lease.runtime().runtimeId());
        p.setProperty("residency.state", KAIModelResidencyState.EVICTED.name());
        p.setProperty("eviction.reason", reason == null ? "" : reason);
        p.setProperty("eviction.epochMs", Long.toString(System.currentTimeMillis()));
        try { storeAtomic(home.resolve("eviction.properties"), p, "KAI model eviction audit"); }
        catch (IOException e) { System.err.println("[KAI-EVICTION] audit warning model=" + lease.modelKey().id() + " error=" + e); }
    }
    public static void releaseOwnedLeases(String runtimeId) {
        List<KAIModelLease> copy = new ArrayList<>(OWNED.values());
        for (KAIModelLease lease : copy) {
            if (lease.runtime().runtimeId().equals(runtimeId)) lease.close();
        }
    }

    static void release(KAIModelLease lease) {
        OWNED.remove(lease.modelKey().id(), lease);
        Path home = residencyHome(lease.modelKey());
        Path owner = home.resolve("owner.properties");
        Object metadataLock = metadataLock(owner);
        synchronized (metadataLock) {
            try {
                if (Files.isRegularFile(owner)) {
                    KAIModelResidency current = readResidency(lease.modelKey(), home, owner);
                    if (current != null && current.ownerRuntimeId().equals(lease.runtime().runtimeId())) {
                        deleteWithRetry(owner);
                    }
                }
            } catch (IOException e) {
                System.err.println("[KAI-MODEL-RESIDENCY] stage=OWNER_DELETE status=WARNING model="
                        + lease.modelKey().id() + " error=" + e);
            } finally {
                // V6.51.6: keep the per-model lock stable for the JVM lifetime.
                // Removing it here can create two lock objects while a late heartbeat
                // is still waiting, allowing owner.properties to be recreated.
            }
        }
    }

    private static boolean ownerAppearsAlive(KAIModelResidency r) {
        long age = Math.max(0L, System.currentTimeMillis() - r.heartbeatEpochMs());
        if (age > KAINodeManager.heartbeatTtlMs()) return false;
        if (r.ownerPid() <= 0) return true;
        try { return ProcessHandle.of(r.ownerPid()).map(ProcessHandle::isAlive).orElse(false); }
        catch (SecurityException e) { return true; }
    }

    private static void writeModelProperties(KAIModelKey key, Path home) throws IOException {
        Properties p = new Properties();
        p.setProperty("model.id", key.id());
        p.setProperty("model.kind", key.kind());
        p.setProperty("model.path", key.path().toString());
        p.setProperty("model.size", Long.toString(key.size()));
        p.setProperty("model.lastModifiedEpochMs", Long.toString(key.lastModifiedEpochMs()));
        p.setProperty("model.fingerprint", key.fingerprint());
        key.qualifiers().forEach((k, v) -> p.setProperty("qualifier." + k, v));
        Path target = home.resolve("model.properties");
        if (Files.isRegularFile(target)) {
            Properties existing = new Properties();
            try (InputStream in = Files.newInputStream(target)) { existing.load(in); }
            if (existing.equals(p)) return;
        }
        storeAtomic(target, p, "KAI node-local model identity");
    }

    private static KAIModelKey readModelKey(Path file) {
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(file)) {
            p.load(in);
            String kind = p.getProperty("model.kind");
            String path = p.getProperty("model.path");
            if (kind == null || path == null) return null;
            java.util.Map<String,String> qualifiers = new java.util.HashMap<>();
            for (String name : p.stringPropertyNames()) {
                if (name.startsWith("qualifier.")) qualifiers.put(name.substring("qualifier.".length()), p.getProperty(name));
            }
            return KAIModelKey.of(kind, Path.of(path), qualifiers);
        } catch (Exception e) {
            return null;
        }
    }

    private static KAIModelResidency readResidency(KAIModelKey key, Path home, Path ownerFile) {
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(ownerFile)) {
            p.load(in);
            if (!key.id().equals(p.getProperty("model.id"))) return null;
            String nodeId = p.getProperty("kai.node.id", "").trim();
            String instanceId = p.getProperty("kai.instance.id", "").trim();
            String runtimeId = p.getProperty("kai.runtime.id", "").trim();
            if (nodeId.isEmpty() || instanceId.isEmpty() || runtimeId.isEmpty()) return null;
            long pid = Long.parseLong(p.getProperty("process.pid", "-1"));
            long claimed = Long.parseLong(p.getProperty("claimedAtEpochMs", "0"));
            long heartbeat = Long.parseLong(p.getProperty("heartbeat.epochMs", "0"));
            KAIModelResidencyState state = KAIModelResidencyState.valueOf(
                    p.getProperty("residency.state", KAIModelResidencyState.RESERVED.name()));
            KAIModelPlacement placement = null;
            String target = p.getProperty("placement.target", "").trim();
            if (!target.isEmpty()) {
                try { placement = KAIModelPlacement.valueOf(target); } catch (IllegalArgumentException ignored) { }
            }
            int deviceOrdinal = Integer.parseInt(p.getProperty("placement.deviceOrdinal", "-1"));
            String deviceName = p.getProperty("placement.deviceName", "");
            long requiredVram = Long.parseLong(p.getProperty("placement.requiredVramBytes", "0"));
            long freeVram = Long.parseLong(p.getProperty("placement.freeVramBytes", "0"));
            long totalVram = Long.parseLong(p.getProperty("placement.totalVramBytes", "0"));
            String placementReason = p.getProperty("placement.reason", "");
            String endpointHost = p.getProperty("local.endpoint.host", "");
            int endpointPort = Integer.parseInt(p.getProperty("local.endpoint.port", "-1"));
            String endpointProtocol = p.getProperty("local.endpoint.protocol", "");
            String endpointToken = p.getProperty("local.endpoint.token", "");
            int activeTasks = Integer.parseInt(p.getProperty("usage.activeTasks", "0"));
            int activeSessions = Integer.parseInt(p.getProperty("usage.activeSessions", "0"));
            int activeConsumers = Integer.parseInt(p.getProperty("usage.activeConsumers", "0"));
            long totalTasks = Long.parseLong(p.getProperty("usage.totalTasks", "0"));
            long totalSessions = Long.parseLong(p.getProperty("usage.totalSessions", "0"));
            long totalConsumers = Long.parseLong(p.getProperty("usage.totalConsumers", "0"));
            long lastUsed = Long.parseLong(p.getProperty("usage.lastUsedEpochMs", Long.toString(claimed)));
            boolean pinned = Boolean.parseBoolean(p.getProperty("eviction.pinned", "false"));
            boolean evictable = Boolean.parseBoolean(p.getProperty("eviction.evictable", "true"));
            int priority = Integer.parseInt(p.getProperty("eviction.priority", "0"));
            KAIModelRetentionMode retentionMode = KAIModelRetentionMode.parse(
                    p.getProperty("residency.retention"),
                    pinned ? KAIModelRetentionMode.PINNED : KAIModelRetentionMode.CACHED);
            return new KAIModelResidency(key, nodeId, instanceId, runtimeId, pid, state, claimed, heartbeat,
                    placement, deviceOrdinal, deviceName, requiredVram, freeVram, totalVram, placementReason,
                    endpointHost, endpointPort, endpointProtocol, endpointToken, activeTasks, activeSessions,
                    activeConsumers, totalTasks, totalSessions, totalConsumers, lastUsed, retentionMode, pinned, evictable,
                    priority, home);
        } catch (Exception e) {
            return null;
        }
    }

    private static void storeAtomic(Path target, Properties p, String comment) throws IOException {
        Files.createDirectories(target.getParent());
        Object metadataLock = metadataLock(target);
        synchronized (metadataLock) {
            Path tmp = Files.createTempFile(target.getParent(), target.getFileName().toString(), ".tmp");
            try {
                try (OutputStream out = Files.newOutputStream(tmp)) {
                    p.store(out, comment);
                    out.flush();
                }
                moveReplaceWithRetry(tmp, target);
            } finally {
                Files.deleteIfExists(tmp);
            }
        }
    }

    private static void moveReplaceWithRetry(Path tmp, Path target) throws IOException {
        IOException last = null;
        for (int attempt = 1; attempt <= METADATA_MOVE_RETRIES; attempt++) {
            try {
                try {
                    Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                    Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
                }
                if (attempt > 1) {
                    System.out.println("[KAI-MODEL-RESIDENCY] stage=METADATA_MOVE status=RECOVERED"
                            + " target=" + target.getFileName() + " attempt=" + attempt);
                }
                return;
            } catch (FileSystemException e) {
                last = e;
                if (attempt >= METADATA_MOVE_RETRIES) break;
                long sleepMs = retryDelayMs(attempt);
                System.err.println("[KAI-MODEL-RESIDENCY] stage=METADATA_MOVE status=RETRY"
                        + " target=" + target.getFileName()
                        + " attempt=" + attempt + "/" + METADATA_MOVE_RETRIES
                        + " sleepMs=" + sleepMs
                        + " error=" + e.getClass().getSimpleName());
                sleepForMetadataRetry(sleepMs);
            }
        }
        throw last == null ? new IOException("Unable to replace metadata file " + target) : last;
    }

    private static void deleteWithRetry(Path target) throws IOException {
        IOException last = null;
        for (int attempt = 1; attempt <= METADATA_MOVE_RETRIES; attempt++) {
            try {
                Files.deleteIfExists(target);
                return;
            } catch (FileSystemException e) {
                last = e;
                if (attempt >= METADATA_MOVE_RETRIES) break;
                sleepForMetadataRetry(retryDelayMs(attempt));
            }
        }
        if (last != null) throw last;
    }

    private static long retryDelayMs(int attempt) {
        long factor = 1L << Math.min(10, Math.max(0, attempt - 1));
        long delay;
        try { delay = Math.multiplyExact(METADATA_RETRY_BASE_MS, factor); }
        catch (ArithmeticException e) { delay = METADATA_RETRY_MAX_MS; }
        return Math.min(METADATA_RETRY_MAX_MS, delay);
    }

    private static void sleepForMetadataRetry(long sleepMs) throws IOException {
        try {
            Thread.sleep(Math.max(1L, sleepMs));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while retrying model metadata update", e);
        }
    }

    private static Object metadataLock(Path target) {
        return METADATA_LOCKS.computeIfAbsent(metadataLockKey(target), ignored -> new Object());
    }

    private static String metadataLockKey(Path target) {
        return target.toAbsolutePath().normalize().toString();
    }
}
