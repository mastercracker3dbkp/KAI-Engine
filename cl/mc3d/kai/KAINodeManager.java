package cl.mc3d.kai;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.HexFormat;
import java.util.List;
import java.util.Properties;
import java.util.UUID;

/**
 * Local-node registry used to detect multiple KAI JVMs on the same machine.
 *
 * <p>This layer is filesystem/local-process based on purpose. It does not use,
 * configure or modify Apache Ignite. Model ownership and placement are layered
 * on top of this presence registry by KAIModelResidencyManager.</p>
 */
public final class KAINodeManager {
    public static final String NODE_ID_PROPERTY = "kai.node.id";
    public static final String NODE_ID_ENV = "KAI_NODE_ID";
    public static final String HEARTBEAT_INTERVAL_PROPERTY = "kai.node.heartbeat.interval.ms";
    public static final String HEARTBEAT_TTL_PROPERTY = "kai.node.heartbeat.ttl.ms";
    public static final long DEFAULT_HEARTBEAT_INTERVAL_MS = 2_000L;
    public static final long DEFAULT_HEARTBEAT_TTL_MS = 10_000L;

    private KAINodeManager() { }

    public static Path getNodesHome() {
        return KAIHome.getBaseHome().resolve("nodes");
    }

    public static String getNodeId() {
        String configured = firstNonBlank(System.getProperty(NODE_ID_PROPERTY), System.getenv(NODE_ID_ENV));
        if (configured != null) return safeSegment(configured);
        return deriveNodeId();
    }

    public static KAINode currentNode() {
        String nodeId = getNodeId();
        return new KAINode(nodeId, hostName(), getNodesHome().resolve(nodeId));
    }

    public static synchronized void initializeNode() {
        KAINode node = currentNode();
        try {
            Files.createDirectories(getNodesHome());
            Files.createDirectories(node.home());
            Files.createDirectories(node.instancesHome());
            Files.createDirectories(node.modelsHome());
            Files.createDirectories(node.stateHome());
            writeNodeProperties(node);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot initialize KAI node '" + node.id() + "' at " + node.home(), e);
        }
    }

    public static long heartbeatIntervalMs() {
        return positiveLong(System.getProperty(HEARTBEAT_INTERVAL_PROPERTY), DEFAULT_HEARTBEAT_INTERVAL_MS);
    }

    public static long heartbeatTtlMs() {
        long ttl = positiveLong(System.getProperty(HEARTBEAT_TTL_PROPERTY), DEFAULT_HEARTBEAT_TTL_MS);
        return Math.max(ttl, heartbeatIntervalMs() * 2L);
    }

    static Path heartbeatFile(String instanceId, String runtimeId) {
        KAINode node = currentNode();
        return node.instancesHome()
                .resolve(safeSegment(instanceId))
                .resolve(safeSegment(runtimeId) + ".properties");
    }

    static void writeHeartbeat(String instanceId, String runtimeId, long pid,
            long startedAtEpochMs, long heartbeatEpochMs) {
        initializeNode();
        Path file = heartbeatFile(instanceId, runtimeId);
        try {
            Files.createDirectories(file.getParent());
            Properties p = new Properties();
            p.setProperty("kai.node.id", getNodeId());
            p.setProperty("kai.node.host", hostName());
            p.setProperty("kai.instance.id", instanceId);
            p.setProperty("kai.runtime.id", runtimeId);
            p.setProperty("process.pid", Long.toString(pid));
            p.setProperty("process.startedAtEpochMs", Long.toString(startedAtEpochMs));
            p.setProperty("heartbeat.epochMs", Long.toString(heartbeatEpochMs));
            p.setProperty("state", "ACTIVE");
            p.setProperty("java.version", System.getProperty("java.version", ""));
            p.setProperty("kai.version", KAIVersion.VERSION);
            storeAtomic(file, p, "KAI local JVM heartbeat");
        } catch (IOException e) {
            throw new IllegalStateException("Cannot write KAI node heartbeat " + file, e);
        }
    }

    static void removeHeartbeat(String instanceId, String runtimeId) {
        Path file = heartbeatFile(instanceId, runtimeId);
        try {
            Files.deleteIfExists(file);
            Path parent = file.getParent();
            if (parent != null && Files.isDirectory(parent)) {
                try (var stream = Files.list(parent)) {
                    if (stream.findAny().isEmpty()) Files.deleteIfExists(parent);
                }
            }
        } catch (IOException ignored) {
            // A stale heartbeat is harmless: TTL pruning will remove/ignore it later.
        }
    }

    public static List<KAINodeInstance> listActiveInstances() {
        return listActiveInstances(System.currentTimeMillis());
    }

    static List<KAINodeInstance> listActiveInstances(long nowEpochMs) {
        initializeNode();
        long ttl = heartbeatTtlMs();
        List<KAINodeInstance> out = new ArrayList<>();
        Path root = currentNode().instancesHome();
        if (!Files.isDirectory(root)) return out;

        try (var instances = Files.walk(root, 2)) {
            instances.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(".properties"))
                    .forEach(file -> {
                        KAINodeInstance presence = readPresence(file);
                        if (presence == null) return;
                        long age = Math.max(0L, nowEpochMs - presence.heartbeatEpochMs());
                        if (age <= ttl && processAppearsAlive(presence.pid())) {
                            out.add(presence);
                        } else if (age > ttl) {
                            try { Files.deleteIfExists(file); } catch (IOException ignored) { }
                        }
                    });
        } catch (IOException e) {
            throw new IllegalStateException("Cannot scan active KAI instances at " + root, e);
        }
        out.sort(Comparator.comparing(KAINodeInstance::instanceId).thenComparing(KAINodeInstance::runtimeId));
        return out;
    }

    public static List<KAINodeInstance> listOtherActiveInstances(String currentRuntimeId) {
        List<KAINodeInstance> out = new ArrayList<>();
        for (KAINodeInstance presence : listActiveInstances()) {
            if (!presence.runtimeId().equals(currentRuntimeId)) out.add(presence);
        }
        return out;
    }

    public static boolean hasOtherActiveInstance(String currentRuntimeId) {
        return !listOtherActiveInstances(currentRuntimeId).isEmpty();
    }

    static String newRuntimeId(String instanceId, long pid) {
        return safeSegment(instanceId) + "-" + pid + "-" + UUID.randomUUID().toString().substring(0, 8);
    }

    private static KAINodeInstance readPresence(Path file) {
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(file)) {
            p.load(in);
            String nodeId = p.getProperty("kai.node.id", "").trim();
            String instanceId = p.getProperty("kai.instance.id", "").trim();
            String runtimeId = p.getProperty("kai.runtime.id", "").trim();
            if (nodeId.isEmpty() || instanceId.isEmpty() || runtimeId.isEmpty()) return null;
            long pid = Long.parseLong(p.getProperty("process.pid", "-1"));
            long started = Long.parseLong(p.getProperty("process.startedAtEpochMs", "0"));
            long heartbeat = Long.parseLong(p.getProperty("heartbeat.epochMs", "0"));
            return new KAINodeInstance(nodeId, instanceId, runtimeId, pid, started, heartbeat,
                    p.getProperty("java.version", ""), file);
        } catch (Exception e) {
            return null;
        }
    }

    private static boolean processAppearsAlive(long pid) {
        if (pid <= 0) return true;
        try {
            return ProcessHandle.of(pid).map(ProcessHandle::isAlive).orElse(false);
        } catch (SecurityException e) {
            return true; // heartbeat TTL remains authoritative when ProcessHandle is restricted.
        }
    }

    private static void writeNodeProperties(KAINode node) throws IOException {
        Properties desired = new Properties();
        desired.setProperty("kai.node.id", node.id());
        desired.setProperty("kai.node.host", node.hostName());
        desired.setProperty("kai.node.home", node.home().toString());
        desired.setProperty("os.name", System.getProperty("os.name", ""));
        desired.setProperty("os.arch", System.getProperty("os.arch", ""));

        Path file = node.nodePropertiesFile();
        if (Files.isRegularFile(file)) {
            Properties existing = new Properties();
            try (InputStream in = Files.newInputStream(file)) { existing.load(in); }
            if (existing.equals(desired)) return;
        }
        storeAtomic(file, desired, "KAI physical/local node identity");
    }

    private static void storeAtomic(Path target, Properties p, String comment) throws IOException {
        Files.createDirectories(target.getParent());
        Path tmp = Files.createTempFile(target.getParent(), target.getFileName().toString(), ".tmp");
        try {
            try (OutputStream out = Files.newOutputStream(tmp)) { p.store(out, comment); }
            try {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    private static String deriveNodeId() {
        String host = safeSegment(hostName());
        String fingerprint = machineFingerprint();
        return host + "-" + fingerprint.substring(0, 12);
    }

    private static String machineFingerprint() {
        List<String> parts = new ArrayList<>();
        parts.add(hostName());
        parts.add(System.getProperty("os.name", ""));
        parts.add(System.getProperty("os.arch", ""));

        boolean stableMachineId = false;
        Path machineId = Path.of("/etc/machine-id");
        if (Files.isRegularFile(machineId)) {
            try {
                String id = Files.readString(machineId).trim();
                if (!id.isEmpty()) {
                    parts.add(id);
                    stableMachineId = true;
                }
            } catch (IOException ignored) { }
        }
        if (!stableMachineId) {
            try {
                Enumeration<NetworkInterface> en = NetworkInterface.getNetworkInterfaces();
                List<String> macs = new ArrayList<>();
                if (en != null) {
                    while (en.hasMoreElements()) {
                        NetworkInterface ni = en.nextElement();
                        byte[] mac = ni.getHardwareAddress();
                        if (mac != null && mac.length > 0) macs.add(HexFormat.of().formatHex(mac));
                    }
                }
                Collections.sort(macs);
                parts.addAll(macs);
            } catch (Exception ignored) { }
        }

        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(String.join("|", parts).getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String hostName() {
        try {
            String host = InetAddress.getLocalHost().getHostName();
            if (host != null && !host.isBlank()) return host.trim();
        } catch (Exception ignored) { }
        String env = firstNonBlank(System.getenv("COMPUTERNAME"), System.getenv("HOSTNAME"));
        return env == null ? "node" : env;
    }

    private static long positiveLong(String value, long fallback) {
        if (value == null || value.isBlank()) return fallback;
        try {
            long v = Long.parseLong(value.trim());
            return v > 0 ? v : fallback;
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static String firstNonBlank(String... values) {
        if (values == null) return null;
        for (String v : values) if (v != null && !v.isBlank()) return v.trim();
        return null;
    }

    private static String safeSegment(String value) {
        if (value == null || value.isBlank()) return "node";
        String raw = value.trim();
        if (raw.equals(".") || raw.equals("..") || raw.indexOf('/') >= 0 || raw.indexOf('\\') >= 0) {
            throw new IllegalArgumentException("Invalid KAI node/runtime segment: " + value);
        }
        String normalized = raw.replaceAll("[^A-Za-z0-9._-]", "_");
        if (normalized.isBlank() || normalized.equals(".") || normalized.equals("..")) {
            throw new IllegalArgumentException("Invalid KAI node/runtime segment: " + value);
        }
        return normalized;
    }
}
