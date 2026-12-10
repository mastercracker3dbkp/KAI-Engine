package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelResidency;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.UUID;

/**
 * Real multi-JVM certification for shared LLAMA residency and failover.
 *
 * Parent usage:
 *   java ... cl.mc3d.kai.llama.KAISharedLlamaMultiJvmCertificationProbe <model.gguf> [prompt]
 *
 * It starts an owner JVM, then a sibling proxy JVM, verifies the sibling did
 * not load weights, forcibly terminates the owner, and starts a takeover JVM
 * with forced CPU placement. This certifies OS-lock exclusivity, IPC delegation,
 * crash takeover and CPU fallback using the actual GGUF.
 */
public final class KAISharedLlamaMultiJvmCertificationProbe {
    private static final String WORKER = "--worker";

    private KAISharedLlamaMultiJvmCertificationProbe() { }

    public static void main(String[] args) throws Exception {
        if (args != null && args.length > 0 && WORKER.equals(args[0])) {
            worker(args);
            return;
        }
        parent(args);
    }

    private static void parent(String[] args) throws Exception {
        if (args == null || args.length == 0 || args[0] == null || args[0].isBlank()) {
            throw new IllegalArgumentException("Usage: KAISharedLlamaMultiJvmCertificationProbe <model.gguf> [prompt]");
        }
        Path model = Path.of(args[0]).toAbsolutePath().normalize();
        String prompt = args.length > 1 ? args[1] : "Responde solamente: KAI MULTI JVM OK";
        long timeoutMs = Long.getLong("kai.llama.cert.timeoutMs", Duration.ofMinutes(20).toMillis());
        Path root = Files.createTempDirectory("kai-llama-multijvm-cert-");
        Path home = root.resolve("home");
        String node = "llama-cert-node-" + UUID.randomUUID().toString().substring(0, 8);
        Path ownerOut = root.resolve("owner.properties");
        Path proxyOut = root.resolve("proxy.properties");
        Path takeoverOut = root.resolve("takeover.properties");
        Process owner = null;
        try {
            owner = spawn("owner", model, prompt, home, node, ownerOut, root.resolve("owner.log"), false);
            Properties op = awaitResult(ownerOut, owner, timeoutMs, root.resolve("owner.log"));
            require(Boolean.parseBoolean(op.getProperty("localOwner")), "owner worker is not local owner");
            require(longValue(op, "loadCount") >= 1L, "owner did not load model");
            String ownerRuntime = required(op, "ownerRuntimeId");

            Process proxy = spawn("proxy", model, prompt, home, node, proxyOut, root.resolve("proxy.log"), false);
            int proxyExit = waitFor(proxy, timeoutMs);
            require(proxyExit == 0, "proxy exited " + proxyExit + ": " + readLog(root.resolve("proxy.log")));
            Properties pp = load(proxyOut);
            require(!Boolean.parseBoolean(pp.getProperty("localOwner")), "proxy loaded duplicate model weights");
            require(ownerRuntime.equals(required(pp, "ownerRuntimeId")), "proxy attached to unexpected owner");
            require(longValue(pp, "loadCount") == 0L, "proxy process recorded a model load");
            require(longValue(pp, "delegatedGenerationCount") >= 1L, "proxy did not delegate inference");

            // Simulate a crash, not a graceful close, so stale ownership metadata is recoverable evidence.
            owner.destroyForcibly();
            owner.waitFor();
            owner = null;

            Process takeover = spawn("takeover", model, prompt, home, node, takeoverOut,
                    root.resolve("takeover.log"), true);
            int takeoverExit = waitFor(takeover, timeoutMs);
            require(takeoverExit == 0, "takeover exited " + takeoverExit + ": " + readLog(root.resolve("takeover.log")));
            Properties tp = load(takeoverOut);
            require(Boolean.parseBoolean(tp.getProperty("localOwner")), "takeover JVM did not become owner");
            require(!ownerRuntime.equals(required(tp, "ownerRuntimeId")), "takeover reused dead runtime id");
            require(longValue(tp, "loadCount") >= 1L, "takeover did not load model");
            require(longValue(tp, "failoverLoadCount") >= 1L, "takeover was not recorded as failover recovery");
            require("CPU".equals(tp.getProperty("placement")), "forced CPU fallback not honored: " + tp.getProperty("placement"));

            System.out.println("KAISharedLlamaMultiJvmCertificationProbe PASS version="
                    + KAISharedLlamaRuntime.VERSION
                    + " ownerRuntime=" + ownerRuntime
                    + " proxyDelegated=true duplicateLoad=false"
                    + " takeoverRuntime=" + tp.getProperty("ownerRuntimeId")
                    + " cpuFallback=true failover=true");
        } finally {
            if (owner != null && owner.isAlive()) owner.destroyForcibly();
        }
    }

    private static Process spawn(String mode, Path model, String prompt, Path home, String node,
            Path result, Path log, boolean forceCpu) throws Exception {
        String java = Path.of(System.getProperty("java.home"), "bin",
                System.getProperty("os.name", "").toLowerCase().contains("win") ? "java.exe" : "java").toString();
        List<String> cmd = new ArrayList<>();
        cmd.add(java);
        cmd.add("-Dkai.home=" + home.toAbsolutePath());
        cmd.add("-Dkai.node.id=" + node);
        cmd.add("-Dkai.instance.id=cert-" + mode);
        if (forceCpu) cmd.add("-Dkai.model.placement.force=CPU");
        cmd.add("-cp");
        cmd.add(System.getProperty("java.class.path"));
        cmd.add(KAISharedLlamaMultiJvmCertificationProbe.class.getName());
        cmd.add(WORKER);
        cmd.add(mode);
        cmd.add(model.toString());
        cmd.add(prompt);
        cmd.add(result.toString());
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        pb.redirectOutput(log.toFile());
        return pb.start();
    }

    private static void worker(String[] args) throws Exception {
        if (args.length < 5) throw new IllegalArgumentException("worker args: --worker <mode> <model> <prompt> <result>");
        String mode = args[1];
        Path model = Path.of(args[2]).toAbsolutePath().normalize();
        String prompt = args[3];
        Path result = Path.of(args[4]).toAbsolutePath().normalize();
        try (KAISharedLlamaRuntime shared = KAISharedLlamaRuntime.open(model)) {
            String output = shared.generate(prompt);
            if (output == null || output.isBlank()) throw new AssertionError(mode + " generated empty output");
            KAIModelResidency residency = shared.residency().orElseThrow();
            KAISharedLlamaRuntime.Diagnostics d = shared.diagnostics();
            Properties p = new Properties();
            p.setProperty("mode", mode);
            p.setProperty("localOwner", Boolean.toString(d.localOwner()));
            p.setProperty("ownerInstanceId", residency.ownerInstanceId());
            p.setProperty("ownerRuntimeId", residency.ownerRuntimeId());
            p.setProperty("state", String.valueOf(residency.state()));
            p.setProperty("placement", String.valueOf(residency.placement()));
            p.setProperty("handlesOpened", Long.toString(d.handlesOpened()));
            p.setProperty("loadCount", Long.toString(d.loadCount()));
            p.setProperty("localGenerationCount", Long.toString(d.localGenerationCount()));
            p.setProperty("delegatedGenerationCount", Long.toString(d.delegatedGenerationCount()));
            p.setProperty("failoverLoadCount", Long.toString(d.failoverLoadCount()));
            Files.createDirectories(result.getParent());
            try (OutputStream out = Files.newOutputStream(result, StandardOpenOption.CREATE,
                    StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
                p.store(out, "KAI shared LLAMA multi-JVM certification");
            }
            if ("owner".equals(mode)) {
                while (true) Thread.sleep(1000L);
            }
        }
    }

    private static Properties awaitResult(Path result, Process process, long timeoutMs, Path log) throws Exception {
        long deadline = System.nanoTime() + timeoutMs * 1_000_000L;
        while (System.nanoTime() < deadline) {
            if (Files.isRegularFile(result)) return load(result);
            if (!process.isAlive()) throw new AssertionError("worker exited before result: " + readLog(log));
            Thread.sleep(250L);
        }
        throw new AssertionError("timeout waiting for worker result: " + readLog(log));
    }

    private static int waitFor(Process process, long timeoutMs) throws Exception {
        if (!process.waitFor(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)) {
            process.destroyForcibly();
            throw new AssertionError("worker timeout");
        }
        return process.exitValue();
    }

    private static Properties load(Path file) throws Exception {
        Properties p = new Properties();
        try (InputStream in = Files.newInputStream(file)) { p.load(in); }
        return p;
    }

    private static String required(Properties p, String key) {
        String v = p.getProperty(key, "").trim();
        if (v.isEmpty()) throw new AssertionError("missing " + key + " in " + p);
        return v;
    }

    private static long longValue(Properties p, String key) {
        return Long.parseLong(required(p, key));
    }

    private static String readLog(Path log) {
        try { return Files.isRegularFile(log) ? Files.readString(log) : "<no log>"; }
        catch (Exception e) { return "<cannot read log: " + e + ">"; }
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
