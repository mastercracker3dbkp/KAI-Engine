package cl.mc3d.kai;

import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Regression for v6.51.5: heartbeat/endUse metadata activity must not make
 * KAIModelUse.close() fail or leave the usage counters active.
 */
public final class KAIModelMetadataContentionSelfTest {
    private KAIModelMetadataContentionSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path tmpHome = Files.createTempDirectory("kai-owner-metadata-contention-");
        System.setProperty("kai.home", tmpHome.toString());
        System.setProperty("kai.instance.id", "metadata-contention-instance");
        System.setProperty("kai.model.metadata.moveRetries", "12");
        System.setProperty("kai.model.metadata.retryBaseMs", "2");
        System.setProperty("kai.model.metadata.retryMaxMs", "20");

        Path model = Files.createTempFile(tmpHome, "model-", ".gguf");
        Files.write(model, new byte[4096]);
        KAIModelKey key = KAIModelKey.of("LLM_GGUF", model, java.util.Map.of());
        KAINodeRuntime runtime = KAINodeRuntime.start();
        KAIModelLease lease = KAIModelResidencyManager.tryAcquire(key, runtime)
                .orElseThrow(() -> new AssertionError("cannot acquire lease"));
        lease.markState(KAIModelResidencyState.CPU_RESIDENT);

        AtomicReference<Throwable> failure = new AtomicReference<>();
        CountDownLatch start = new CountDownLatch(1);
        Thread heartbeat = new Thread(() -> {
            try {
                start.await();
                for (int i = 0; i < 250; i++) KAIModelResidencyManager.refreshOwnedLeases(runtime.runtimeId());
            } catch (Throwable t) { failure.compareAndSet(null, t); }
        }, "kai-owner-heartbeat-race");
        heartbeat.start();

        for (int i = 0; i < 250; i++) {
            KAIModelUse use = lease.beginTask();
            start.countDown();
            try { use.close(); }
            catch (Throwable t) { failure.compareAndSet(null, t); break; }
        }
        heartbeat.join(TimeUnit.SECONDS.toMillis(10));
        if (heartbeat.isAlive()) throw new AssertionError("heartbeat race did not terminate");
        if (failure.get() != null) throw new AssertionError("metadata race escaped lifecycle", failure.get());
        if (lease.activeTasks() != 0 || lease.activeSessions() != 0 || lease.activeConsumers() != 0)
            throw new AssertionError("usage counters not released: " + lease.activeTasks()+"/"+lease.activeSessions()+"/"+lease.activeConsumers());

        Path owner = KAIModelResidencyManager.residencyHome(key).resolve("owner.properties");
        if (!Files.isRegularFile(owner)) throw new AssertionError("owner metadata missing before close");
        try (InputStream in = Files.newInputStream(owner)) {
            Properties props = new Properties(); props.load(in);
            if (!"0".equals(props.getProperty("usage.activeTasks")))
                throw new AssertionError("metadata activeTasks should be zero");
        }

        lease.close();
        runtime.close();
        System.out.println("[KAI-MODEL-METADATA-CONTENTION-SELFTEST] PASS version=" + KAIVersion.VERSION);
    }
}
