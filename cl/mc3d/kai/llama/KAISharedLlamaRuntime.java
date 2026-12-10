package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAILocalInferenceRequest;
import cl.mc3d.kai.KAILocalInferenceResponse;
import cl.mc3d.kai.KAILocalModelClient;
import cl.mc3d.kai.KAILocalModelServer;
import cl.mc3d.kai.KAIModelFailoverManager;
import cl.mc3d.kai.KAIModelKey;
import cl.mc3d.kai.KAIModelLease;
import cl.mc3d.kai.KAIModelPlacementDecision;
import cl.mc3d.kai.KAIModelPlacementPolicy;
import cl.mc3d.kai.KAIModelPlacement;
import cl.mc3d.kai.KAIModelResidency;
import cl.mc3d.kai.KAIModelResidencyManager;
import cl.mc3d.kai.KAIModelResidencyState;
import cl.mc3d.kai.KAIModelRetentionMode;
import cl.mc3d.kai.KAIModelRuntimeRegistry;
import cl.mc3d.kai.KAIModelUse;
import cl.mc3d.kai.KAINodeRuntime;
import cl.mc3d.kai.KAIResourceManager;
import cl.mc3d.kai.KAIHostWorkingSetEstimator;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * v6.42.0 node-local shared LLAMA/GGUF runtime.
 *
 * <p>This class is the missing composition layer between the low-level
 * {@link KAILlamaRuntime} and KAI's node-local model residency subsystem. The
 * first JVM that opens a GGUF wins the OS-backed model lease, admits the model
 * through {@link KAIResourceManager}, loads the weights and publishes a
 * loopback {@link KAILocalModelServer}. Sibling JVMs do not load the weights a
 * second time; they delegate inference to the owner through
 * {@link KAILocalModelClient}.</p>
 *
 * <p>Closing a KAISharedLlamaRuntime closes only the consumer handle. The model
 * deliberately remains resident until KAI evicts it or the owner JVM exits.
 * This is required for Chat/Planner requests to reuse a multi-GB GGUF without
 * reloading it for every task.</p>
 */
public final class KAISharedLlamaRuntime implements AutoCloseable {

    public static final String MODEL_KIND = "LLAMA_GGUF";
    public static final String EMBEDDING_MODEL_KIND = "TEXT_EMBEDDING_GGUF";
    public static final String VERSION = "v6.54.4";
    private static final String EMBED_REQUEST_PREFIX = "\u0000KAI_EMBED_V1|";
    private static final String EMBED_RESPONSE_PREFIX = "KAI_EMBED_RESULT_V1|";

    private static final ConcurrentHashMap<String, OwnerState> LOCAL_OWNERS = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, Object> LOAD_LOCKS = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, LifecycleCounters> LIFECYCLE = new ConcurrentHashMap<>();
    // v6.42.0: KAICudaQ4KRuntime is process-wide. Hold this lock for the full
    // GPU prompt so another logical model cannot replace the production CUDA
    // scope between promotion/preload and decode. Same-model inference is
    // already serialized by OwnerState.inferenceLock.
    private static final ReentrantLock CUDA_PROMPT_SCOPE_LOCK = new ReentrantLock();

    private final KAIModelKey modelKey;
    private final KAINodeRuntime nodeRuntime;
    private final OpenOptions openOptions;
    private final RuntimeRole runtimeRole;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private KAISharedLlamaRuntime(KAIModelKey modelKey, KAINodeRuntime nodeRuntime, OpenOptions openOptions, RuntimeRole runtimeRole) {
        this.modelKey = Objects.requireNonNull(modelKey, "modelKey");
        this.nodeRuntime = Objects.requireNonNull(nodeRuntime, "nodeRuntime");
        this.openOptions = Objects.requireNonNull(openOptions, "openOptions");
        this.runtimeRole = runtimeRole == null ? RuntimeRole.GENERATIVE : runtimeRole;
    }

    private enum RuntimeRole { GENERATIVE, EMBEDDING }

    /** Opens or attaches to the node-local owner for one generative GGUF. */
    public static KAISharedLlamaRuntime open(Path gguf) {
        return openInternal(gguf, OpenOptions.defaults(), RuntimeRole.GENERATIVE);
    }

    /** Opens or attaches to the node-local owner for one generative GGUF. */
    public static KAISharedLlamaRuntime open(Path gguf, OpenOptions options) {
        return openInternal(gguf, options, RuntimeRole.GENERATIVE);
    }

    /**
     * Opens a GGUF as a retrieval-only embedding runtime. It has an independent
     * model identity and service trace from the generative LLAMA runtime, so
     * Retrieval never implicitly starts a General LLM.
     */
    public static KAISharedLlamaRuntime openEmbedding(Path gguf) {
        return openInternal(gguf, OpenOptions.defaults(), RuntimeRole.EMBEDDING);
    }

    public static KAISharedLlamaRuntime openEmbedding(Path gguf, OpenOptions options) {
        return openInternal(gguf, options, RuntimeRole.EMBEDDING);
    }

    private static KAISharedLlamaRuntime openInternal(Path gguf, OpenOptions options, RuntimeRole role) {
        Objects.requireNonNull(gguf, "gguf");
        options = options == null ? OpenOptions.defaults() : options.normalized();
        role = role == null ? RuntimeRole.GENERATIVE : role;
        Path path = gguf.toAbsolutePath().normalize();
        String service = role == RuntimeRole.EMBEDDING ? "TEXT_EMBEDDING_OPEN" : "LLAMA_OPEN";
        String entry = role == RuntimeRole.EMBEDDING ? "KAISharedTextEmbeddingRuntime.open" : "KAISharedLlamaRuntime.open";
        String requestId = KAIEngineServiceTrace.newRequestId();
        String correlationId = KAIEngineServiceTrace.correlationId(requestId, null);
        long started = System.nanoTime();
        long fileBytes = -1L;
        try { if (Files.isRegularFile(path)) fileBytes = Files.size(path); } catch (Exception ignored) { }
        KAIEngineServiceTrace.log("CALL", service, requestId, correlationId,
                "entry", entry,
                "modelPath", path,
                "modelBytes", fileBytes,
                "deviceOrdinal", options.deviceOrdinal(),
                "ownerWaitMs", options.ownerWaitMs(),
                "runtimeRole", role.name(),
                "thread", Thread.currentThread().getName());
        try {
            if (!Files.isRegularFile(path)) {
                throw new IllegalArgumentException((role == RuntimeRole.EMBEDDING ? "Embedding" : "LLAMA") + " GGUF is not a regular file: " + path);
            }

            KAINodeRuntime runtime = KAINodeRuntime.start();
            Map<String, String> qualifiers = new HashMap<>();
            qualifiers.put("adapter", role == RuntimeRole.EMBEDDING ? "KAI_TEXT_EMBEDDING" : "KAI_LLAMA");
            qualifiers.put("sharedRuntime", "1");
            String modelKind = role == RuntimeRole.EMBEDDING ? EMBEDDING_MODEL_KIND : MODEL_KIND;
            KAIModelKey key = KAIModelKey.of(modelKind, path, qualifiers);

            KAISharedLlamaRuntime handle = new KAISharedLlamaRuntime(key, runtime, options, role);
            counters(key).handlesOpened.incrementAndGet();
            handle.ensureOwnerOrProxy();
            KAIModelResidency residency = handle.residency().orElse(null);
            KAIEngineServiceTrace.log("RETURN", service, requestId, correlationId,
                    "modelId", key.id(),
                    "localOwner", handle.localOwner(),
                    "state", residency == null ? null : residency.state(),
                    "placement", residency == null ? null : residency.placement(),
                    "ownerInstanceId", residency == null ? "" : residency.ownerInstanceId(),
                    "ownerRuntimeId", residency == null ? "" : residency.ownerRuntimeId(),
                    "elapsedMs", (System.nanoTime() - started) / 1_000_000L);
            return handle;
        } catch (RuntimeException | Error failure) {
            KAIEngineServiceTrace.log("FAILED", service, requestId, correlationId,
                    "phase", "OPEN",
                    "modelPath", path,
                    "errorClass", failure.getClass().getName(),
                    "error", failure.getMessage(),
                    "elapsedMs", (System.nanoTime() - started) / 1_000_000L);
            throw failure;
        }
    }

    public KAIModelKey modelKey() { return modelKey; }

    /** True when this JVM owns and hosts the actual KAILlamaRuntime. */
    public boolean localOwner() {
        OwnerState state = LOCAL_OWNERS.get(modelKey.id());
        return state != null && state.ready();
    }

    /** Current owner metadata, including placement and loopback endpoint. */
    public Optional<KAIModelResidency> residency() {
        return KAIModelResidencyManager.find(modelKey);
    }

    /** Lifecycle diagnostics used by certification/observability; no model data is exposed. */
    public Diagnostics diagnostics() {
        LifecycleCounters c = counters(modelKey);
        KAIModelResidency r = KAIModelResidencyManager.find(modelKey).orElse(null);
        return new Diagnostics(
                modelKey.id(),
                localOwner(),
                r == null ? null : r.state(),
                r == null ? null : r.placement(),
                r == null ? "" : r.ownerInstanceId(),
                r == null ? "" : r.ownerRuntimeId(),
                c.handlesOpened.get(),
                c.localAttachCount.get(),
                c.proxyAttachCount.get(),
                c.loadCount.get(),
                c.localGenerationCount.get(),
                c.delegatedGenerationCount.get(),
                c.failoverLoadCount.get());
    }

    public record Diagnostics(String modelId, boolean localOwner,
            KAIModelResidencyState state, cl.mc3d.kai.KAIModelPlacement placement,
            String ownerInstanceId, String ownerRuntimeId,
            long handlesOpened, long localAttachCount, long proxyAttachCount,
            long loadCount, long localGenerationCount, long delegatedGenerationCount,
            long failoverLoadCount) { }

    /**
     * Generates one assistant response using deterministic/default generation
     * settings. The owner performs inference locally; sibling JVMs delegate.
     */
    public String generate(String prompt) {
        return generate(prompt, null, null);
    }

    /**
     * Same Engine service entry point with caller-provided trace identifiers.
     * Existing callers may continue using {@link #generate(String)}.
     */
    public String generate(String prompt, String requestId, String correlationId) {
        if (runtimeRole == RuntimeRole.EMBEDDING) {
            throw new IllegalStateException("TEXT_EMBEDDING_GGUF runtime does not expose text generation");
        }
        if (prompt == null || prompt.isBlank()) {
            throw new IllegalArgumentException("LLAMA prompt must not be null or blank");
        }
        ensureHandleOpen();
        requestId = requestId == null || requestId.isBlank()
                ? KAIEngineServiceTrace.newRequestId() : requestId.trim();
        correlationId = KAIEngineServiceTrace.correlationId(requestId, correlationId);
        long started = System.nanoTime();
        KAIModelResidency before = KAIModelResidencyManager.find(modelKey).orElse(null);
        KAIEngineServiceTrace.log("CALL", "LLAMA_GENERATE", requestId, correlationId,
                "entry", "KAISharedLlamaRuntime.generate",
                "modelId", modelKey.id(),
                "modelPath", modelKey.path(),
                "modelBytes", modelKey.size(),
                "localOwner", localOwner(),
                "state", before == null ? null : before.state(),
                "placement", before == null ? null : before.placement(),
                "requestedContext", openOptions.generation().contextSize(),
                "requestedMaxTokens", openOptions.generation().maxTokens(),
                "applyChatTemplate", openOptions.generation().applyChatTemplate(),
                "promptChars", prompt.length(),
                "promptSha256", KAIEngineServiceTrace.promptSha256(prompt),
                "prompt", KAIEngineServiceTrace.promptForLog(prompt),
                "thread", Thread.currentThread().getName());
        KAIEngineServiceTrace.log("PROMPT_RECEIVED", "LLAMA_GENERATE", requestId, correlationId,
                "modelId", modelKey.id(),
                "promptChars", prompt.length(),
                "prompt", KAIEngineServiceTrace.promptForLog(prompt));

        try {
            OwnerState local = LOCAL_OWNERS.get(modelKey.id());
            if (local != null && local.ready()) {
                counters(modelKey).localGenerationCount.incrementAndGet();
                return local.generate(prompt, openOptions.generation(), requestId, correlationId, "LOCAL_CALL");
            }

            KAIModelResidency owner = readyOwnerOrRecover();
            try {
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=DELEGATE_BEGIN model=" + modelKey.id()
                        + " owner=" + owner.ownerInstanceId() + "/" + owner.ownerRuntimeId());
                KAILocalInferenceRequest request = new KAILocalInferenceRequest(
                        requestId, modelKey.id(), prompt, true);
                KAILocalInferenceResponse response = KAILocalModelClient.infer(owner, request);
                if (!response.success()) {
                    throw new IllegalStateException("LLAMA owner rejected inference: " + response.error());
                }
                counters(modelKey).delegatedGenerationCount.incrementAndGet();
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=DELEGATE_COMPLETED model=" + modelKey.id()
                        + " ownerRuntime=" + response.ownerRuntimeId()
                        + " elapsedMs=" + (response.elapsedNanos() / 1_000_000L));
                KAIEngineServiceTrace.log("RETURN", "LLAMA_GENERATE", requestId, correlationId,
                        "scope", "CALLER_PROXY",
                        "modelId", modelKey.id(),
                        "delegated", true,
                        "ownerRuntimeId", response.ownerRuntimeId(),
                        "outputChars", response.output() == null ? 0 : response.output().length(),
                        "output", KAIEngineServiceTrace.outputForLog(response.output()),
                        "elapsedMs", (System.nanoTime() - started) / 1_000_000L);
                return response.output();
            } catch (RuntimeException delegationFailure) {
                // A sibling can die between owner discovery and IPC. Take over only
                // after the OS lease becomes available; never steal a live owner.
                System.err.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=DELEGATE_FAILED model=" + modelKey.id()
                        + " error=" + delegationFailure);
                OwnerState recovered = tryRecoverLocalOwner();
                if (recovered != null) {
                    counters(modelKey).localGenerationCount.incrementAndGet();
                    return recovered.generate(prompt, openOptions.generation(), requestId, correlationId, "FAILOVER_LOCAL");
                }
                throw delegationFailure;
            }
        } catch (RuntimeException | Error failure) {
            KAIEngineServiceTrace.log("FAILED", "LLAMA_GENERATE", requestId, correlationId,
                    "scope", "ENTRY",
                    "phase", "DISPATCH_OR_GENERATE",
                    "modelId", modelKey.id(),
                    "errorClass", failure.getClass().getName(),
                    "error", failure.getMessage(),
                    "elapsedMs", (System.nanoTime() - started) / 1_000_000L);
            throw failure;
        }
    }

    /** Explicitly asks KAI to unload this model if the owner is idle/evictable. */
    public boolean evictIfIdle() {
        ensureHandleOpen();
        OwnerState local = LOCAL_OWNERS.get(modelKey.id());
        if (local != null && local.ready()) {
            return KAIModelRuntimeRegistry.evictLocal(modelKey.id());
        }
        KAIModelResidency owner = KAIModelResidencyManager.find(modelKey).orElse(null);
        return owner != null && KAILocalModelClient.requestEviction(owner);
    }

    /**
     * Handle close follows the generic node-local retention policy. CACHED and
     * PINNED runtimes remain available for reuse; TRANSIENT unloads when idle.
     */
    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            KAIModelResidency residency = KAIModelResidencyManager.find(modelKey).orElse(null);
            KAIModelRetentionMode retention = residency == null
                    ? KAIModelRetentionMode.CACHED : residency.retentionMode();
            boolean evicted = false;
            if (retention == KAIModelRetentionMode.TRANSIENT
                    && residency != null && residency.ownedBy(nodeRuntime) && residency.canEvict()) {
                evicted = KAIModelRuntimeRegistry.evictLocal(modelKey.id());
            }
            System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=HANDLE_CLOSE model=" + modelKey.id()
                    + " localOwner=" + localOwner() + " retention=" + retention
                    + " transientEvicted=" + evicted);
        }
    }


    /** Pooling policy for retrieval embeddings. */
    public enum EmbeddingPooling { MEAN, LAST }

    /**
     * Embedding inference options. maxTokens is capped again by the GGUF's
     * trained context. addSpecial controls tokenizer BOS/special-token insertion.
     */
    public record EmbeddingOptions(int maxTokens, EmbeddingPooling pooling,
            boolean normalize, boolean addSpecial) {
        public EmbeddingOptions {
            if (maxTokens <= 0) maxTokens = 512;
            pooling = pooling == null ? EmbeddingPooling.MEAN : pooling;
        }
        public static EmbeddingOptions defaults() {
            return new EmbeddingOptions(
                    Math.max(1, Integer.getInteger("kai.llama.embedding.maxTokens", 512)),
                    embeddingPooling(System.getProperty("kai.llama.embedding.pooling", "MEAN")),
                    !Boolean.getBoolean("kai.llama.embedding.normalize.disabled"),
                    !Boolean.getBoolean("kai.llama.embedding.special.disabled"));
        }
        EmbeddingOptions normalized() { return new EmbeddingOptions(maxTokens, pooling, normalize, addSpecial); }
    }

    /** One immutable real-model embedding result. */
    public record EmbeddingResult(float[] vector, int tokenCount, int dimensions,
            boolean truncated, EmbeddingPooling pooling, boolean normalized,
            long elapsedNanos) {
        public EmbeddingResult {
            if (vector == null || vector.length == 0) throw new IllegalArgumentException("embedding vector is empty");
            if (tokenCount <= 0 || dimensions != vector.length || elapsedNanos < 0L)
                throw new IllegalArgumentException("invalid embedding result");
            for (float v : vector) if (!Float.isFinite(v))
                throw new IllegalArgumentException("embedding contains non-finite value");
            pooling = pooling == null ? EmbeddingPooling.MEAN : pooling;
            vector = vector.clone();
        }
        @Override public float[] vector() { return vector.clone(); }
    }

    public EmbeddingResult embed(String text) {
        return embed(text, EmbeddingOptions.defaults());
    }

    /**
     * Produces a text embedding through the same node-local ownership,
     * admission, IPC/failover and retention path used by generation.
     */
    public EmbeddingResult embed(String text, EmbeddingOptions options) {
        if (runtimeRole != RuntimeRole.EMBEDDING) {
            throw new IllegalStateException("General LLAMA runtime does not expose retrieval embeddings; open KAISharedTextEmbeddingRuntime/TEXT_EMBEDDING_GGUF instead");
        }
        if (text == null || text.isBlank()) throw new IllegalArgumentException("embedding text is blank");
        ensureHandleOpen();
        options = options == null ? EmbeddingOptions.defaults() : options.normalized();
        OwnerState local = LOCAL_OWNERS.get(modelKey.id());
        if (local != null && local.ready()) return local.embed(text, options);

        KAIModelResidency owner = readyOwnerOrRecover();
        try {
            String requestId = KAIEngineServiceTrace.newRequestId();
            String wire = encodeEmbeddingRequest(text, options);
            KAILocalInferenceRequest request = new KAILocalInferenceRequest(requestId, modelKey.id(), wire, true);
            KAILocalInferenceResponse response = KAILocalModelClient.infer(owner, request);
            if (!response.success()) throw new IllegalStateException("Embedding owner rejected request: " + response.error());
            return decodeEmbeddingResponse(response.output());
        } catch (RuntimeException delegationFailure) {
            OwnerState recovered = tryRecoverLocalOwner();
            if (recovered != null) return recovered.embed(text, options);
            throw delegationFailure;
        }
    }

    private static EmbeddingPooling embeddingPooling(String value) {
        try { return EmbeddingPooling.valueOf(value == null ? "MEAN" : value.trim().toUpperCase(java.util.Locale.ROOT)); }
        catch (Exception ignored) { return EmbeddingPooling.MEAN; }
    }

    private static boolean embeddingRequest(String prompt) {
        return prompt != null && prompt.startsWith(EMBED_REQUEST_PREFIX);
    }

    private static String encodeEmbeddingRequest(String text, EmbeddingOptions options) {
        String encoded = Base64.getUrlEncoder().withoutPadding().encodeToString(text.getBytes(StandardCharsets.UTF_8));
        return EMBED_REQUEST_PREFIX + options.maxTokens() + "|" + options.pooling().name() + "|"
                + options.normalize() + "|" + options.addSpecial() + "|" + encoded;
    }

    private static EmbeddingWireRequest decodeEmbeddingRequest(String wire) {
        if (!embeddingRequest(wire)) throw new IllegalArgumentException("not an embedding request");
        String[] p = wire.substring(EMBED_REQUEST_PREFIX.length()).split("\\|", 5);
        if (p.length != 5) throw new IllegalArgumentException("invalid embedding request");
        int max = Integer.parseInt(p[0]);
        EmbeddingPooling pooling = embeddingPooling(p[1]);
        boolean normalize = Boolean.parseBoolean(p[2]);
        boolean addSpecial = Boolean.parseBoolean(p[3]);
        String text = new String(Base64.getUrlDecoder().decode(p[4]), StandardCharsets.UTF_8);
        return new EmbeddingWireRequest(text, new EmbeddingOptions(max, pooling, normalize, addSpecial));
    }

    private static String encodeEmbeddingResponse(EmbeddingResult result) {
        float[] vector = result.vector();
        ByteBuffer b = ByteBuffer.allocate(vector.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : vector) b.putFloat(v);
        return EMBED_RESPONSE_PREFIX + result.tokenCount() + "|" + result.dimensions() + "|"
                + result.truncated() + "|" + result.pooling().name() + "|" + result.normalized() + "|"
                + result.elapsedNanos() + "|" + Base64.getUrlEncoder().withoutPadding().encodeToString(b.array());
    }

    private static EmbeddingResult decodeEmbeddingResponse(String wire) {
        if (wire == null || !wire.startsWith(EMBED_RESPONSE_PREFIX))
            throw new IllegalArgumentException("invalid embedding response");
        String[] p = wire.substring(EMBED_RESPONSE_PREFIX.length()).split("\\|", 7);
        if (p.length != 7) throw new IllegalArgumentException("invalid embedding response fields");
        int tokens = Integer.parseInt(p[0]); int dims = Integer.parseInt(p[1]);
        boolean truncated = Boolean.parseBoolean(p[2]); EmbeddingPooling pooling = embeddingPooling(p[3]);
        boolean normalized = Boolean.parseBoolean(p[4]); long elapsed = Long.parseLong(p[5]);
        byte[] raw = Base64.getUrlDecoder().decode(p[6]);
        if (raw.length != dims * Float.BYTES) throw new IllegalArgumentException("embedding response dimension mismatch");
        ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN); float[] vector = new float[dims];
        for (int i = 0; i < dims; i++) vector[i] = b.getFloat();
        return new EmbeddingResult(vector, tokens, dims, truncated, pooling, normalized, elapsed);
    }

    private record EmbeddingWireRequest(String text, EmbeddingOptions options) { }

    private static boolean embeddingMode(KAIModelKey key) {
        return key != null && EMBEDDING_MODEL_KIND.equals(key.kind());
    }

    private static String sharedPrefix(KAIModelKey key) {
        return embeddingMode(key) ? "[KAI-EMBEDDING-SHARED]" : "[KAI-LLAMA-SHARED]";
    }

    private void ensureOwnerOrProxy() {
        OwnerState local = LOCAL_OWNERS.get(modelKey.id());
        if (local != null && local.ready()) {
            counters(modelKey).localAttachCount.incrementAndGet();
            System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=REUSE_LOCAL model=" + modelKey.id());
            return;
        }

        Optional<KAIModelResidency> visible = KAIModelResidencyManager.find(modelKey);
        if (visible.isPresent() && !visible.get().ownedBy(nodeRuntime)) {
            KAIModelResidency owner = awaitReadyOwner();
            counters(modelKey).proxyAttachCount.incrementAndGet();
            System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=ATTACH_REMOTE model=" + modelKey.id()
                    + " owner=" + owner.ownerInstanceId() + "/" + owner.ownerRuntimeId());
            return;
        }

        Object lock = LOAD_LOCKS.computeIfAbsent(modelKey.id(), id -> new Object());
        synchronized (lock) {
            local = LOCAL_OWNERS.get(modelKey.id());
            if (local != null && local.ready()) {
                counters(modelKey).localAttachCount.incrementAndGet();
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=REUSE_LOCAL model=" + modelKey.id());
                return;
            }

            visible = KAIModelResidencyManager.find(modelKey);
            if (visible.isPresent() && !visible.get().ownedBy(nodeRuntime)) {
                KAIModelResidency owner = awaitReadyOwner();
                counters(modelKey).proxyAttachCount.incrementAndGet();
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(modelKey)) + " stage=ATTACH_REMOTE model=" + modelKey.id()
                        + " owner=" + owner.ownerInstanceId() + "/" + owner.ownerRuntimeId());
                return;
            }

            Optional<KAIModelLease> lease = KAIModelFailoverManager.tryTakeover(modelKey, nodeRuntime);
            if (lease.isPresent() && lease.get().runtime().runtimeId().equals(nodeRuntime.runtimeId())) {
                OwnerState loaded = OwnerState.load(modelKey, lease.get(), openOptions);
                LOCAL_OWNERS.put(modelKey.id(), loaded);
                return;
            }
        }

        // Another JVM won between the checks and tryTakeover().
        awaitReadyOwner();
    }

    private KAIModelResidency awaitReadyOwner() {
        return KAIModelFailoverManager.awaitReadyOwner(modelKey, openOptions.ownerWaitMs())
                .orElseThrow(() -> new IllegalStateException(
                        "LLAMA model owner did not become ready within " + openOptions.ownerWaitMs()
                        + " ms: " + modelKey));
    }

    private KAIModelResidency readyOwnerOrRecover() {
        Optional<KAIModelResidency> current = KAIModelResidencyManager.find(modelKey);
        if (current.isPresent()) {
            KAIModelResidency r = current.get();
            if ((r.state() == KAIModelResidencyState.CPU_RESIDENT
                    || r.state() == KAIModelResidencyState.GPU_RESIDENT)
                    && r.hasLocalEndpoint()) {
                return r;
            }
        }
        OwnerState recovered = tryRecoverLocalOwner();
        if (recovered != null) {
            return KAIModelResidencyManager.find(modelKey)
                    .orElseThrow(() -> new IllegalStateException("Recovered LLAMA owner metadata is unavailable"));
        }
        return awaitReadyOwner();
    }

    private OwnerState tryRecoverLocalOwner() {
        Object lock = LOAD_LOCKS.computeIfAbsent(modelKey.id(), id -> new Object());
        synchronized (lock) {
            OwnerState local = LOCAL_OWNERS.get(modelKey.id());
            if (local != null && local.ready()) return local;
            Optional<KAIModelLease> lease = KAIModelFailoverManager.tryTakeover(modelKey, nodeRuntime);
            if (lease.isEmpty()) return null;
            OwnerState loaded = OwnerState.load(modelKey, lease.get(), openOptions);
            LOCAL_OWNERS.put(modelKey.id(), loaded);
            return loaded;
        }
    }

    private void ensureHandleOpen() {
        if (closed.get()) throw new IllegalStateException("KAISharedLlamaRuntime handle is closed");
    }

    /** Opening/admission settings. Generation values are owner-side defaults. */
    public record OpenOptions(int deviceOrdinal, long ownerWaitMs, GenerationOptions generation) {
        public OpenOptions {
            if (deviceOrdinal < 0) deviceOrdinal = 0;
            if (ownerWaitMs <= 0L) ownerWaitMs = KAIModelFailoverManager.recoveryWaitTimeoutMs();
            generation = generation == null ? GenerationOptions.defaults() : generation.normalized();
        }
        public static OpenOptions defaults() {
            return new OpenOptions(
                    Math.max(0, Integer.getInteger("kai.llama.deviceOrdinal", 0)),
                    KAIModelFailoverManager.recoveryWaitTimeoutMs(),
                    GenerationOptions.defaults());
        }
        OpenOptions normalized() { return new OpenOptions(deviceOrdinal, ownerWaitMs, generation); }
    }

    /** Conservative V6.39.0 interactive generation policy. */
    public record GenerationOptions(int maxTokens, int contextSize, boolean applyChatTemplate) {
        public GenerationOptions {
            if (maxTokens <= 0) maxTokens = 256;
            if (contextSize <= 0) contextSize = 4096;
        }
        public static GenerationOptions defaults() {
            return new GenerationOptions(
                    Math.max(1, Integer.getInteger("kai.llama.maxTokens", 256)),
                    Math.max(256, Integer.getInteger("kai.llama.contextSize", 4096)),
                    !Boolean.getBoolean("kai.llama.chatTemplate.disabled"));
        }
        GenerationOptions normalized() { return new GenerationOptions(maxTokens, contextSize, applyChatTemplate); }
    }

    private static LifecycleCounters counters(KAIModelKey key) {
        return LIFECYCLE.computeIfAbsent(key.id(), ignored -> new LifecycleCounters());
    }

    private static final class LifecycleCounters {
        final AtomicLong handlesOpened = new AtomicLong();
        final AtomicLong localAttachCount = new AtomicLong();
        final AtomicLong proxyAttachCount = new AtomicLong();
        final AtomicLong loadCount = new AtomicLong();
        final AtomicLong localGenerationCount = new AtomicLong();
        final AtomicLong delegatedGenerationCount = new AtomicLong();
        final AtomicLong failoverLoadCount = new AtomicLong();
    }

    /** JVM-local heavyweight owner. There is at most one per model key. */
    private static final class OwnerState {
        final KAIModelKey key;
        final KAIModelLease lease;
        final KAILlamaRuntime llama;
        final KAILlamaModel model;
        final KAIModelPlacementDecision placement;
        final KAILocalModelServer server;
        final KAIModelRuntimeRegistry.Registration registration;
        final GenerationOptions defaultGeneration;
        final boolean gpuPrimaryHostAdmissionAtLoad;
        final ReentrantLock inferenceLock = new ReentrantLock(true);
        final AtomicBoolean unloaded = new AtomicBoolean(false);

        private OwnerState(KAIModelKey key, KAIModelLease lease, KAILlamaRuntime llama,
                KAILlamaModel model, KAIModelPlacementDecision placement,
                KAILocalModelServer server, KAIModelRuntimeRegistry.Registration registration,
                GenerationOptions defaultGeneration, boolean gpuPrimaryHostAdmissionAtLoad) {
            this.key = key;
            this.lease = lease;
            this.llama = llama;
            this.model = model;
            this.placement = placement;
            this.server = server;
            this.registration = registration;
            this.defaultGeneration = defaultGeneration;
            this.gpuPrimaryHostAdmissionAtLoad = gpuPrimaryHostAdmissionAtLoad;
        }

        static OwnerState load(KAIModelKey key, KAIModelLease lease, OpenOptions options) {
            KAILlamaRuntime llama = null;
            KAILlamaModel model = null;
            KAILocalModelServer server = null;
            KAIModelRuntimeRegistry.Registration registration = null;
            try {
                // v6.54.3 iteration 2: adaptive GPU-primary host working-set admission; v6.54.2 iteration 1 separated cache residency from the host
                // working set needed by a GPU-primary execution. A positive VRAM
                // preflight plus a previously certified CUDA driver may use the
                // reduced GPU-primary transient floor. If placement or CUDA later
                // falls back to CPU, generic host admission is revalidated before
                // CPU execution is allowed.
                KAIModelPlacementDecision placementPreflight =
                        KAIModelPlacementPolicy.decide(key, options.deviceOrdinal());
                boolean cudaDriverCertifiedBeforeLoad = Boolean.getBoolean("kai.cuda.driver.certified")
                        || Boolean.getBoolean("kai.cuda.compute.ready");
                boolean gpuPrimaryHostProfile = placementPreflight.gpu() && cudaDriverCertifiedBeforeLoad;

                KAIResourceManager.HostExecutionAdmission hostAdmission = gpuPrimaryHostProfile
                        ? KAIResourceManager.admitGpuPrimaryHostForExecution(
                                key, Math.max(0L, key.size()), lease.retentionMode(),
                                lease.evictable() && !lease.pinned(),
                                placementPreflight.requiredVramBytes(),
                                placementPreflight.freeVramBytes())
                        : KAIResourceManager.admitGenericHostForExecution(
                                key, Math.max(0L, key.size()), lease.retentionMode(),
                                lease.evictable() && !lease.pinned());

                KAIResourceManager.PlacementAdmission admission =
                        KAIResourceManager.admitPlacement(key, options.deviceOrdinal());
                KAIModelPlacementDecision placement = admission.decision();

                // Placement can change after VRAM reclaim/races. Never carry the
                // reduced CUDA floor into a CPU load path.
                if (gpuPrimaryHostProfile && !placement.gpu()) {
                    hostAdmission = KAIResourceManager.admitCpuFallbackHostForExecution(
                            key, Math.max(0L, key.size()), lease.retentionMode(),
                            lease.evictable() && !lease.pinned(),
                            "PLACEMENT_CHANGED_TO_CPU");
                    gpuPrimaryHostProfile = false;
                }

                if (hostAdmission.effectiveRetention() != lease.retentionMode()) {
                    lease.configurePressureRetention(hostAdmission.effectiveRetention(), hostAdmission.reason());
                }
                lease.markPlacement(placement);
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                        + " stage=HOST_ADMISSION_PROFILE model=" + key.id()
                        + " profile=" + (gpuPrimaryHostProfile ? "LLAMA_CUDA_GPU_PRIMARY" : "GENERIC")
                        + " placementPreflight=" + placementPreflight.placement()
                        + " placement=" + placement.placement()
                        + " cudaDriverCertifiedBeforeLoad=" + cudaDriverCertifiedBeforeLoad
                        + " executionFloorBytes=" + hostAdmission.executionFloorBytes()
                        + " effectiveFreeBytes=" + hostAdmission.effectiveFreeBytes()
                        + " requestedRetention=" + hostAdmission.requestedRetention()
                        + " effectiveRetention=" + hostAdmission.effectiveRetention()
                        + " fullPageInAllowed=" + hostAdmission.fullPageInAllowed());

                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key)) + " stage=LOAD_BEGIN model=" + key.id()
                        + " placement=" + placement.placement()
                        + " retention=" + lease.retentionMode()
                        + " fullPageInAllowed=" + hostAdmission.fullPageInAllowed()
                        + " path=" + key.path());

                llama = new KAILlamaRuntime(
                        new KAICpuFallbackCompute(),
                        new KAIBasicGGUFLoader(),
                        new KAIBasicTokenizerEngine(),
                        new KAIBasicForwardInferenceEngine(),
                        new KAIBasicSamplingEngine());
                llama.backendInit();

                KAILlamaModelParams params = llama.modelDefaultParams();
                params.mainGpu = options.deviceOrdinal();
                params.backend = placement.gpu() ? KAILlamaBackend.CUDA_CPU : KAILlamaBackend.CPU;
                params.gpuOffload = placement.gpu();
                params.gpuLayers = placement.gpu() ? -1 : 0;
                params.validate();
                model = llama.modelLoadFromFile(key.path().toString(), params);

                // V6.39.0: resource placement is not execution authority. A model
                // becomes GPU_RESIDENT only after the direct CUDA production
                // chain has passed its numerical gates and resident preload.
                KAICudaProductionBootstrap.Result cudaBootstrap = null;
                if (placement.gpu()) {
                    // v6.42.0: loading/failover of another model must not reset
                    // the process-wide CUDA runtime while a current GPU prompt
                    // is inside decode(). Use the same scope lock as generate().
                    CUDA_PROMPT_SCOPE_LOCK.lock();
                    try {
                        cudaBootstrap = KAICudaProductionBootstrap.bootstrap(
                                model, options.deviceOrdinal(), (embeddingMode(key) ? "KAISharedTextEmbeddingRuntime:" : "KAISharedLlamaRuntime:") + key.id());
                        if (cudaBootstrap.ready()) {
                            KAICudaQ4KRuntime.bindModelScope(key.id());
                        }
                    } finally {
                        CUDA_PROMPT_SCOPE_LOCK.unlock();
                    }
                }
                final boolean cudaReadyAtLoad = placement.gpu()
                        && cudaBootstrap != null && cudaBootstrap.ready();

                // The reduced floor is valid only while CUDA remains the primary
                // execution authority. If model-specific bootstrap fails, demand
                // the original generic floor before allowing CPU fallback. A
                // rejection here is caught by the existing load cleanup path.
                if (gpuPrimaryHostProfile && !cudaReadyAtLoad) {
                    KAIResourceManager.HostExecutionAdmission cpuFallbackAdmission =
                            KAIResourceManager.admitCpuFallbackHostForExecution(
                                    key, Math.max(0L, key.size()), lease.retentionMode(),
                                    lease.evictable() && !lease.pinned(),
                                    "CUDA_MODEL_BOOTSTRAP_NOT_READY");
                    hostAdmission = cpuFallbackAdmission;
                    gpuPrimaryHostProfile = false;
                    if (hostAdmission.effectiveRetention() != lease.retentionMode()) {
                        lease.configurePressureRetention(hostAdmission.effectiveRetention(), hostAdmission.reason());
                    }
                    System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                            + " stage=HOST_ADMISSION_REVALIDATED model=" + key.id()
                            + " profile=GENERIC reason=CUDA_MODEL_BOOTSTRAP_NOT_READY"
                            + " executionFloorBytes=" + hostAdmission.executionFloorBytes()
                            + " effectiveFreeBytes=" + hostAdmission.effectiveFreeBytes());
                }

                final KAILlamaRuntime ownerLlama = llama;
                final KAILlamaModel ownerModel = model;
                final KAIModelPlacementDecision ownerPlacement = placement;
                final GenerationOptions generation = options.generation();
                final OwnerState[] holder = new OwnerState[1];

                // Server is published before RESIDENT; KAILocalModelServer rejects
                // user requests until the lease reaches a resident state.
                server = KAILocalModelServer.start(lease, request -> {
                    OwnerState owner = holder[0];
                    if (owner == null) {
                        return KAILocalInferenceResponse.error(request, "LLAMA_OWNER_INITIALIZING",
                                lease.runtime().instanceId(), lease.runtime().runtimeId(), 0L);
                    }
                    long start = System.nanoTime();
                    String ipcCorrelationId = KAIEngineServiceTrace.correlationId(request.requestId(), null);
                    boolean embeddingRequest = embeddingRequest(request.prompt());
                    String serviceName = embeddingRequest ? "TEXT_EMBEDDING_INFER" : "LLAMA_GENERATE";
                    KAIEngineServiceTrace.log("CALL", serviceName, request.requestId(), ipcCorrelationId,
                            "entry", embeddingRequest ? "KAISharedTextEmbeddingRuntime" : "KAILocalModelServer",
                            "transport", "LOOPBACK_IPC",
                            "modelId", request.modelId(),
                            "inputChars", request.prompt().length(),
                            "thread", Thread.currentThread().getName());
                    try {
                        String output;
                        if (embeddingRequest) {
                            if (!embeddingMode(owner.key)) throw new IllegalStateException("General LLAMA owner rejects retrieval embedding requests");
                            EmbeddingWireRequest embedding = decodeEmbeddingRequest(request.prompt());
                            output = encodeEmbeddingResponse(owner.embed(embedding.text(), embedding.options()));
                        } else {
                            if (embeddingMode(owner.key)) throw new IllegalStateException("TEXT_EMBEDDING_GGUF runtime rejects generative requests");
                            output = owner.generate(request.prompt(), owner.defaultGeneration,
                                    request.requestId(), ipcCorrelationId, "OWNER_IPC");
                        }
                        return KAILocalInferenceResponse.ok(request, output,
                                lease.runtime().instanceId(), lease.runtime().runtimeId(),
                                System.nanoTime() - start);
                    } catch (Throwable failure) {
                        return KAILocalInferenceResponse.error(request, failure.toString(),
                                lease.runtime().instanceId(), lease.runtime().runtimeId(),
                                System.nanoTime() - start);
                    }
                });

                final KAILocalModelServer ownerServer = server;
                registration = KAIModelRuntimeRegistry.register(lease, () -> {
                    OwnerState owner = holder[0];
                    if (owner != null) owner.unloadResources();
                    else {
                        try { ownerServer.close(); } catch (Throwable ignored) { }
                        try { ownerLlama.modelFree(ownerModel); } catch (Throwable ignored) { }
                        try { ownerLlama.backendFree(); } catch (Throwable ignored) { }
                    }
                });

                OwnerState owner = new OwnerState(key, lease, llama, model, ownerPlacement,
                        server, registration, generation, gpuPrimaryHostProfile);
                holder[0] = owner;
                // v6.48.0: retention is model-type-neutral and is resolved by the lease
                // from node-local CACHED/PINNED/TRANSIENT policy. Do not give Llama
                // an implicit residency advantage over VL/TTS/STT runtimes.
                lease.markState(cudaReadyAtLoad
                        ? KAIModelResidencyState.GPU_RESIDENT
                        : KAIModelResidencyState.CPU_RESIDENT);

                LifecycleCounters lifecycle = counters(key);
                lifecycle.loadCount.incrementAndGet();
                if (lease.failoverRecovery()) lifecycle.failoverLoadCount.incrementAndGet();
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key)) + " stage=READY model=" + key.id()
                        + " placement=" + placement.placement()
                        + " backend=" + (cudaReadyAtLoad ? "CUDA" : "CPU_FALLBACK")
                        + " cudaProductionEnabled=" + cudaReadyAtLoad
                        + " endpoint=127.0.0.1:" + server.port()
                        + " architecture=" + model.architecture()
                        + " layers=" + model.layerCount()
                        + " size=" + model.sizeBytes()
                        + " failover=" + lease.failoverRecovery()
                        + " retention=" + lease.retentionMode()
                        + " pinned=" + lease.pinned()
                        + " priority=" + lease.priority()
                        + " loadCount=" + lifecycle.loadCount.get());
                return owner;
            } catch (Throwable failure) {
                try { if (lease.isOpen()) lease.markState(KAIModelResidencyState.FAILED); } catch (Throwable ignored) { }
                try { if (registration != null) registration.close(); } catch (Throwable ignored) { }
                try { if (server != null) server.close(); } catch (Throwable ignored) { }
                try { if (llama != null && model != null) llama.modelFree(model); } catch (Throwable ignored) { }
                try { if (llama != null) llama.backendFree(); } catch (Throwable ignored) { }
                try { lease.close(); } catch (Throwable ignored) { }
                throw failure instanceof RuntimeException r ? r
                        : new IllegalStateException("Cannot load shared LLAMA model " + key, failure);
            }
        }

        private void revalidateCpuFallbackHost(String reason) {
            if (!gpuPrimaryHostAdmissionAtLoad) return;
            KAIResourceManager.HostExecutionAdmission fallback =
                    KAIResourceManager.admitCpuFallbackHostForExecution(
                            key, Math.max(0L, key.size()), lease.retentionMode(),
                            lease.evictable() && !lease.pinned(), reason);
            if (fallback.effectiveRetention() != lease.retentionMode()) {
                lease.configurePressureRetention(fallback.effectiveRetention(), fallback.reason());
            }
            System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                    + " stage=HOST_ADMISSION_REVALIDATED model=" + key.id()
                    + " profile=GENERIC_CPU_FALLBACK"
                    + " reason=" + reason
                    + " executionFloorBytes=" + fallback.executionFloorBytes()
                    + " effectiveFreeBytes=" + fallback.effectiveFreeBytes()
                    + " effectiveRetention=" + fallback.effectiveRetention());
        }

        boolean ready() {
            return !unloaded.get() && lease.isOpen()
                    && (lease.state() == KAIModelResidencyState.CPU_RESIDENT
                    || lease.state() == KAIModelResidencyState.GPU_RESIDENT);
        }

        String generate(String rawPrompt, GenerationOptions options,
                String requestId, String correlationId, String invocationEntry) {
            if (rawPrompt == null || rawPrompt.isBlank()) {
                throw new IllegalArgumentException("LLAMA prompt must not be null or blank");
            }
            if (!ready()) throw new IllegalStateException((embeddingMode(key) ? "Embedding" : "LLAMA") + " owner is not resident: " + lease.state());
            options = options == null ? defaultGeneration : options.normalized();

            inferenceLock.lock();
            boolean cudaScopeLocked = false;
            KAIHostWorkingSetEstimator.ExecutionTracker hostWorkingSet = placement.gpu()
                    ? KAIHostWorkingSetEstimator.beginExecution(key.id()) : null;
            try (KAIModelUse ignored = lease.beginTask()) {
                if (placement.gpu()) {
                    CUDA_PROMPT_SCOPE_LOCK.lock();
                    cudaScopeLocked = true;
                }
                return generateLocked(rawPrompt, options, requestId, correlationId, invocationEntry,
                        hostWorkingSet);
            } finally {
                if (hostWorkingSet != null) {
                    try { hostWorkingSet.finish("POST_INFERENCE"); } catch (Throwable ignored) { }
                }
                if (cudaScopeLocked) CUDA_PROMPT_SCOPE_LOCK.unlock();
                inferenceLock.unlock();
                // Adaptive low-RAM admission may downgrade CACHED to TRANSIENT.
                // Once this request releases its use counter, unload immediately
                // so the mapped GGUF/CUDA state cannot starve the next stage.
                if (lease.retentionMode() == KAIModelRetentionMode.TRANSIENT && lease.canEvict()) {
                    try {
                        boolean evicted = KAIModelRuntimeRegistry.evictLocal(key.id());
                        System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                                + " stage=POST_INFERENCE_TRANSIENT_EVICT model=" + key.id()
                                + " evicted=" + evicted);
                    } catch (Throwable pressureCleanupFailure) {
                        System.err.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                                + " stage=POST_INFERENCE_TRANSIENT_EVICT_FAILED model=" + key.id()
                                + " error=" + pressureCleanupFailure);
                    }
                }
            }
        }


        EmbeddingResult embed(String text, EmbeddingOptions options) {
            if (text == null || text.isBlank()) throw new IllegalArgumentException("embedding text is blank");
            if (!ready()) throw new IllegalStateException("Embedding owner is not resident: " + lease.state());
            options = options == null ? EmbeddingOptions.defaults() : options.normalized();
            inferenceLock.lock();
            boolean cudaScopeLocked = false;
            KAIHostWorkingSetEstimator.ExecutionTracker hostWorkingSet = placement.gpu()
                    ? KAIHostWorkingSetEstimator.beginExecution(key.id()) : null;
            try (KAIModelUse ignored = lease.beginTask()) {
                if (placement.gpu()) {
                    CUDA_PROMPT_SCOPE_LOCK.lock();
                    cudaScopeLocked = true;
                    if (!KAICudaQ4KRuntime.modelScopeMatches(key.id())) {
                        KAICudaProductionBootstrap.Result recovered = KAICudaProductionBootstrap.bootstrap(
                                model, placement.deviceOrdinal(), "KAISharedTextEmbeddingRuntimeScope:" + key.id());
                        if (recovered.ready()) KAICudaQ4KRuntime.bindModelScope(key.id());
                    }
                }
                if (gpuPrimaryHostAdmissionAtLoad
                        && (!placement.gpu() || !KAIEngineServiceTrace.cudaProductionEnabled())) {
                    revalidateCpuFallbackHost("EMBED_CUDA_NOT_READY");
                }
                if (hostWorkingSet != null) hostWorkingSet.sample("EMBED_BEGIN");
                EmbeddingResult result = KAILlamaTextEmbedding.embed(llama, model, text, options);
                if (hostWorkingSet != null) hostWorkingSet.sample("EMBED_END");
                System.out.println(KAIEngineServiceTrace.stamped("[KAI-TEXT-EMBEDDING]")
                        + " model=" + key.id() + " tokens=" + result.tokenCount()
                        + " dimensions=" + result.dimensions() + " pooling=" + result.pooling()
                        + " normalized=" + result.normalized() + " truncated=" + result.truncated()
                        + " elapsedMs=" + (result.elapsedNanos()/1_000_000.0));
                return result;
            } finally {
                if (hostWorkingSet != null) {
                    try { hostWorkingSet.finish("EMBED_FINISH"); } catch (Throwable ignored) { }
                }
                if (cudaScopeLocked) CUDA_PROMPT_SCOPE_LOCK.unlock();
                inferenceLock.unlock();
                if (lease.retentionMode() == KAIModelRetentionMode.TRANSIENT && lease.canEvict()) {
                    try { KAIModelRuntimeRegistry.evictLocal(key.id()); } catch (Throwable ignored) { }
                }
            }
        }

        private String generateLocked(String rawPrompt, GenerationOptions options,
                String requestId, String correlationId, String invocationEntry,
                KAIHostWorkingSetEstimator.ExecutionTracker hostWorkingSet) {
            long serviceStarted = System.nanoTime();
            String phase = "CUDA_PROMPT_GATE";
            final boolean hybridGraphCpu = KAIQwen35HybridProfile.matches(model.architecture());
            try {
            boolean entryCudaPromoted = false;
            boolean cudaScopeRecovered = false;
            if (placement.gpu() && !hybridGraphCpu) {
                // v6.42.0: the production CUDA runtime is process-wide, while
                // KAI can host different logical models. Recover the exact model
                // scope before applying the known-good per-prompt promotion.
                KAICudaPromptScopeGuard.Decision scopeDecision = KAICudaPromptScopeGuard.assess(
                        key.id(), KAICudaQ4KRuntime.modelScope(),
                        Boolean.getBoolean("kai.cuda.production.bootstrap.ready"));
                if (scopeDecision.recover()) {
                    KAICudaProductionBootstrap.Result recovered = KAICudaProductionBootstrap.bootstrap(
                            model, placement.deviceOrdinal(),
                            "KAISharedLlamaRuntimePromptScope:" + key.id());
                    cudaScopeRecovered = recovered.ready();
                    if (cudaScopeRecovered) {
                        KAICudaQ4KRuntime.bindModelScope(key.id());
                        try { lease.markState(KAIModelResidencyState.GPU_RESIDENT); } catch (Throwable ignored) { }
                    } else {
                        try { lease.markState(KAIModelResidencyState.CPU_RESIDENT); } catch (Throwable ignored) { }
                    }
                    KAIEngineServiceTrace.log("CUDA_MODEL_SCOPE", "LLAMA_GENERATE", requestId, correlationId,
                            "entry", invocationEntry,
                            "modelId", key.id(),
                            "previousScope", scopeDecision.activeModel(),
                            "action", "RECOVER",
                            "recovered", cudaScopeRecovered,
                            "bootstrapReason", recovered.reason());
                } else {
                    KAIEngineServiceTrace.log("CUDA_MODEL_SCOPE", "LLAMA_GENERATE", requestId, correlationId,
                            "entry", invocationEntry,
                            "modelId", key.id(),
                            "activeScope", scopeDecision.activeModel(),
                            "action", "REUSE",
                            "bootstrapReady", scopeDecision.bootstrapReady());
                }
                // Same gate as KAILlamaTestMain Execute.
                entryCudaPromoted = KAICudaQ4KRuntime.promoteIfCertified(
                        "shared-runtime-prompt-v6.42.0");
                KAIEngineServiceTrace.log("CUDA_PROMPT_GATE", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "phase", "ENTRY_PROMOTION",
                        "scopeRecovered", cudaScopeRecovered,
                        "modelScope", KAICudaQ4KRuntime.modelScope(),
                        "promoted", entryCudaPromoted,
                        "productionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "promotionSource", System.getProperty("kai.cuda.production.promotionSource", "NONE"));
            }

            // v6.54.5: a model admitted with the reduced GPU-primary host floor
            // may execute on CPU only after the generic floor is revalidated.
            // This catches CUDA becoming unavailable between model load and a
            // later prompt, before tokenization/context allocation begins.
            if (gpuPrimaryHostAdmissionAtLoad
                    && (hybridGraphCpu || !placement.gpu() || !KAIEngineServiceTrace.cudaProductionEnabled())) {
                revalidateCpuFallbackHost("PROMPT_ENTRY_CUDA_NOT_READY");
            }

            phase = "TEMPLATE";
            KAILlamaVocab vocab = llama.modelGetVocab(model);
            String formatted = rawPrompt;
            if (options.applyChatTemplate()) {
                KAIChatTemplateEngine.AppliedPrompt applied =
                        KAIChatTemplateEngine.formatUserPrompt(model, rawPrompt, true);
                formatted = applied.formattedPrompt();
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key)) + " stage=TEMPLATE model=" + key.id()
                        + " kind=" + applied.templateKind()
                        + " applied=" + applied.templateApplied());
            }

            KAIEngineServiceTrace.log("PROMPT_TO_TOKENIZER", "LLAMA_GENERATE", requestId, correlationId,
                    "entry", invocationEntry,
                    "modelId", key.id(),
                    "promptChars", formatted.length(),
                    "prompt", KAIEngineServiceTrace.promptForLog(formatted));

            phase = "TOKENIZE";
            int[] promptTokens = llama.tokenize(vocab, formatted, true, true);
            if (promptTokens.length == 0) {
                throw new IllegalArgumentException("LLAMA prompt tokenized to zero tokens");
            }
            if (hostWorkingSet != null) hostWorkingSet.sample("TOKENIZE");

            int trainedContext = Math.max(1, llama.modelContextTrain(model));
            int requestedContext = Math.min(options.contextSize(), trainedContext);
            if (promptTokens.length >= requestedContext) {
                throw new IllegalArgumentException("LLAMA prompt exceeds requested context: tokens="
                        + promptTokens.length + " context=" + requestedContext);
            }

            phase = "MEMORY_PLAN";
            boolean cudaExecutionReady = !hybridGraphCpu && placement.gpu()
                    && KAIEngineServiceTrace.cudaProductionEnabled();
            KAIModelPlacement effectivePlacement = cudaExecutionReady
                    ? KAIModelPlacement.GPU : KAIModelPlacement.CPU;
            KAILlamaMemoryPlanner.Plan memoryPlan;
            if (hybridGraphCpu) {
                var geometry = KAIQwen35HybridInferenceEngine.memoryGeometry(model);
                memoryPlan = KAILlamaMemoryPlanner.planGeometryWithFixedState(
                        effectivePlacement, placement.freeVramBytes(),
                        placement.runtimeOverheadBytes(), placement.safetyMarginBytes(),
                        model.sizeBytes(), geometry.fullAttentionLayers(), geometry.kvHeads(),
                        geometry.headDim(), model.contextTrain(), requestedContext,
                        promptTokens.length, options.maxTokens(),
                        KAILlamaMemoryPlanner.Policy.systemDefault(), geometry.recurrentFixedBytes());
                System.out.println(KAIEngineServiceTrace.stamped("[KAI-LLAMA-ARCH-MEMORY]")
                        + " architecture=" + model.architecture()
                        + " fullAttentionLayers=" + geometry.fullAttentionLayers()
                        + " recurrentFixedBytes=" + geometry.recurrentFixedBytes()
                        + " backend=CPU_REFERENCE productionCudaCertified=false");
            } else {
                KAILlamaArchitectureConfig memoryTopology = KAILlamaArchitectureConfig.fromModel(model);
                memoryPlan = KAILlamaMemoryPlanner.planGeometry(
                        effectivePlacement, placement.freeVramBytes(),
                        placement.runtimeOverheadBytes(), placement.safetyMarginBytes(),
                        model.sizeBytes(), memoryTopology.layerCount(), memoryTopology.kvHeadCount(),
                        memoryTopology.headDim(), memoryTopology.contextTrain(), requestedContext,
                        promptTokens.length, options.maxTokens(),
                        KAILlamaMemoryPlanner.Policy.systemDefault());
            }
            int contextSize = memoryPlan.effectiveContext();
            System.out.println(KAIEngineServiceTrace.stamped("[KAI-LLAMA-MEMORY]") + " stage=PLAN model=" + key.id()
                    + " policy=" + memoryPlan.policy()
                    + " kind=" + memoryPlan.memoryKind()
                    + " requestedContext=" + memoryPlan.requestedContext()
                    + " effectiveContext=" + memoryPlan.effectiveContext()
                    + " promptTokens=" + memoryPlan.promptTokens()
                    + " requestedMaxTokens=" + memoryPlan.requestedMaxTokens()
                    + " effectiveMaxOutput=" + memoryPlan.effectiveMaxOutputTokens()
                    + " modelBytes=" + memoryPlan.modelBytes()
                    + " requestedKvBytes=" + memoryPlan.requestedKvBytes()
                    + " effectiveKvBytes=" + memoryPlan.effectiveKvBytes()
                    + " workspaceBytes=" + memoryPlan.workspaceBytes()
                    + " safetyBytes=" + memoryPlan.safetyMarginBytes()
                    + " availableBytes=" + memoryPlan.availableBudgetBytes()
                    + " requestedTotalBytes=" + memoryPlan.requestedTotalBytes()
                    + " effectiveTotalBytes=" + memoryPlan.effectiveTotalBytes()
                    + " adapted=" + memoryPlan.adapted()
                    + " verified=" + memoryPlan.verified()
                    + " reason=" + memoryPlan.reason());
            if (hostWorkingSet != null) hostWorkingSet.sample("MEMORY_PLAN");

            String kvAuthority = memoryPlan.gpu() ? "CUDA_VRAM_PRIMARY" : "OFFHEAP_CPU";
            String effectiveBackend = KAIEngineServiceTrace.effectiveBackend(placement.gpu());
            KAIEngineServiceTrace.log("PARAMETERS_RESOLVED", "LLAMA_GENERATE", requestId, correlationId,
                    "entry", invocationEntry,
                    "modelId", key.id(),
                    "requestedContext", memoryPlan.requestedContext(),
                    "effectiveContext", memoryPlan.effectiveContext(),
                    "requestedMaxTokens", memoryPlan.requestedMaxTokens(),
                    "effectiveMaxTokens", memoryPlan.effectiveMaxOutputTokens(),
                    "promptTokens", memoryPlan.promptTokens(),
                    "placement", placement.placement(),
                    "kvAuthority", kvAuthority,
                    "requestedBackend", placement.gpu() ? "CUDA_CPU" : "CPU",
                    "effectiveBackend", effectiveBackend,
                    "cudaDriverCertified", KAIEngineServiceTrace.cudaDriverCertified(),
                    "cudaMixedPlanCertified", KAIEngineServiceTrace.cudaMixedPlanCertified(),
                    "cudaProductionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                    "adapted", memoryPlan.adapted(),
                    "memoryReason", memoryPlan.reason());

            KAILlamaContextParams cp = llama.contextDefaultParams();
            cp.contextSize = contextSize;
            cp.kvCacheOnGpu = memoryPlan.gpu();
            cp.batchSize = Math.max(cp.batchSize, Math.min(contextSize, promptTokens.length));
            cp.microBatchSize = Math.min(cp.microBatchSize, cp.batchSize);
            cp.maxSequences = 1;

            KAILlamaContext context = null;
            KAILlamaSampler sampler = null;
            long start = System.nanoTime();
            try {
                phase = "CONTEXT_INIT";
                context = llama.initFromModel(model, cp);
                if (hostWorkingSet != null) hostWorkingSet.sample("CONTEXT_INIT");

                // v6.41.0: KAILlamaTestMain Execute obtains the exact forward
                // graph used by the freshly-created context, promotes that mixed
                // quantization plan and preloads it immediately before decode.
                // preload() is naturally idempotent because ensureResident()
                // reuses already resident matrices/workspaces. The before/after
                // counters make REUSE vs RECOVER explicit in the trace.
                boolean mixedCudaPromoted = false;
                boolean promptPreloadReady = false;
                long residentTensorsBefore = KAICudaQ4KRuntime.tensorsUploaded();
                long residentVramBefore = KAICudaQ4KRuntime.vramBytes();
                if (cudaExecutionReady) {
                    phase = "CUDA_PROMPT_GATE";
                    KAILlamaForwardWeights cudaForwardWeights =
                            KAIBasicForwardInferenceEngine.sharedWeightsForCudaPreload(model);
                    mixedCudaPromoted = KAICudaQ4KRuntime.promoteMixedIfSupported(
                            cudaForwardWeights, "shared-runtime-prompt-v6.42.0");
                    if (mixedCudaPromoted) {
                        promptPreloadReady = KAICudaQ4KRuntime.preload(cudaForwardWeights);
                    }
                }
                long residentTensorsAfter = KAICudaQ4KRuntime.tensorsUploaded();
                long residentVramAfter = KAICudaQ4KRuntime.vramBytes();
                String promptCudaAction = !cudaExecutionReady ? "CPU_ARCHITECTURE"
                        : (!mixedCudaPromoted || !promptPreloadReady) ? "FALLBACK"
                        : cudaScopeRecovered ? "RECOVER"
                        : (residentTensorsAfter == residentTensorsBefore
                                && residentVramAfter == residentVramBefore) ? "REUSE" : "RECOVER";
                KAIEngineServiceTrace.log("CUDA_PROMPT_GATE", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "phase", "MIXED_PLAN_PRELOAD",
                        "entryPromoted", entryCudaPromoted,
                        "mixedPromoted", mixedCudaPromoted,
                        "preloadReady", promptPreloadReady,
                        "action", promptCudaAction,
                        "scopeRecovered", cudaScopeRecovered,
                        "modelScope", KAICudaQ4KRuntime.modelScope(),
                        "scopeMatches", KAICudaQ4KRuntime.modelScopeMatches(key.id()),
                        "productionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "promotionSource", System.getProperty("kai.cuda.production.promotionSource", "NONE"),
                        "planClass", System.getProperty("kai.cuda.production.planClass", "NONE"),
                        "residentTensorsBefore", residentTensorsBefore,
                        "residentTensorsAfter", residentTensorsAfter,
                        "vramBytesBefore", residentVramBefore,
                        "vramBytesAfter", residentVramAfter);

                if (gpuPrimaryHostAdmissionAtLoad
                        && (hybridGraphCpu || !placement.gpu() || !mixedCudaPromoted || !promptPreloadReady
                        || !KAIEngineServiceTrace.cudaProductionEnabled())) {
                    revalidateCpuFallbackHost("PROMPT_PRELOAD_CUDA_NOT_READY");
                }

                KAIEngineServiceTrace.log("INFERENCE_BEGIN", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "gpuExecution", cudaExecutionReady,
                        "deviceOrdinal", placement.deviceOrdinal(),
                        "deviceName", placement.deviceName(),
                        "cudaDriverCertified", KAIEngineServiceTrace.cudaDriverCertified(),
                        "cudaMixedPlanCertified", KAIEngineServiceTrace.cudaMixedPlanCertified(),
                        "cudaProductionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "promptTokens", promptTokens.length,
                        "context", contextSize,
                        "maxTokens", memoryPlan.effectiveMaxOutputTokens(),
                        "kvAuthority", memoryPlan.gpu() ? "CUDA_VRAM_PRIMARY" : "OFFHEAP_CPU");
                KAIEngineServiceTrace.log("GPU_EXECUTION", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "active", cudaExecutionReady,
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "deviceOrdinal", placement.deviceOrdinal(),
                        "deviceName", placement.deviceName(),
                        "planClass", System.getProperty("kai.cuda.production.planClass", "NONE"),
                        "promotionSource", System.getProperty("kai.cuda.production.promotionSource", "NONE"),
                        "promptGateAction", promptCudaAction,
                        "modelScope", KAICudaQ4KRuntime.modelScope(),
                        "scopeMatches", KAICudaQ4KRuntime.modelScopeMatches(key.id()),
                        "residentTensors", residentTensorsAfter,
                        "vramBytes", residentVramAfter,
                        "kvAuthority", memoryPlan.gpu() ? "CUDA_VRAM_PRIMARY" : "OFFHEAP_CPU");

                // v6.41.0: take a prompt-local counter baseline AFTER the
                // production gate/preload. This excludes bootstrap/warmup and
                // proves whether the actual forward invoked by this prompt uses
                // productive Q4_K/Q6_K CUDA kernels.
                KAICudaQ4KRuntime.MeasurementMark cudaForwardBegin = cudaExecutionReady
                        ? KAICudaQ4KRuntime.measurementMark() : null;
                long expectedQ4Tensors = cudaExecutionReady ? KAICudaQ4KRuntime.q4TensorsUploaded() : 0L;
                long expectedQ6Tensors = cudaExecutionReady ? KAICudaQ4KRuntime.q6TensorsUploaded() : 0L;
                KAIEngineServiceTrace.log("CUDA_FORWARD_BASELINE", "LLAMA_GENERATE",
                        requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "promptTokens", promptTokens.length,
                        "productionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "expectedQ4Tensors", expectedQ4Tensors,
                        "expectedQ6Tensors", expectedQ6Tensors,
                        "calls", cudaForwardBegin == null ? 0L : cudaForwardBegin.executions(),
                        "q4Executions", cudaForwardBegin == null ? 0L : cudaForwardBegin.q4Executions(),
                        "q6Executions", cudaForwardBegin == null ? 0L : cudaForwardBegin.q6Executions(),
                        "qkvGroupDispatches", cudaForwardBegin == null ? 0L : cudaForwardBegin.qkvGroupDispatches(),
                        "ffnResidentDispatches", cudaForwardBegin == null ? 0L : cudaForwardBegin.ffnResidentDispatches(),
                        "logitsGpuExecutions", cudaForwardBegin == null ? 0L : cudaForwardBegin.logitsGpuExecutions());

                phase = "PREFILL";
                long prefillStarted = System.nanoTime();
                KAIEngineServiceTrace.log("PREFILL_BEGIN", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "promptTokens", promptTokens.length,
                        "context", contextSize,
                        "planClass", System.getProperty("kai.cuda.production.planClass", "NONE"),
                        "textCudaStage2", KAICudaPrefillAttentionStage2.textEnabled(),
                        "textQ4Q6", KAICudaPrefillAttentionStage2.specializedQ4Q6TextEnabled());
                KAILlamaBatch prefill = llama.batchInit(promptTokens.length, 0, 1);
                for (int i = 0; i < promptTokens.length; i++) {
                    prefill.addToken(promptTokens[i], i, 0, i == promptTokens.length - 1);
                }
                int rc = llama.decode(context, prefill);
                llama.batchFree(prefill);
                KAIEngineServiceTrace.log("PREFILL_END", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "promptTokens", promptTokens.length,
                        "rc", rc,
                        "elapsedMs", (System.nanoTime() - prefillStarted) / 1_000_000L);
                if (rc != 0) throw new IllegalStateException("LLAMA prompt decode failed rc=" + rc);
                if (hostWorkingSet != null) hostWorkingSet.sample("PREFILL");

                KAICudaQ4KRuntime.MeasurementMark cudaForwardAfterPrefill = cudaExecutionReady
                        ? KAICudaQ4KRuntime.measurementMark() : null;
                logCudaForwardDelta("PREFILL", cudaForwardBegin, cudaForwardAfterPrefill,
                        expectedQ4Tensors, expectedQ6Tensors,
                        requestId, correlationId, invocationEntry, promptTokens.length);

                // Greedy is the conservative V6.39.0 default and preserves the
                // certified GPU argmax fast path when available.
                phase = "SAMPLING";
                sampler = llama.samplerGreedy();
                for (int token : promptTokens) llama.samplerAccept(sampler, token);

                List<Integer> generated = new ArrayList<>();
                String stopReason = memoryPlan.effectiveMaxOutputTokens() < options.maxTokens()
                        ? "ADAPTIVE_CONTEXT_LIMIT" : "MAX_TOKENS";
                for (int i = 0; i < memoryPlan.effectiveMaxOutputTokens(); i++) {
                    phase = "SAMPLING";
                    int token = llama.samplerSample(sampler, context, -1);
                    if (llama.vocabIsEog(vocab, token)) {
                        stopReason = "EOG";
                        break;
                    }
                    generated.add(token);
                    if (context.position() >= contextSize) {
                        stopReason = "CONTEXT_LIMIT";
                        break;
                    }
                    if (i + 1 < memoryPlan.effectiveMaxOutputTokens()) {
                        int position = Math.toIntExact(context.position());
                        KAILlamaBatch one = llama.batchInit(1, 0, 1);
                        one.addToken(token, position, 0, true);
                        phase = "DECODE";
                        rc = llama.decode(context, one);
                        llama.batchFree(one);
                        if (rc != 0) throw new IllegalStateException("LLAMA decode failed rc=" + rc);
                    }
                }

                if (hostWorkingSet != null) hostWorkingSet.sample("DECODE");
                KAICudaQ4KRuntime.MeasurementMark cudaForwardEnd = cudaExecutionReady
                        ? KAICudaQ4KRuntime.measurementMark() : null;
                logCudaForwardDelta("DECODE", cudaForwardAfterPrefill, cudaForwardEnd,
                        expectedQ4Tensors, expectedQ6Tensors,
                        requestId, correlationId, invocationEntry, promptTokens.length);
                KAICudaForwardExecutionAudit.Assessment totalForwardAudit =
                        logCudaForwardDelta("TOTAL", cudaForwardBegin, cudaForwardEnd,
                                expectedQ4Tensors, expectedQ6Tensors,
                                requestId, correlationId, invocationEntry, promptTokens.length);

                int[] outputTokens = new int[generated.size()];
                for (int i = 0; i < generated.size(); i++) outputTokens[i] = generated.get(i);
                phase = "DETOKENIZE";
                String text = llama.detokenize(vocab, outputTokens, true, true);
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key)) + " stage=GENERATED model=" + key.id()
                        + " promptTokens=" + promptTokens.length
                        + " outputTokens=" + outputTokens.length
                        + " stop=" + stopReason
                        + " elapsedMs=" + ((System.nanoTime() - start) / 1_000_000L));
                KAIEngineServiceTrace.log("OUTPUT", "LLAMA_GENERATE", requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "generatedTokens", outputTokens.length,
                        "outputChars", text == null ? 0 : text.length(),
                        "output", KAIEngineServiceTrace.outputForLog(text));
                KAIEngineServiceTrace.log("RETURN", "LLAMA_GENERATE", requestId, correlationId,
                        "scope", "OWNER",
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "gpuExecution", cudaExecutionReady,
                        "deviceOrdinal", placement.deviceOrdinal(),
                        "deviceName", placement.deviceName(),
                        "cudaProductionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "cudaForwardResult", totalForwardAudit.result(),
                        "executionAuthority", totalForwardAudit.executionAuthority(),
                        "modelScope", KAICudaQ4KRuntime.modelScope(),
                        "scopeMatches", !cudaExecutionReady || KAICudaQ4KRuntime.modelScopeMatches(key.id()),
                        "inputTokens", promptTokens.length,
                        "generatedTokens", outputTokens.length,
                        "finishReason", stopReason,
                        "outputChars", text == null ? 0 : text.length(),
                        "output", KAIEngineServiceTrace.outputForLog(text),
                        "elapsedMs", (System.nanoTime() - serviceStarted) / 1_000_000L);
                return text;
            } finally {
                if (hostWorkingSet != null) {
                    try { hostWorkingSet.sample("BEFORE_CONTEXT_FREE"); } catch (Throwable ignored) { }
                }
                if (sampler != null) try { llama.samplerFree(sampler); } catch (Throwable ignored) { }
                if (context != null) try { llama.free(context); } catch (Throwable ignored) { }
            }
            } catch (RuntimeException | Error failure) {
                KAIEngineServiceTrace.log("FAILED", "LLAMA_GENERATE", requestId, correlationId,
                        "scope", "OWNER",
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "phase", phase,
                        "backend", hybridGraphCpu ? "CPU_HYBRID_GRAPH_REFERENCE" : KAIEngineServiceTrace.effectiveBackend(placement.gpu()),
                        "cudaProductionEnabled", KAIEngineServiceTrace.cudaProductionEnabled(),
                        "errorClass", failure.getClass().getName(),
                        "error", failure.getMessage(),
                        "elapsedMs", (System.nanoTime() - serviceStarted) / 1_000_000L);
                throw failure;
            }
        }

        private KAICudaForwardExecutionAudit.Assessment logCudaForwardDelta(String scope,
                KAICudaQ4KRuntime.MeasurementMark before,
                KAICudaQ4KRuntime.MeasurementMark after,
                long expectedQ4Tensors, long expectedQ6Tensors,
                String requestId, String correlationId, String invocationEntry,
                int promptTokens) {
            if (!placement.gpu() || before == null || after == null) {
                KAICudaForwardExecutionAudit.Assessment audit =
                        KAICudaForwardExecutionAudit.assess(false, false, 0L, 0L, 0L, 0L, 0L);
                KAIEngineServiceTrace.log("CUDA_FORWARD_CERTIFICATION", "LLAMA_GENERATE",
                        requestId, correlationId,
                        "entry", invocationEntry,
                        "modelId", key.id(),
                        "scope", scope,
                        "result", audit.result(),
                        "executionAuthority", audit.executionAuthority(),
                        "promptTokens", promptTokens);
                return audit;
            }

            long calls = after.executions() - before.executions();
            long q4 = after.q4Executions() - before.q4Executions();
            long q4Warp = after.q4WarpExecutions() - before.q4WarpExecutions();
            long q4Tall = after.q4TallExecutions() - before.q4TallExecutions();
            long q4Serial = after.q4SerialExecutions() - before.q4SerialExecutions();
            long q4GateUpPairs = after.q4GateUpPairDispatches() - before.q4GateUpPairDispatches();
            long q6 = after.q6Executions() - before.q6Executions();
            long q6Warp = after.q6WarpExecutions() - before.q6WarpExecutions();
            long q6Serial = after.q6SerialExecutions() - before.q6SerialExecutions();
            long qkvGroups = after.qkvGroupDispatches() - before.qkvGroupDispatches();
            long ffnResident = after.ffnResidentDispatches() - before.ffnResidentDispatches();
            long logitsGpu = after.logitsGpuExecutions() - before.logitsGpuExecutions();
            long prefillQ4Batch = after.prefillQ4BatchNDispatches() - before.prefillQ4BatchNDispatches();
            long prefillQ6Batch = after.prefillQ6BatchNDispatches() - before.prefillQ6BatchNDispatches();
            long prefillQ4QkvGroup = after.prefillQ4QkvGroupDispatches() - before.prefillQ4QkvGroupDispatches();
            long prefillQ4FfnGroup = after.prefillQ4FfnGroupDispatches() - before.prefillQ4FfnGroupDispatches();
            long prefillQkvQ4Q4Q6 = after.prefillQkvResidentQ4Q4Q6Dispatches() - before.prefillQkvResidentQ4Q4Q6Dispatches();
            long prefillLayerResident = after.prefillLayerResidentDispatches() - before.prefillLayerResidentDispatches();
            long prefillMixedFfnChain = after.prefillMixedFfnChainDispatches() - before.prefillMixedFfnChainDispatches();
            long prefillMixedFfnQ4 = after.prefillMixedFfnChainQ4Projections() - before.prefillMixedFfnChainQ4Projections();
            long prefillMixedFfnQ6 = after.prefillMixedFfnChainQ6Projections() - before.prefillMixedFfnChainQ6Projections();
            double kernelMs = (after.kernelNanos() - before.kernelNanos()) / 1_000_000.0;
            double q4KernelMs = (after.q4KernelNanos() - before.q4KernelNanos()) / 1_000_000.0;
            double q6KernelMs = (after.q6KernelNanos() - before.q6KernelNanos()) / 1_000_000.0;
            double qkvKernelMs = (after.qkvGroupKernelNanos() - before.qkvGroupKernelNanos()) / 1_000_000.0;
            double ffnKernelMs = (after.ffnResidentKernelNanos() - before.ffnResidentKernelNanos()) / 1_000_000.0;

            boolean productionEnabled = KAIEngineServiceTrace.cudaProductionEnabled();
            // Batch-N prefill kernels have dedicated dispatch counters and do
            // not increment the token/decode WINDOW_Q4/Q6 counters. Count them
            // as direct productive evidence for the corresponding tensor type.
            long q4Evidence = q4 + prefillQ4Batch + prefillQ4QkvGroup + prefillQ4FfnGroup
                    + prefillQkvQ4Q4Q6 + prefillMixedFfnQ4;
            long q6Evidence = q6 + prefillQ6Batch + prefillQkvQ4Q4Q6 + prefillMixedFfnQ6;
            long productiveCalls = calls + prefillQ4Batch + prefillQ6Batch
                    + prefillQ4QkvGroup + prefillQ4FfnGroup + prefillQkvQ4Q4Q6
                    + prefillMixedFfnChain;
            KAICudaForwardExecutionAudit.Assessment audit =
                    KAICudaForwardExecutionAudit.assess(true, productionEnabled,
                            expectedQ4Tensors, expectedQ6Tensors,
                            productiveCalls, q4Evidence, q6Evidence);

            KAIEngineServiceTrace.log("CUDA_FORWARD_CERTIFICATION", "LLAMA_GENERATE",
                    requestId, correlationId,
                    "entry", invocationEntry,
                    "modelId", key.id(),
                    "scope", scope,
                    "result", audit.result(),
                    "executionAuthority", audit.executionAuthority(),
                    "productionEnabled", productionEnabled,
                    "promotionSource", System.getProperty("kai.cuda.production.promotionSource", "NONE"),
                    "planClass", System.getProperty("kai.cuda.production.planClass", "NONE"),
                    "promptTokens", promptTokens,
                    "expectedQ4Tensors", expectedQ4Tensors,
                    "expectedQ6Tensors", expectedQ6Tensors,
                    "calls", calls,
                    "q4Executions", q4,
                    "q4WarpExecutions", q4Warp,
                    "q4TallExecutions", q4Tall,
                    "q4SerialExecutions", q4Serial,
                    "q4GateUpPairDispatches", q4GateUpPairs,
                    "q6Executions", q6,
                    "q6WarpExecutions", q6Warp,
                    "q6SerialExecutions", q6Serial,
                    "qkvGroupDispatches", qkvGroups,
                    "ffnResidentDispatches", ffnResident,
                    "logitsGpuExecutions", logitsGpu,
                    "prefillQ4BatchNDispatches", prefillQ4Batch,
                    "prefillQ6BatchNDispatches", prefillQ6Batch,
                    "prefillQ4QkvGroupDispatches", prefillQ4QkvGroup,
                    "prefillQ4FfnGroupDispatches", prefillQ4FfnGroup,
                    "prefillQkvResidentQ4Q4Q6Dispatches", prefillQkvQ4Q4Q6,
                    "prefillLayerResidentDispatches", prefillLayerResident,
                    "prefillMixedFfnChainDispatches", prefillMixedFfnChain,
                    "prefillMixedFfnQ4Projections", prefillMixedFfnQ4,
                    "prefillMixedFfnQ6Projections", prefillMixedFfnQ6,
                    "q4Evidence", q4Evidence,
                    "q6Evidence", q6Evidence,
                    "kernelMs", String.format(java.util.Locale.ROOT, "%.3f", kernelMs),
                    "q4KernelMs", String.format(java.util.Locale.ROOT, "%.3f", q4KernelMs),
                    "q6KernelMs", String.format(java.util.Locale.ROOT, "%.3f", q6KernelMs),
                    "qkvKernelMs", String.format(java.util.Locale.ROOT, "%.3f", qkvKernelMs),
                    "ffnKernelMs", String.format(java.util.Locale.ROOT, "%.3f", ffnKernelMs));
            return audit;
        }

        void unloadResources() {
            if (!unloaded.compareAndSet(false, true)) return;
            LOCAL_OWNERS.remove(key.id(), this);
            inferenceLock.lock();
            boolean cudaScopeLocked = false;
            try {
                if (placement.gpu()) {
                    CUDA_PROMPT_SCOPE_LOCK.lock();
                    cudaScopeLocked = true;
                    if (KAICudaQ4KRuntime.modelScopeMatches(key.id())) {
                        KAICudaQ4KRuntime.resetForNewModel();
                        System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key))
                                + " stage=CUDA_SCOPE_RELEASED model=" + key.id());
                    }
                }
                try { server.close(); } catch (Throwable ignored) { }
                try { llama.modelFree(model); } catch (Throwable ignored) { }
                try { llama.backendFree(); } catch (Throwable ignored) { }
                System.out.println(KAIEngineServiceTrace.stamped(sharedPrefix(key)) + " stage=UNLOADED model=" + key.id());
            } finally {
                if (cudaScopeLocked) CUDA_PROMPT_SCOPE_LOCK.unlock();
                inferenceLock.unlock();
            }
        }
    }
}
