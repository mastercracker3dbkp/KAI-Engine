package cl.mc3d.kai.llama;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Properties;

/**
 * V6.32.0 persistent CPU autotune profile store.
 *
 * The profile is deliberately outside the model and outside the project ZIP.
 * It contains only tuning choices/diagnostics, never tensor data. A SHA-256
 * fingerprint binds a profile to CPU/JVM/model topology + the compatible KAI
 * CPU-kernel revision. Any relevant change yields another filename and forces a
 * fresh measured tune.
 */
public final class KAICpuAutotuneProfileStore {

    public static final int SCHEMA = 1;

    /**
     * Increment this string whenever a change can invalidate an existing CPU
     * tuning decision. Future versions that only add diagnostics may keep it.
     */
    public static final String COMPATIBILITY =
                                    "V6.32.0-P1|JAVA25_TARGET|PROFILE_HIT_BEST_HISTORY_Q4V4_Q6F32_MINIMAL_DECODE_SEED_NO_STABILIZE|PHYSICAL_MULTI_LAYER_BENCHMARK_CONFIGURABLE_DEFAULT8|LLAMA_B8873_Q4_KX8_DIRECT_MEMORYSEGMENT_LOAD|LLAMA_B8873_Q6_ZEROPOINT_SUM16|Q4_MEMORYSEGMENT_F32_ROW_LEGACY_PROBE|Q4_LLAMA3_V2_TIME_ALLOCATION_AUTO_CHALLENGER|Q4_LLAMA3_V3_CASTSHAPE_BROADCAST_TIME_ALLOCATION_AUTO_CHALLENGER|Q4_LLAMA3_V4_BYTE256_TIME_ALLOCATION_AUTO_CHALLENGER|Q4_LLAMA3_V4_PROVEN_BASELINE_RETAINED|Q6_V6213_RECOVERY_ISOLATED_CLASS_TIME_ALLOCATION_AUTO_CHALLENGER|Q6_MEMORYSEGMENT_F32_ROW_AUTO_CHALLENGER|LLAMA_X8_PROBE_ONLY|Q6_B8873_PROBE_ONLY|PROFILE_HIT_SELECTED_KERNEL_JIT_WARMUP|PROFILE_HIT_MICRO_JIT_REAL_TENSOR_PREFIX|PROFILE_HIT_ADAPTIVE_PREFILL_STOP|PROFILE_HIT_ADAPTIVE_PREFILL_VALIDATION|PROFILE_HIT_DECODE_MICRO_PASS|PREFILL_CANDIDATE_SYMMETRIC_WARMUP|GGUF_MEMORYSEGMENT_PRIMARY|GGUF_SINGLE_MAP_MEMORYSEGMENT|GGUF_RAM_MEMORYSEGMENT_SEGMENTS|GGUF_PARSER_MEMORYSEGMENT|MODEL_TENSOR_MEMORYSEGMENT_PRIMARY|Q4_Q6_DIRECT_GGUF_MEMORYSEGMENT|PREFILL_Q4_MEMORYSEGMENT_MATMUL_N16_BULK_VECTOR_LOAD|PREFILL_Q4_N16_VECTOR_UNPACK_REUSE_AUTO|PREFILL_Q4_FEATURE_K9_WEIGHT_VECTOR_REUSE_AUTO|PREFILL_Q4_Q8_K_BATCH9_PACKED_1RED_AUTO|PREFILL_Q6_FEATURE_K9_WEIGHT_VECTOR_REUSE_AUTO|PREFILL_Q6_SCALAR_CONTROL|PREFILL_Q4_Q6_PROJECTION_TIMING|PREFILL_Q4_FEATURE_K8_PROBE_ONLY|PREFILL_Q4_Q6_MEMORYSEGMENT_SCALAR|NORM_LOAD_MEMORYSEGMENT|BYTEBUFFER_COMPAT_LEGACY_ONLY|GROUPED_QKV_GATEUP_DISPATCH|GROUP_SHARED_Q8_Q4_Q6|JOINT_Q4_Q6_CONFIG_TOURNAMENT|JOINT_Q4_Q6_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED|RANK5_ROTATING_ORDER|PRODUCTION_AUTO_DABPMC|HISTORICAL_V46_AUTO_DABC_RETAINED|Q4_MEMORYSEGMENT_Q8_1RED_AUTO|Q6_MEMORYSEGMENT_Q8_1RED_AUTO|MEMORYSEGMENT_Q8_HEAP_VIEW|LLAMA_CPP_STYLE_Q4_KX8_Q8K_GEMV_PROBE_ONLY|EXPERIMENT_REPACK_RELEASE_AFTER_PROBE|REAL_MODEL_Q4_REPACK8X8_LOWREG_AB_PROBE_ONLY|FULL_DECODE_PAIRED_STABILITY|PAIR_5_CONFIRM3_MAD|DISPATCH_BARRIER_PROFILE|Q4_VECTOR_Q8_AVX2_1RED_AUTO|Q6_FMA4_VECTOR_Q8_AVX2_1RED_AB|Q6_MEMORYSEGMENT_FIXED_Q4_AB|PREFILL_Q4_SCALAR_MATMUL_N16_AB|PREFILL_Q4_SCALAR_N16_VECTOR_UNPACK_AUTO|DECODE_INCUMBENT_CONFIRM_TRIGGER_2PCT_STRONG_5PCT|FAIRNESS_N_MINUS_1|THREAD_AUTO_CONSERVATIVE_4_6_8_LOWEST_NEAR_BEST_V62115";

    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.persist", "true"));

    private KAICpuAutotuneProfileStore() { }

    public static boolean enabled() {
        return ENABLED;
    }

    public static Path profileDirectory() {
        String configured = System.getProperty("kai.cpu.autotune.profileDir", "").trim();
        if (!configured.isEmpty()) {
            return Path.of(configured).toAbsolutePath().normalize();
        }
        String home = System.getProperty("user.home", ".");
        return Path.of(home, ".kai", "phoenix", "autotune")
                .toAbsolutePath().normalize();
    }

    public static LoadResult load(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        long start = System.nanoTime();
        if (!ENABLED) {
            return new LoadResult("DISABLED", null, null, "", System.nanoTime() - start, "");
        }

        String fingerprint;
        try {
            fingerprint = fingerprint(model);
        } catch (RuntimeException failure) {
            return new LoadResult("FINGERPRINT_ERROR", null, null, "",
                    System.nanoTime() - start, failure.toString());
        }

        Path path = profilePath(fingerprint);
        if (!Files.isRegularFile(path)) {
            return new LoadResult("MISS", null, path, fingerprint,
                    System.nanoTime() - start, "profile file not found");
        }

        Properties properties = new Properties();
        try (InputStream in = new BufferedInputStream(Files.newInputStream(path))) {
            properties.load(in);
            Snapshot snapshot = parse(properties, fingerprint);
            validate(snapshot);
            return new LoadResult("HIT", snapshot, path, fingerprint,
                    System.nanoTime() - start, "valid persistent profile");
        } catch (Exception failure) {
            return new LoadResult("INVALID", null, path, fingerprint,
                    System.nanoTime() - start, failure.toString());
        }
    }

    public static SaveResult save(KAILlamaModel model, Snapshot snapshot) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(snapshot, "snapshot");
        long start = System.nanoTime();
        if (!ENABLED) {
            return new SaveResult("DISABLED", null, System.nanoTime() - start, "");
        }

        String fingerprint = fingerprint(model);
        if (!fingerprint.equals(snapshot.fingerprint())) {
            return new SaveResult("FINGERPRINT_MISMATCH", profilePath(fingerprint),
                    System.nanoTime() - start,
                    "snapshot=" + snapshot.fingerprint() + ", current=" + fingerprint);
        }

        Path directory = profileDirectory();
        Path target = profilePath(fingerprint);
        Path temp = null;
        try {
            Files.createDirectories(directory);
            temp = Files.createTempFile(directory, fingerprint + ".", ".tmp");
            Properties p = encode(model, snapshot);
            try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(temp))) {
                p.store(out, "Phoenix/KAI CPU autotune profile - no model/tensor data");
            }
            try {
                Files.move(temp, target,
                        StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
            }
            temp = null;
            return new SaveResult("SAVED", target, System.nanoTime() - start, "");
        } catch (Exception failure) {
            return new SaveResult("WRITE_ERROR", target, System.nanoTime() - start,
                    failure.toString());
        } finally {
            if (temp != null) {
                try { Files.deleteIfExists(temp); } catch (IOException ignored) { }
            }
        }
    }

    public static Snapshot snapshotFromResult(
            KAILlamaModel model,
            KAICpuThreadAutotuner.Result result) {
        String fp = fingerprint(model);
        return new Snapshot(
                fp,
                result.prefillThreads(),
                result.decodeThreads(),
                result.fastestThreads(),
                result.fastestPrefillThreads(),
                result.q4SelectedMode(),
                result.q4RepresentativeThreads(),
                result.prefillNearTie(),
                result.decodeNearTie(),
                result.nearTieFraction(),
                result.prefillBatchTokens(),
                result.q4FastestMode(),
                result.q4NearTie(),
                result.q4DeltaFraction(),
                result.q4SelectionReason(),
                result.q6SelectedMode(),
                result.q6FastestMode(),
                result.q6NearTie(),
                result.q6DeltaFraction(),
                result.q6SelectionReason(),
                result.decodeIncumbentThreads(),
                result.decodeChallengerThreads(),
                result.decodeInitialDeltaFraction(),
                result.decodeConfirmationRan(),
                result.decodeConfirmationDeltaFraction(),
                result.decodeReplacementFraction(),
                result.decodeSelectionReason(),
                KAIQ4KBatchMatmulVectorKernel.selectedMode(),
                KAIQ6KBatchFeatureK9ReuseKernel.selectedMode(),
                System.currentTimeMillis());
    }

    public static String fingerprint(KAILlamaModel model) {
        Objects.requireNonNull(model, "model");
        StringBuilder b = new StringBuilder(32768);
        append(b, "schema", SCHEMA);
        append(b, "compatibility", COMPATIBILITY);
        append(b, "processors", Runtime.getRuntime().availableProcessors());
        append(b, "cpu", cpuIdentity());
        append(b, "os.name", System.getProperty("os.name", ""));
        append(b, "os.version", System.getProperty("os.version", ""));
        append(b, "os.arch", System.getProperty("os.arch", ""));
        append(b, "java.version", System.getProperty("java.version", ""));
        append(b, "java.vm.version", System.getProperty("java.vm.version", ""));
        append(b, "java.vm.name", System.getProperty("java.vm.name", ""));
        append(b, "java.vm.vendor", System.getProperty("java.vm.vendor", ""));
        append(b, "tune.candidates", System.getProperty("kai.cpu.autotune.candidates", "4,6,8"));
        append(b, "tune.samples", System.getProperty("kai.cpu.autotune.samples", "3"));
        append(b, "tune.warmups", System.getProperty("kai.cpu.autotune.warmups", "1"));
        append(b, "tune.prefillBatch", System.getProperty("kai.cpu.autotune.prefillBatchTokens", "9"));
        append(b, "tune.physicalLayers", System.getProperty("kai.cpu.autotune.physicalLayers", "8"));
        append(b, "tune.nearTie", System.getProperty("kai.cpu.autotune.nearTieFraction", "0.03"));
        append(b, "tune.kernelStabilityWarmups", System.getProperty("kai.cpu.autotune.kernelStabilityWarmups", "2"));
        append(b, "tune.kernelStabilityPairs", System.getProperty("kai.cpu.autotune.kernelStabilityPairs", "5"));
        append(b, "tune.kernelStabilityConfirmPairs", System.getProperty("kai.cpu.autotune.kernelStabilityConfirmPairs", "3"));
        append(b, "tune.kernelStabilityMinWinFraction", System.getProperty("kai.cpu.autotune.kernelStabilityMinWinFraction", "0.75"));
        append(b, "tune.kernelStabilityMaxMadFraction", System.getProperty("kai.cpu.autotune.kernelStabilityMaxMadFraction", "0.08"));
        append(b, "tune.decodeIncumbent", System.getProperty("kai.cpu.autotune.decodeIncumbentThreads", "4"));
        append(b, "tune.conservativeThreadPolicy", System.getProperty("kai.cpu.autotune.conservativeThreadPolicy", "true"));
        append(b, "tune.decodeConfirmTrigger", System.getProperty("kai.cpu.autotune.decodeConfirmTriggerFraction", "0.02"));
        append(b, "tune.decodeReplacement", System.getProperty("kai.cpu.autotune.decodeReplacementFraction", "0.05"));
        append(b, "tune.decodeConfirmSamples", System.getProperty("kai.cpu.autotune.decodeConfirmSamples", "5"));
        append(b, "tune.decodeConfirmWarmups", System.getProperty("kai.cpu.autotune.decodeConfirmWarmups", "1"));
        append(b, "tune.q4Requested", KAIQ4_KCodec.requestedDecodeMode());
        append(b, "vector.moduleResolved", KAIQ4KVectorApiKernel.moduleResolved());
        append(b, "vector.candidateAvailable", KAIQ4KVectorApiKernel.available());
        append(b, "vector.lanes", KAIQ4KVectorApiKernel.lanes());
        append(b, "vector.bits", KAIQ4KVectorApiKernel.vectorBits());
        append(b, "q4.vectorQ8.available", KAILlamaWeightMatrix.q4KVectorQ8CandidateAvailable());
        append(b, "q4.vectorQ8.status", KAILlamaWeightMatrix.q4KVectorQ8CandidateStatus());
        append(b, "q4.vectorQ8OneReduce.available", KAILlamaWeightMatrix.q4KVectorQ8OneReduceCandidateAvailable());
        append(b, "q4.vectorQ8OneReduce.status", KAILlamaWeightMatrix.q4KVectorQ8OneReduceCandidateStatus());
        append(b, "q4.memorySegmentQ8OneReduce.available", KAILlamaWeightMatrix.q4KMemorySegmentQ8OneReduceCandidateAvailable());
        append(b, "q4.memorySegmentQ8OneReduce.status", KAILlamaWeightMatrix.q4KMemorySegmentQ8OneReduceCandidateStatus());
        append(b, "q4.memorySegmentF32Row.available", KAILlamaWeightMatrix.q4KMemorySegmentF32RowCandidateAvailable());
        append(b, "q4.memorySegmentF32Row.status", KAILlamaWeightMatrix.q4KMemorySegmentF32RowCandidateStatus());
        append(b, "q4.f32RowAuto", System.getProperty("kai.cpu.autotune.q4.f32RowAutoChallenger", "true"));
        append(b, "q4.llamaX8Auto", System.getProperty("kai.cpu.autotune.q4.llamaX8AutoChallenger", "false"));
        append(b, "q6.requested", KAILlamaWeightMatrix.q6KRequestedDecodeMode());
        append(b, "q6.vectorQ8OneReduce.available", KAILlamaWeightMatrix.q6KVectorQ8OneReduceCandidateAvailable());
        append(b, "q6.vectorQ8OneReduce.status", KAILlamaWeightMatrix.q6KVectorQ8OneReduceCandidateStatus());
        append(b, "q6.memorySegmentQ8OneReduce.available", KAILlamaWeightMatrix.q6KMemorySegmentQ8OneReduceCandidateAvailable());
        append(b, "q6.memorySegmentQ8OneReduce.status", KAILlamaWeightMatrix.q6KMemorySegmentQ8OneReduceCandidateStatus());
        append(b, "q6.memorySegmentF32Row.available", KAILlamaWeightMatrix.q6KMemorySegmentF32RowCandidateAvailable());
        append(b, "q6.memorySegmentF32Row.status", KAILlamaWeightMatrix.q6KMemorySegmentF32RowCandidateStatus());
        append(b, "q6.f32RowAuto", System.getProperty("kai.cpu.autotune.q6.f32RowAutoChallenger", "true"));
        append(b, "q6.b8873Auto", System.getProperty("kai.cpu.autotune.q6.b8873AutoChallenger", "false"));
        append(b, "q4.prefill.matmul.requested", KAILlamaWeightMatrix.q4KPrefillMatmulRequested());
        append(b, "q4.prefill.matmul.available", KAILlamaWeightMatrix.q4KPrefillMatmulAvailable());
        append(b, "q4.prefill.vectorUnpack.available", KAILlamaWeightMatrix.q4KPrefillVectorUnpackAvailable());
        append(b, "q4.prefill.vectorUnpack.status", KAILlamaWeightMatrix.q4KPrefillVectorUnpackStatus());
        append(b, "q4.prefill.hybridK9.available", KAILlamaWeightMatrix.q4KPrefillHybridK9Available());
        append(b, "q4.prefill.hybridK9.status", KAILlamaWeightMatrix.q4KPrefillHybridK9Status());
        append(b, "q4.prefill.q8K9.available", KAILlamaWeightMatrix.q4KPrefillQ8K9Available());
        append(b, "q4.prefill.q8K9.status", KAILlamaWeightMatrix.q4KPrefillQ8K9Status());
        append(b, "q6.prefill.requested", KAILlamaWeightMatrix.q6KPrefillRequested());
        append(b, "q6.prefill.hybridK9.available", KAILlamaWeightMatrix.q6KPrefillHybridK9Available());
        append(b, "q6.prefill.hybridK9.status", KAILlamaWeightMatrix.q6KPrefillHybridK9Status());
        append(b, "q4.prefill.feature.auto", false);
        append(b, "q4.legacyRepackAuto", System.getProperty(
                "kai.cpu.autotune.q4.includeLegacyRepackCandidates", "false"));
        append(b, "q4.repack8x8.enabled", KAIQ4K8x8RepackedMatrix.enabled());
        append(b, "q4.repack8x8.eligible", KAIQ4K8x8RepackedMatrix.globallyEligible());
        append(b, "executor.workerPriority", KAICpuParallelExecutor.workerPriority());
        append(b, "executor.cooperativeYield", KAICpuParallelExecutor.cooperativeYieldEnabled());
        append(b, "executor.yieldEvery", KAICpuParallelExecutor.yieldEvery());
        append(b, "executor.yieldMinWorkers", KAICpuParallelExecutor.yieldMinWorkers());
        append(b, "executor.minRows", KAICpuParallelExecutor.minRows());
        append(b, "executor.minOps", KAICpuParallelExecutor.minOps());

        Path path = model.path().toAbsolutePath().normalize();
        append(b, "model.path", path.toString());
        append(b, "model.size", model.sizeBytes());
        append(b, "model.mtime", safeLastModified(path));
        append(b, "model.name", model.name());
        append(b, "model.arch", model.architecture());
        append(b, "model.layers", model.layerCount());
        append(b, "model.embedding", model.embeddingSize());
        append(b, "model.contextTrain", model.contextTrain());
        append(b, "model.tensors", model.tensorCount());
        append(b, "model.tensorBytes", model.tensorStore().totalBytes());
        append(b, "tokenizer.model", model.metadataString("tokenizer.ggml.model"));
        append(b, "tokenizer.pre", model.metadataString("tokenizer.ggml.pre"));
        append(b, "general.file_type", String.valueOf(model.metadata("general.file_type")));

        List<KAITensor> tensors = new ArrayList<>(model.tensorStore().tensors());
        tensors.sort(Comparator.comparing(KAITensor::name));
        for (KAITensor tensor : tensors) {
            b.append("tensor=")
                    .append(tensor.name()).append('|')
                    .append(tensor.type()).append('|')
                    .append(Arrays.toString(tensor.shape())).append('|')
                    .append(tensor.byteSize()).append('|')
                    .append(tensor.offset()).append('\n');
        }
        return sha256Hex(b.toString());
    }

    public static String cpuIdentity() {
        String identifier = env("PROCESSOR_IDENTIFIER");
        if (!identifier.isBlank()) return identifier;
        String model = env("PROCESSOR_ARCHITECTURE");
        String level = env("PROCESSOR_LEVEL");
        String revision = env("PROCESSOR_REVISION");
        String combined = (model + "|" + level + "|" + revision).replaceAll("^\\|+|\\|+$", "");
        if (!combined.isBlank()) return combined;
        return System.getProperty("os.arch", "unknown") + "|"
                + Runtime.getRuntime().availableProcessors();
    }

    public static String shortFingerprint(String fingerprint) {
        if (fingerprint == null) return "";
        return fingerprint.length() <= 16 ? fingerprint : fingerprint.substring(0, 16);
    }

    static boolean roundTripForProbe() {
        Path oldDir = null;
        String previous = System.getProperty("kai.cpu.autotune.profileDir");
        try {
            oldDir = Files.createTempDirectory("kai-autotune-profile-probe-");
            System.setProperty("kai.cpu.autotune.profileDir", oldDir.toString());
            String fp = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
            int available = Math.max(2, Runtime.getRuntime().availableProcessors());
            int decode = Math.max(2, available - 1);
            Snapshot expected = new Snapshot(fp, available, decode, available, available,
                    "Q4_K_PACKED_DUAL_NIBBLE_2ACC_FMA", available,
                    true, true, 0.03, 9,
                    "Q4_K_PACKED_DUAL_NIBBLE_2ACC_FMA", false, 0.0,
                    "Q4_NEAR_TIE_PREFER_STABLE_FMA2",
                    "Q6_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED",
                    "Q6_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED",
                    false, 0.42, "VECTOR_Q8_1RED_FASTEST_OUTSIDE_NEAR_TIE",
                    decode, Math.max(2, decode - 1), 0.037,
                    false, 0.0, 0.05,
                    "CHALLENGER_BELOW_REPLACEMENT_MARGIN",
                    "Q4_K_PREFILL_AVX2_Q8_K_BATCH9_PACKED_1RED",
                    "Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE", 123456789L);
            Path target = profilePath(fp);
            Files.createDirectories(target.getParent());
            Properties p = encodeForProbe(expected);
            try (OutputStream out = Files.newOutputStream(target)) { p.store(out, "probe"); }
            Properties loaded = new Properties();
            try (InputStream in = Files.newInputStream(target)) { loaded.load(in); }
            Snapshot actual = parse(loaded, fp);
            validate(actual);
            return expected.equals(actual);
        } catch (Exception failure) {
            return false;
        } finally {
            if (previous == null) System.clearProperty("kai.cpu.autotune.profileDir");
            else System.setProperty("kai.cpu.autotune.profileDir", previous);
            if (oldDir != null) deleteTreeBestEffort(oldDir);
        }
    }

    private static Properties encode(KAILlamaModel model, Snapshot s) {
        Properties p = encodeForProbe(s);
        p.setProperty("cpu.identity", cpuIdentity());
        p.setProperty("cpu.processors", Integer.toString(Runtime.getRuntime().availableProcessors()));
        p.setProperty("java.version", System.getProperty("java.version", ""));
        p.setProperty("java.vm", System.getProperty("java.vm.name", ""));
        p.setProperty("model.path", model.path().toAbsolutePath().normalize().toString());
        p.setProperty("model.name", model.name());
        p.setProperty("model.architecture", model.architecture());
        p.setProperty("model.sizeBytes", Long.toString(model.sizeBytes()));
        return p;
    }

    private static Properties encodeForProbe(Snapshot s) {
        Properties p = new Properties();
        p.setProperty("schema", Integer.toString(SCHEMA));
        p.setProperty("compatibility", COMPATIBILITY);
        p.setProperty("fingerprint", s.fingerprint());
        p.setProperty("prefillThreads", Integer.toString(s.prefillThreads()));
        p.setProperty("decodeThreads", Integer.toString(s.decodeThreads()));
        p.setProperty("fastestDecodeThreads", Integer.toString(s.fastestDecodeThreads()));
        p.setProperty("fastestPrefillThreads", Integer.toString(s.fastestPrefillThreads()));
        p.setProperty("q4Mode", s.q4Mode());
        p.setProperty("q4Threads", Integer.toString(s.q4Threads()));
        p.setProperty("prefillNearTie", Boolean.toString(s.prefillNearTie()));
        p.setProperty("decodeNearTie", Boolean.toString(s.decodeNearTie()));
        p.setProperty("nearTieFraction", Double.toString(s.nearTieFraction()));
        p.setProperty("prefillBatchTokens", Integer.toString(s.prefillBatchTokens()));
        p.setProperty("q4FastestMode", s.q4FastestMode());
        p.setProperty("q4NearTie", Boolean.toString(s.q4NearTie()));
        p.setProperty("q4DeltaFraction", Double.toString(s.q4DeltaFraction()));
        p.setProperty("q4SelectionReason", s.q4SelectionReason());
        p.setProperty("q6Mode", s.q6Mode());
        p.setProperty("q6FastestMode", s.q6FastestMode());
        p.setProperty("q6NearTie", Boolean.toString(s.q6NearTie()));
        p.setProperty("q6DeltaFraction", Double.toString(s.q6DeltaFraction()));
        p.setProperty("q6SelectionReason", s.q6SelectionReason());
        p.setProperty("decodeIncumbentThreads", Integer.toString(s.decodeIncumbentThreads()));
        p.setProperty("decodeChallengerThreads", Integer.toString(s.decodeChallengerThreads()));
        p.setProperty("decodeInitialDeltaFraction", Double.toString(s.decodeInitialDeltaFraction()));
        p.setProperty("decodeConfirmationRan", Boolean.toString(s.decodeConfirmationRan()));
        p.setProperty("decodeConfirmationDeltaFraction", Double.toString(s.decodeConfirmationDeltaFraction()));
        p.setProperty("decodeReplacementFraction", Double.toString(s.decodeReplacementFraction()));
        p.setProperty("decodeSelectionReason", s.decodeSelectionReason());
        p.setProperty("prefillQ4KernelMode", s.prefillQ4KernelMode());
        p.setProperty("prefillQ6KernelMode", s.prefillQ6KernelMode());
        p.setProperty("createdEpochMillis", Long.toString(s.createdEpochMillis()));
        p.setProperty("createdAt", Instant.ofEpochMilli(s.createdEpochMillis()).toString());
        return p;
    }

    private static Snapshot parse(Properties p, String expectedFingerprint) {
        int schema = Integer.parseInt(required(p, "schema"));
        if (schema != SCHEMA) throw new IllegalArgumentException("schema=" + schema);
        if (!COMPATIBILITY.equals(required(p, "compatibility"))) {
            throw new IllegalArgumentException("kernel/profile compatibility changed");
        }
        String fingerprint = required(p, "fingerprint");
        if (!expectedFingerprint.equals(fingerprint)) {
            throw new IllegalArgumentException("fingerprint mismatch");
        }
        return new Snapshot(
                fingerprint,
                Integer.parseInt(required(p, "prefillThreads")),
                Integer.parseInt(required(p, "decodeThreads")),
                Integer.parseInt(required(p, "fastestDecodeThreads")),
                Integer.parseInt(required(p, "fastestPrefillThreads")),
                required(p, "q4Mode"),
                Integer.parseInt(required(p, "q4Threads")),
                Boolean.parseBoolean(required(p, "prefillNearTie")),
                Boolean.parseBoolean(required(p, "decodeNearTie")),
                Double.parseDouble(required(p, "nearTieFraction")),
                Integer.parseInt(required(p, "prefillBatchTokens")),
                required(p, "q4FastestMode"),
                Boolean.parseBoolean(required(p, "q4NearTie")),
                Double.parseDouble(required(p, "q4DeltaFraction")),
                required(p, "q4SelectionReason"),
                required(p, "q6Mode"),
                required(p, "q6FastestMode"),
                Boolean.parseBoolean(required(p, "q6NearTie")),
                Double.parseDouble(required(p, "q6DeltaFraction")),
                required(p, "q6SelectionReason"),
                Integer.parseInt(required(p, "decodeIncumbentThreads")),
                Integer.parseInt(required(p, "decodeChallengerThreads")),
                Double.parseDouble(required(p, "decodeInitialDeltaFraction")),
                Boolean.parseBoolean(required(p, "decodeConfirmationRan")),
                Double.parseDouble(required(p, "decodeConfirmationDeltaFraction")),
                Double.parseDouble(required(p, "decodeReplacementFraction")),
                required(p, "decodeSelectionReason"),
                required(p, "prefillQ4KernelMode"),
                required(p, "prefillQ6KernelMode"),
                Long.parseLong(required(p, "createdEpochMillis")));
    }

    private static boolean validQ4ModeName(String mode) {
        return mode != null && !mode.isBlank()
                && (mode.contains("FMA") || mode.contains("SCALAR")
                || mode.contains("Q8_K") || mode.contains("VECTOR_API_REPACK"));
    }

    static boolean acceptsQ4ModeForProbe(String mode) {
        return validQ4ModeName(mode);
    }

    private static boolean validQ6ModeName(String mode) {
        return mode != null && !mode.isBlank() && mode.startsWith("Q6_K_")
                && (mode.contains("FMA") || mode.contains("4WAY") || mode.contains("Q8_K"));
    }

    static boolean acceptsQ6ModeForProbe(String mode) { return validQ6ModeName(mode); }

    private static void validate(Snapshot s) {
        int available = Runtime.getRuntime().availableProcessors();
        if (s.prefillThreads() < 2 || s.prefillThreads() > available) {
            throw new IllegalArgumentException("invalid prefillThreads=" + s.prefillThreads());
        }
        if (s.decodeThreads() < 2 || s.decodeThreads() > available) {
            throw new IllegalArgumentException("invalid decodeThreads=" + s.decodeThreads());
        }
        if (s.fastestDecodeThreads() < 2 || s.fastestDecodeThreads() > available) {
            throw new IllegalArgumentException("invalid fastestDecodeThreads=" + s.fastestDecodeThreads());
        }
        if (s.fastestPrefillThreads() < 2 || s.fastestPrefillThreads() > available) {
            throw new IllegalArgumentException("invalid fastestPrefillThreads=" + s.fastestPrefillThreads());
        }
        if (s.q4Threads() < 2 || s.q4Threads() > available) {
            throw new IllegalArgumentException("invalid q4Threads=" + s.q4Threads());
        }
        if (!validQ4ModeName(s.q4Mode())) {
            throw new IllegalArgumentException("invalid q4Mode=" + s.q4Mode());
        }
        if (!Double.isFinite(s.nearTieFraction()) || s.nearTieFraction() < 0.0
                || s.nearTieFraction() > 0.20) {
            throw new IllegalArgumentException("invalid nearTieFraction=" + s.nearTieFraction());
        }
        if (s.prefillBatchTokens() < 2) {
            throw new IllegalArgumentException("invalid prefillBatchTokens=" + s.prefillBatchTokens());
        }
        if (!validQ4ModeName(s.q4FastestMode())) {
            throw new IllegalArgumentException("invalid q4FastestMode=" + s.q4FastestMode());
        }
        if (!("Q4_K_PREFILL_AVX2_MATMUL_N16".equals(s.prefillQ4KernelMode())
                || "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE".equals(s.prefillQ4KernelMode())
                || "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE".equals(s.prefillQ4KernelMode())
                || "Q4_K_PREFILL_AVX2_Q8_K_BATCH9_PACKED_1RED".equals(s.prefillQ4KernelMode())
                || "Q4_K_PREFILL_AVX2_FEATURE_K8".equals(s.prefillQ4KernelMode())
                || "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(s.prefillQ4KernelMode()))) {
            throw new IllegalArgumentException("invalid prefillQ4KernelMode=" + s.prefillQ4KernelMode());
        }
        if (!("Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE".equals(s.prefillQ6KernelMode())
                || "Q6_K_PREFILL_BATCH_TRANSPOSED_SCALAR".equals(s.prefillQ6KernelMode()))) {
            throw new IllegalArgumentException("invalid prefillQ6KernelMode=" + s.prefillQ6KernelMode());
        }
        if (!Double.isFinite(s.q4DeltaFraction()) || s.q4DeltaFraction() < 0.0
                || s.q4DeltaFraction() > 10.0) {
            throw new IllegalArgumentException("invalid q4DeltaFraction=" + s.q4DeltaFraction());
        }
        if (s.q4SelectionReason() == null || s.q4SelectionReason().isBlank()) {
            throw new IllegalArgumentException("invalid q4SelectionReason");
        }
        if (!validQ6ModeName(s.q6Mode()) || !validQ6ModeName(s.q6FastestMode())) {
            throw new IllegalArgumentException("invalid q6 mode=" + s.q6Mode());
        }
        if (!Double.isFinite(s.q6DeltaFraction()) || s.q6DeltaFraction() < 0.0
                || s.q6DeltaFraction() > 10.0) {
            throw new IllegalArgumentException("invalid q6DeltaFraction=" + s.q6DeltaFraction());
        }
        if (s.q6SelectionReason() == null || s.q6SelectionReason().isBlank()) {
            throw new IllegalArgumentException("invalid q6SelectionReason");
        }
        if (s.decodeIncumbentThreads() < 2 || s.decodeIncumbentThreads() > available) {
            throw new IllegalArgumentException("invalid decodeIncumbentThreads=" + s.decodeIncumbentThreads());
        }
        if (s.decodeChallengerThreads() < 2 || s.decodeChallengerThreads() > available) {
            throw new IllegalArgumentException("invalid decodeChallengerThreads=" + s.decodeChallengerThreads());
        }
        if (!Double.isFinite(s.decodeInitialDeltaFraction()) || s.decodeInitialDeltaFraction() < 0.0
                || s.decodeInitialDeltaFraction() > 10.0) {
            throw new IllegalArgumentException("invalid decodeInitialDeltaFraction=" + s.decodeInitialDeltaFraction());
        }
        if (!Double.isFinite(s.decodeConfirmationDeltaFraction()) || s.decodeConfirmationDeltaFraction() < 0.0
                || s.decodeConfirmationDeltaFraction() > 10.0) {
            throw new IllegalArgumentException("invalid decodeConfirmationDeltaFraction=" + s.decodeConfirmationDeltaFraction());
        }
        if (!Double.isFinite(s.decodeReplacementFraction()) || s.decodeReplacementFraction() < 0.0
                || s.decodeReplacementFraction() > 0.20) {
            throw new IllegalArgumentException("invalid decodeReplacementFraction=" + s.decodeReplacementFraction());
        }
        if (s.decodeSelectionReason() == null || s.decodeSelectionReason().isBlank()) {
            throw new IllegalArgumentException("invalid decodeSelectionReason");
        }
    }

    private static Path profilePath(String fingerprint) {
        return profileDirectory().resolve(fingerprint + ".properties");
    }

    private static String required(Properties p, String key) {
        String value = p.getProperty(key);
        if (value == null || value.isBlank()) throw new IllegalArgumentException("missing " + key);
        return value.trim();
    }

    private static void append(StringBuilder b, String key, Object value) {
        b.append(key).append('=').append(value == null ? "" : value).append('\n');
    }

    private static long safeLastModified(Path path) {
        try { return Files.getLastModifiedTime(path).toMillis(); }
        catch (IOException ignored) { return -1L; }
    }

    private static String env(String name) {
        try {
            String value = System.getenv(name);
            return value == null ? "" : value.trim();
        } catch (SecurityException ignored) {
            return "";
        }
    }

    private static String sha256Hex(String text) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(digest.digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 unavailable", impossible);
        }
    }

    private static void deleteTreeBestEffort(Path root) {
        try (var stream = Files.walk(root)) {
            stream.sorted(Comparator.reverseOrder()).forEach(path -> {
                try { Files.deleteIfExists(path); } catch (IOException ignored) { }
            });
        } catch (IOException ignored) { }
    }

    public record Snapshot(
            String fingerprint,
            int prefillThreads,
            int decodeThreads,
            int fastestDecodeThreads,
            int fastestPrefillThreads,
            String q4Mode,
            int q4Threads,
            boolean prefillNearTie,
            boolean decodeNearTie,
            double nearTieFraction,
            int prefillBatchTokens,
            String q4FastestMode,
            boolean q4NearTie,
            double q4DeltaFraction,
            String q4SelectionReason,
            String q6Mode,
            String q6FastestMode,
            boolean q6NearTie,
            double q6DeltaFraction,
            String q6SelectionReason,
            int decodeIncumbentThreads,
            int decodeChallengerThreads,
            double decodeInitialDeltaFraction,
            boolean decodeConfirmationRan,
            double decodeConfirmationDeltaFraction,
            double decodeReplacementFraction,
            String decodeSelectionReason,
            String prefillQ4KernelMode,
            String prefillQ6KernelMode,
            long createdEpochMillis) { }

    public record LoadResult(
            String status,
            Snapshot snapshot,
            Path path,
            String fingerprint,
            long loadNanos,
            String detail) {
        public boolean hit() { return snapshot != null && "HIT".equals(status); }
        public double loadMillis() { return loadNanos / 1_000_000.0; }
    }

    public record SaveResult(
            String status,
            Path path,
            long saveNanos,
            String detail) {
        public boolean saved() { return "SAVED".equals(status); }
        public double saveMillis() { return saveNanos / 1_000_000.0; }
    }
}
