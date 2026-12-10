package cl.mc3d.kai.llama;

import java.lang.management.CompilationMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * V6.32.0 CPU-only Java-25 source-guided Q4_K/Q6_K candidates.
 *
 * Normal AUTO treats Q4 and Q6 as a coupled decode configuration because the
 * V6.32.0 grouped dispatcher can share one compact Q8_K activation across
 * mixed Q4_K/Q6_K projections. The AUTO set is D=FMA2+FMA4, A=Vector/F32+FMA4,
 * B=Q4-Q8-1RED+FMA4 and C=Q4-Q8-1RED+Q6-Q8-1RED with cross-type
 * shared Q8. V6.32.0 introduced deterministic rotating/interleaved ranking.
 * V6.32.0 restores that certified D/A/B/C production set verbatim and moves
 * the source-guided llama.cpp-style E candidate to an explicit isolated A/B
 * diagnostic. E is never materialized during ordinary AUTO, can never affect
 * ranking/persistence, and its temporary repack is discarded after the probe.
 * All production candidates are ranked by median, then one
 * V6.32.0 alternating paired/MAD confirmation between the best two. This
 * removes the path dependence of the previous champion/challenger chain.
 * Both the LOWREG 8x8 repack and llama.cpp-style Q4_Kx8 remain available only
 * as explicit diagnostic probes and can never be selected or persisted by
 * normal AUTO.
 *
 * After the configuration winner is fixed, V6.32.0 measures a conservative
 * 4/6/8 worker set and selects the smallest worker count within the configured
 * near-tie window of the fastest median. This avoids spending all logical CPUs
 * on a memory-bandwidth-bound decode while AWT/Java2D, C2, GC and the OS still
 * need scheduler headroom. The legacy incumbent/replacement policy remains
 * available behind a rollback property. Prefill independently retains the
 * real-model Q4 scalar-vs-N16-vs-vector-unpack-vs-hybrid-K9 rotating tournament, Q6 scalar-vs-hybrid-K9 A/B, and its own thread tuning.
 * V6.32.0 added profile-hit JIT warm-up. V6.32.0 made prefill warm-up adaptive,
 * removed decode warm-up by default, and warmed each prefill candidate symmetrically.
 * V6.32.0 replaces the expensive first full profile-hit warm-up pass with a bounded
 * real-tensor micro JIT trigger, validates with only a few full representative passes,
 * and adds one bounded Q4/Q6 decode micro-pass to reduce first-token cold-JIT.
 * V6.32.0 adds the feature-lane K9 hybrid candidate for Q4. V6.32.0 extends
 * the same weight-vector reuse topology to Q6_K, benchmarks it against the
 * MemorySegment scalar prefill path, persists the winner, and splits real prompt
 * projection timing into Q4_K and Q6_K components. V6.32.0 adds a Q4_K x
 * Q8_K batch-9 packed one-reduction prefill candidate that quantizes each token
 * once per projection and reuses each Q4 packed weight vector across the panel.
 *
 * No GPU/native route is introduced here; this class only selects among the
 * existing Java CPU fallback kernels.
 */

public final class KAICpuThreadAutotuner {

    public static final String MODE = "PERSISTENT_JAVA25_MEMORYSEGMENT_PHYSICAL_MULTI_LAYER_SAMPLE_Q4_Q6_JOINT_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED_PREFILL_Q4_SCALAR_N16_VECTOR_UNPACK_HYBRID_K9_Q8K_BATCH9_1RED_Q6_SCALAR_HYBRID_K9_DECODE_INCUMBENT_PAIRED_CONFIRM_PROFILE_HIT_MICRO_JIT_DECODE_C2_STABILIZE_Q4_LLAMA3_V2_TIME_ALLOC_GATE_Q4_LLAMA3_V3_CASTSHAPE_BROADCAST_TIME_ALLOC_GATE_Q4_LLAMA3_V4_BYTE256_TIME_ALLOC_GATE_Q4_LLAMA3_V4_PROVEN_BASELINE_Q6_V6213_RECOVERY_ISOLATED_TIME_ALLOC_GATE_PROFILE_HIT_V62111_SINGLE_FULL_PHYSICAL_DECODE_WARMUP_Q6_V6213_PRODUCTION_PROMOTION_V62112_TARGETED_C2_ALLOCATION_GATE_V62113_PHYSICAL_Q6_FAILOVER_V62114_CONSERVATIVE_THREADS_4_6_8_LOWEST_NEAR_BEST_V62115";

    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune", "true"));
    private static final boolean FORCE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.force", "false"));
    /**
     * V6.32.0 UI diagnostic: one-shot profile/cache bypass scoped to the
     * background thread that is about to call initFromModel(). This avoids
     * mutating the process-wide -Dkai.cpu.autotune.force property and lets a
     * user compare cached preload versus a true fresh autotune after the GGUF
     * is already mapped/page-loaded.
     */
    /**
     * V6.32.0 process-wide one-shot request. Context creation may hop from
     * a SwingWorker to Java2D Queue Flusher before tuneOnce() runs, so a
     * ThreadLocal cannot carry the request across that boundary. tuneOnce()
     * is synchronized; getAndSet(false) therefore gives exactly one consumer.
     */
    private static final AtomicBoolean FORCE_FRESH_ONCE_PROCESS =
            new AtomicBoolean(false);

    /**
     * V6.32.0 one-shot context bootstrap for Q4 isolation/warmup.  The
     * request intentionally restores only the persisted kernel/thread choices
     * and skips every profile-hit JIT/full-topology warmup.  Like the V6.32.0
     * fresh request this must be process-wide because initFromModel() crosses
     * from SwingWorker to Java2D Queue Flusher before tuneOnce() executes.
     */
    private static final AtomicBoolean PROFILE_RESTORE_NO_WARMUP_ONCE_PROCESS =
            new AtomicBoolean(false);

    /**
     * V6.32.0 one-shot context bootstrap used only by the explicit Q4+Q6
     * warmup button. It intentionally bypasses CACHE, persistent-profile
     * lookup and every measured autotune path. Autotune remains fully present
     * for its normal buttons/callers; this flag only isolates warmup testing.
     */
    private static final AtomicBoolean WARMUP_NO_AUTOTUNE_ONCE_PROCESS =
            new AtomicBoolean(false);

    /**
     * V6.32.0 process-wide warmup-only session. Unlike the V6.32.0
     * one-shot bootstrap, this remains active across context recreation for
     * successive prompts. This is required because the UI intentionally frees
     * and rebuilds KAILlamaContext before each prompt. While active, every
     * tuneOnce() call takes the exact Q4/Q6 warmup bootstrap path: no CACHE,
     * no persistent profile lookup, no profile warmup and no measured autotune.
     * Normal Cached/Fresh flows explicitly end the session first.
     */
    private static final AtomicBoolean WARMUP_NO_AUTOTUNE_SESSION_PROCESS =
            new AtomicBoolean(false);

    /**
     * V6.32.0 UI runtime override. Zero means AUTO. This lives at the phase
     * selection layer, not in KAICpuParallelExecutor.setThreads(), so the
     * autotuner can continue benchmarking 4/6/8 (or future candidates) even
     * while the user has requested a fixed production worker count.
     */
    private static final AtomicInteger UI_THREAD_OVERRIDE = new AtomicInteger(0);
    private static final String UI_THREAD_OVERRIDE_SCOPE =
            "PREFILL_AND_DECODE_PHASE_RUNTIME_V62121";

    private static volatile String FRESH_REQUEST_THREAD = "";
    private static volatile String FRESH_CONSUME_THREAD = "";
    private static volatile boolean FRESH_REQUEST_CONSUMED = false;
    private static volatile String PROFILE_RESTORE_NO_WARMUP_REQUEST_THREAD = "";
    private static volatile String PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD = "";
    private static volatile boolean PROFILE_RESTORE_NO_WARMUP_CONSUMED = false;
    private static volatile String WARMUP_NO_AUTOTUNE_REQUEST_THREAD = "";
    private static volatile String WARMUP_NO_AUTOTUNE_CONSUME_THREAD = "";
    private static volatile boolean WARMUP_NO_AUTOTUNE_CONSUMED = false;
    private static volatile String WARMUP_NO_AUTOTUNE_SESSION_REQUEST_THREAD = "";
    private static volatile String WARMUP_NO_AUTOTUNE_SESSION_LAST_CONSUME_THREAD = "";
    /**
     * V6.32.0: kernels selected explicitly by the Q4+Q6 Warmup button.
     * Empty keeps the historical MemorySegment/F32 bootstrap for that type.
     */
    private static volatile String WARMUP_NO_AUTOTUNE_Q4_OVERRIDE = "";
    private static volatile String WARMUP_NO_AUTOTUNE_Q6_OVERRIDE = "";
    private static final int SAMPLES = Math.max(3,
            Integer.getInteger("kai.cpu.autotune.samples", 3));
    private static final int WARMUPS = Math.max(1,
            Integer.getInteger("kai.cpu.autotune.warmups", 1));
    private static final int PREFILL_BATCH_TOKENS = Math.max(2,
            Integer.getInteger("kai.cpu.autotune.prefillBatchTokens", 9));
    /**
     * V6.32.0: benchmark multiple physical decoder layers instead of timing
     * decoder.layer(0) repeatedly and multiplying by layerCount. Eight evenly
     * distributed layers are enough to stream a model working set far beyond
     * LLC while keeping autotune bounded. Set to the full layer count for an
     * exhaustive physical benchmark.
     */
    private static final int PHYSICAL_BENCHMARK_LAYERS = Math.max(1,
            Integer.getInteger("kai.cpu.autotune.physicalLayers", 8));
    private static final double NEAR_TIE_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.nearTieFraction", "0.03"));
    /**
     * V6.32.0: prefer the fewest workers that are still within the normal
     * near-tie window of the fastest measured candidate. Disable only for
     * rollback/comparison with the historical N-1 incumbent policy.
     */
    private static final boolean CONSERVATIVE_THREAD_POLICY = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.conservativeThreadPolicy", "true"));
    /** V6.32.0: a 2% decode-thread advantage is large enough to justify
     * an alternating paired confirmation instead of being discarded. The old
     * 5% value is retained as the strong-margin diagnostic threshold. */
    private static final double DECODE_CONFIRM_TRIGGER_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.decodeConfirmTriggerFraction", "0.02"));
    private static final double DECODE_REPLACEMENT_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.decodeReplacementFraction", "0.05"));
    private static final int DECODE_CONFIRM_SAMPLES = Math.max(3,
            Integer.getInteger("kai.cpu.autotune.decodeConfirmSamples", 5));
    private static final int DECODE_CONFIRM_WARMUPS = Math.max(1,
            Integer.getInteger("kai.cpu.autotune.decodeConfirmWarmups", 1));
    private static final double Q4_CONFIRM_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.q4ConfirmFraction", "0.05"));
    private static final int Q4_CONFIRM_SAMPLES = Math.max(3,
            Integer.getInteger("kai.cpu.autotune.q4ConfirmSamples", 3));
    private static final int Q4_CONFIRM_WARMUPS = Math.max(1,
            Integer.getInteger("kai.cpu.autotune.q4ConfirmWarmups", 1));
    private static final boolean INCLUDE_LEGACY_REPACK_CANDIDATES = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.includeLegacyRepackCandidates", "false"));
    // V6.32.0: both experimental repacks are diagnostics only. Neither one is
    // built during normal AUTO. This prevents their temporary direct/heap
    // footprint and very slow measurement from perturbing the D/A/B/C ranking.
    private static final boolean REAL_MODEL_REPACK_PROBE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.realModelRepackProbe", "false"));
    private static final boolean LLAMA_X8_PROBE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llamaX8Probe", "false"));
    // V6.32.0: the corrected X8 kernel is challenged only after the normal
    // production tournament has fixed its winner. This prevents repack memory
    // and warmup from perturbing D/A/B/P/M/C while still allowing X8 to enter
    // production when a paired real-matrix race proves it is faster.
    private static final boolean LLAMA_X8_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llamaX8AutoChallenger", "false"));
    private static final boolean Q6_B8873_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q6.b8873AutoChallenger", "false"));
    // V6.32.0: Java-friendly MemorySegment/F32 row kernels challenge only the
    // already-selected production configuration. Known X8/B8873 losers remain
    // explicit probes unless the user opts them back in.
    private static final boolean Q4_F32_ROW_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.f32RowAutoChallenger", "false"));
    /** V6.32.0: V6.32.0 V4 is a measured 5/5 winner and the best global
     * profile-hit Q4 result, so retain it as the AUTO baseline across this
     * compatibility bump instead of re-opening older Q4 races. */
    private static final boolean Q4_LLAMA3_V4_PROVEN_BASELINE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llama3V4ProvenBaseline", "true"));
    private static final boolean Q4_LLAMA3_V2_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llama3V2AutoChallenger", "true"));
    private static final boolean Q4_LLAMA3_V3_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llama3V3AutoChallenger", "false"));
    private static final boolean Q4_LLAMA3_V4_WIDEBYTE_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q4.llama3V4WideByteAutoChallenger", "true"));
    private static final boolean Q6_F32_ROW_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q6.f32RowAutoChallenger", "true"));
    /** V6.32.0 best-of-history: the exact V6.32.0 Q6/F32 source is
     * compiled under a fresh class identity and raced only after Q4 V4 is fixed. */
    private static final boolean Q6_V6213_RECOVERY_AUTO_CHALLENGER = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.q6.v6213RecoveryAutoChallenger", "true"));
    private static final int Q6_V6213_RECOVERY_WARMUP_PASSES = Math.max(1, Math.min(3,
            Integer.getInteger("kai.cpu.autotune.q6.v6213RecoveryWarmupPasses", 1)));
    private static final int Q6_V6213_RECOVERY_WARMUP_ROWS = Math.max(16, Math.min(512,
            Integer.getInteger("kai.cpu.autotune.q6.v6213RecoveryWarmupRows", 128)));
    private static final int DECODE_CONFIG_RANK_SAMPLES = Math.max(5,
            Integer.getInteger("kai.cpu.autotune.decodeConfigRankSamples", 5));
    private static final int DECODE_CONFIG_RANK_WARMUPS = Math.max(1,
            Integer.getInteger("kai.cpu.autotune.decodeConfigRankWarmups", 1));

    /**
     * V6.32.0: a profile hit first runs a tiny real-tensor JIT trigger on the
     * selected prefill kernel. Only then do full representative passes validate
     * stability. With the micro-trigger working, two ~hot full passes are enough;
     * if it fails to warm C2, the adaptive validator naturally continues.
     */
    private static final boolean PROFILE_HIT_WARMUP_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup", "true"));
    private static final int PROFILE_HIT_PREFILL_MICRO_ROWS = Math.max(16, Math.min(512,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.prefillMicroRows", 128)));
    private static final int PROFILE_HIT_PREFILL_MICRO_REPETITIONS = Math.max(1,
            clampWarmupPasses(
                    Integer.getInteger("kai.cpu.autotune.profileHitWarmup.prefillMicroRepetitions", 4), 12));
    private static final int PROFILE_HIT_PREFILL_WARMUP_MIN_PASSES = clampWarmupPasses(
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.prefillMinPasses", 2), 4);
    private static final int PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES = Math.max(
            PROFILE_HIT_PREFILL_WARMUP_MIN_PASSES,
            clampWarmupPasses(
                    Integer.getInteger("kai.cpu.autotune.profileHitWarmup.prefillMaxPasses", 4), 8));
    private static final double PROFILE_HIT_PREFILL_WARMUP_STABLE_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.stableFraction", "0.05"));
    private static final int PROFILE_HIT_PREFILL_WARMUP_STABLE_PASSES = Math.max(1,
            clampWarmupPasses(
                    Integer.getInteger("kai.cpu.autotune.profileHitWarmup.stablePasses", 1), 3));
    /**
     * V6.32.0: seed the selected Q4/Q6 kernels on real tensors before the
     * representative stabilization passes. This is still bounded and is not
     * timed as inference.
     */
    private static final int PROFILE_HIT_DECODE_MICRO_PASSES = clampWarmupPasses(
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeMicroPasses", 2), 4);
    private static final int PROFILE_HIT_DECODE_MICRO_ROWS = Math.max(16, Math.min(2048,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeMicroRows", 512)));

    /**
     * V6.32.0 representative decode-C2 stabilization. The default eight-pass
     * ceiling is deliberately far below a full autotune but high enough to
     * allow regular (non-OSR) C2 compilations to replace transient versions.
     */
    private static final boolean PROFILE_HIT_DECODE_STABILIZE_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.decodeStabilize", "true"));
    private static final int PROFILE_HIT_DECODE_STABILIZE_MIN_PASSES = Math.max(2, Math.min(6,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeStabilizeMinPasses", 3)));
    private static final int PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES = Math.max(
            PROFILE_HIT_DECODE_STABILIZE_MIN_PASSES, Math.min(12,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeStabilizeMaxPasses", 8)));
    private static final double PROFILE_HIT_DECODE_STABILIZE_TIME_FRACTION = clampTieFraction(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.decodeStabilizeTimeFraction", "0.05"));
    private static final int PROFILE_HIT_DECODE_STABILIZE_STABLE_PASSES = Math.max(1, Math.min(3,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeStabilizeStablePasses", 2)));
    private static final long PROFILE_HIT_DECODE_STABILIZE_COMPILER_DELTA_MS = Math.max(0L,
            Long.getLong("kai.cpu.autotune.profileHitWarmup.decodeStabilizeCompilerDeltaMs", 64L));
    private static final long PROFILE_HIT_DECODE_STABILIZE_ALLOCATION_CEILING_BYTES = Math.max(0L,
            Long.getLong("kai.cpu.autotune.profileHitWarmup.decodeStabilizeAllocationCeilingMiB", 64L))
            * 1024L * 1024L;
    private static final int PROFILE_HIT_DECODE_COMPILER_SETTLE_MAX_MS = Math.max(0, Math.min(1000,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeCompilerSettleMaxMs", 250)));
    private static final int PROFILE_HIT_DECODE_COMPILER_SETTLE_POLL_MS = Math.max(1, Math.min(50,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.decodeCompilerSettlePollMs", 50)));
    private static final CompilationMXBean PROFILE_HIT_COMPILER = ManagementFactory.getCompilationMXBean();
    /**
     * V6.32.0: the V6.32.0 PROFILE HIT run proved that a 1x128 subset seed is
     * too small: token 1 still paid ~1.5 s while tokens 2..8 averaged ~334 ms.
     * For the proven Q4-V4 + Q6-F32 pair, replace that micro seed with exactly
     * one sacrificial decode pass across every physical decoder layer using the
     * production grouped QKV3 / gate-up2 dispatch topology. The output is
     * discarded. There are never representative stabilization repetitions.
     * Allocation is observed only at the outer dispatch boundary; if the single
     * pass exceeds the ceiling it is recorded as HIGH and no further decode
     * warm-up is attempted. Existing V6.32.0-P1 tuning decisions remain valid.
     */
    private static final boolean PROFILE_HIT_BEST_HISTORY_C2_PRESERVE = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.bestHistoryC2Preserve", "true"));
    private static final int PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_PASSES = Math.max(0, Math.min(2,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.bestHistoryDecodeMicroPasses", 0)));
    private static final int PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_ROWS = Math.max(16, Math.min(512,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.bestHistoryDecodeMicroRows", 128)));
    private static final boolean PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.bestHistoryFullDecode", "true"));
    private static final long PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ALLOCATION_CEILING_BYTES = Math.max(0L,
            Long.getLong("kai.cpu.autotune.profileHitWarmup.bestHistoryFullDecodeAllocationCeilingMiB", 256L))
            * 1024L * 1024L;

    /**
     * V6.32.0 legacy micro-targeted C2 gate. V6.32.0 disables this by default:
     * the real logs showed that a 2048-row micro shape can cause HotSpot to lock
     * Q4/Q6 into a stable but high-allocation compiled form before the physical
     * topology is seen. It remains available only as an explicit diagnostic.
     */
    private static final boolean PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.bestHistoryTargetedC2", "false"));
    private static final int PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MAX_PASSES = Math.max(1, Math.min(8,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.bestHistoryTargetedC2MaxPasses", 4)));
    private static final int PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS = Math.max(128, Math.min(8192,
            Integer.getInteger("kai.cpu.autotune.profileHitWarmup.bestHistoryTargetedC2MicroRows", 2048)));
    private static final double PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ALLOCATION_BYTES_PER_ROW =
            positiveDoubleProperty(
                    "kai.cpu.autotune.profileHitWarmup.bestHistoryTargetedC2AllocationBytesPerRow", 1.0);

    /**
     * V6.32.0: keep the proven regular Q6 F32-row identity for the first real
     * all-physical-layer topology pass. If that pass reports a bad Q6 allocation
     * shape, give the isolated V6.32.0 identity one independent physical Q6-only
     * warm pass and one physical verification pass. Recovery is retained only
     * when it clears the allocation gate or materially improves on the regular
     * identity; Q4 is never micro-warmed or replayed by this failover.
     */
    private static final boolean PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.autotune.profileHitWarmup.physicalQ6Failover", "true"));
    private static final double PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ALLOCATION_BYTES_PER_ROW =
            positiveDoubleProperty(
                    "kai.cpu.autotune.profileHitWarmup.physicalQ6FailoverAllocationBytesPerRow", 1.0);
    private static final double PROFILE_HIT_PHYSICAL_Q6_FAILOVER_MIN_IMPROVEMENT_FRACTION =
            Math.max(0.0, Math.min(0.50, positiveDoubleProperty(
                    "kai.cpu.autotune.profileHitWarmup.physicalQ6FailoverMinImprovementPct", 10.0) / 100.0));


    /**
     * V6.32.0: every production prefill candidate receives the same dedicated
     * real-model warm-up budget before any timed tournament sample. The order is
     * rotated by pass to avoid consistently favoring the last candidate.
     */
    private static final int PREFILL_CANDIDATE_WARMUP_PASSES = Math.max(1,
            clampWarmupPasses(
                    Integer.getInteger("kai.cpu.autotune.prefillCandidateWarmupPasses", 3), 6));

    private static volatile boolean Q4_CONFIRMATION_RAN = false;
    private static volatile String Q4_CONFIRM_INCUMBENT_MODE = "";
    private static volatile String Q4_CONFIRM_CHALLENGER_MODE = "";
    private static volatile double Q4_CONFIRM_INITIAL_INCUMBENT_MS = Double.NaN;
    private static volatile double Q4_CONFIRM_INITIAL_CHALLENGER_MS = Double.NaN;
    private static volatile double Q4_CONFIRM_INCUMBENT_MS = Double.NaN;
    private static volatile double Q4_CONFIRM_CHALLENGER_MS = Double.NaN;
    private static volatile double Q4_CONFIRM_DELTA_FRACTION = Double.NaN;

    private static volatile boolean Q6_KERNEL_AB_RAN = false;
    private static volatile double Q6_KERNEL_FMA4_MS = Double.NaN;
    private static volatile double Q6_KERNEL_VECTOR_Q8_1RED_MS = Double.NaN;
    private static volatile double Q6_KERNEL_DELTA_FRACTION = Double.NaN;
    private static volatile String Q6_KERNEL_SELECTED = "";
    private static volatile String Q6_KERNEL_FASTEST = "";
    private static volatile String Q6_KERNEL_REASON = "NOT_RUN";

    // V6.32.0 paired production-real kernel stability diagnostics.
    private static volatile boolean Q4_STABILITY_RAN = false;
    private static volatile int Q4_STABILITY_CHALLENGER_WINS = 0;
    private static volatile int Q4_STABILITY_TOTAL_PAIRS = 0;
    private static volatile double Q4_STABILITY_MEDIAN_RATIO = Double.NaN;
    private static volatile double Q4_STABILITY_MAD_FRACTION = Double.NaN;
    private static volatile boolean Q4_STABILITY_CONFIRMATION_RAN = false;
    private static volatile String Q4_STABILITY_SCOPE = "FULL_DECODE_TOPOLOGY";
    private static volatile boolean Q6_STABILITY_RAN = false;
    private static volatile int Q6_STABILITY_CHALLENGER_WINS = 0;
    private static volatile int Q6_STABILITY_TOTAL_PAIRS = 0;
    private static volatile double Q6_STABILITY_MEDIAN_RATIO = Double.NaN;
    private static volatile double Q6_STABILITY_MAD_FRACTION = Double.NaN;
    private static volatile boolean Q6_STABILITY_CONFIRMATION_RAN = false;
    private static volatile String Q6_STABILITY_SCOPE = "FULL_DECODE_TOPOLOGY_WITH_SELECTED_Q4";

    // V6.32.0: Q4 and Q6 are no longer tuned as independent variables when
    // both are AUTO. The shared-Q8 optimization couples their runtime cost, so
    // the persisted decision is produced by a full-decode configuration
    // tournament. These diagnostics describe that tournament directly.
    private static volatile boolean DECODE_CONFIG_TOURNAMENT_RAN = false;
    private static volatile String DECODE_CONFIG_SELECTED = "";
    private static volatile String DECODE_CONFIG_SUMMARY = "{}";
    private static volatile String DECODE_CONFIG_RAW_Q4_FASTEST = "";
    private static volatile String DECODE_CONFIG_RAW_Q6_FASTEST = "CONFIG_DEPENDENT";
    private static volatile boolean DECODE_CONFIG_SHARED_Q8 = false;
    private static volatile int DECODE_CONFIG_RACES = 0;
    private static volatile int DECODE_CONFIG_LAST_CHALLENGER_WINS = 0;
    private static volatile int DECODE_CONFIG_LAST_TOTAL_PAIRS = 0;
    private static volatile double DECODE_CONFIG_LAST_MEDIAN_RATIO = Double.NaN;
    private static volatile double DECODE_CONFIG_LAST_MAD_FRACTION = Double.NaN;
    private static volatile boolean DECODE_CONFIG_LAST_CONFIRMATION_RAN = false;
    private static volatile long DECODE_CONFIG_TUNING_NANOS = 0L;
    private static volatile String DECODE_CONFIG_RANKING = "{}";
    private static volatile String DECODE_CONFIG_TOP1 = "";
    private static volatile String DECODE_CONFIG_TOP2 = "";
    private static volatile String DECODE_CONFIG_REPACK_PROBE = "DISABLED";
    private static volatile String DECODE_CONFIG_LLAMA_X8_PROBE = "DISABLED";

    private static volatile boolean PREFILL_KERNEL_AB_RAN = false;
    private static volatile double PREFILL_KERNEL_BASE_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_MATMUL_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_VECTOR_UNPACK_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_HYBRID_K9_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_Q8_K9_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_FEATURE_MS = Double.NaN;
    private static volatile double PREFILL_KERNEL_DELTA_FRACTION = Double.NaN;
    private static volatile String PREFILL_KERNEL_SELECTED = "";
    private static volatile String PREFILL_KERNEL_REASON = "NOT_RUN";
    private static volatile long PREFILL_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
    private static volatile long PREFILL_CANDIDATE_WARMUP_N16_NANOS = 0L;
    private static volatile long PREFILL_CANDIDATE_WARMUP_VECTOR_UNPACK_NANOS = 0L;
    private static volatile long PREFILL_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;
    private static volatile long PREFILL_CANDIDATE_WARMUP_Q8_K9_NANOS = 0L;

    // V6.32.0 Q6_K prefill scalar-vs-feature-K9 tournament.
    private static volatile boolean PREFILL_Q6_KERNEL_AB_RAN = false;
    private static volatile double PREFILL_Q6_KERNEL_SCALAR_MS = Double.NaN;
    private static volatile double PREFILL_Q6_KERNEL_HYBRID_K9_MS = Double.NaN;
    private static volatile double PREFILL_Q6_KERNEL_DELTA_FRACTION = Double.NaN;
    private static volatile String PREFILL_Q6_KERNEL_SELECTED = "";
    private static volatile String PREFILL_Q6_KERNEL_REASON = "NOT_RUN";
    private static volatile long PREFILL_Q6_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
    private static volatile long PREFILL_Q6_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;

    private static final WeakHashMap<KAILlamaForwardWeights, Result> CACHE = new WeakHashMap<>();
    private static volatile Result LAST = Result.notRun(
            "NOT_RUN", KAICpuParallelExecutor.threads());

    /* V6.32.0: persistent-profile diagnostics are intentionally orthogonal
       to the numerical Result so disk I/O can never become inference state. */
    private static volatile String PROFILE_STATUS = "NOT_CHECKED";
    private static volatile String PROFILE_SAVE_STATUS = "NOT_ATTEMPTED";
    private static volatile String PROFILE_FINGERPRINT = "";
    private static volatile String PROFILE_PATH = "";
    private static volatile double PROFILE_LOAD_MS = 0.0;
    private static volatile double PROFILE_SAVE_MS = 0.0;

    // V6.32.0 profile-hit micro-JIT + adaptive validation diagnostics. These are
    // intentionally not persisted because warm-up is execution state, not a tuning decision.
    private static volatile boolean PROFILE_HIT_WARMUP_RAN = false;
    private static volatile String PROFILE_HIT_WARMUP_REASON = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_PREFILL_SAMPLES_MS = "[]";
    private static volatile double PROFILE_HIT_WARMUP_PREFILL_LAST_DELTA_FRACTION = Double.NaN;
    private static volatile int PROFILE_HIT_WARMUP_PREFILL_EXECUTED = 0;
    private static volatile int PROFILE_HIT_WARMUP_DECODE_EXECUTED = 0;
    private static volatile int PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED = 0;
    private static volatile int PROFILE_HIT_WARMUP_PREFILL_MICRO_EXECUTED = 0;
    private static volatile long PROFILE_HIT_WARMUP_PREFILL_MICRO_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_DECODE_MICRO_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_DECODE_STABILIZE_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_PREFILL_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_DECODE_NANOS = 0L;
    private static volatile String PROFILE_HIT_WARMUP_DECODE_STOP_REASON = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_DECODE_SAMPLES_MS = "[]";
    private static volatile String PROFILE_HIT_WARMUP_DECODE_COMPILATION_DELTA_MS = "[]";
    private static volatile String PROFILE_HIT_WARMUP_DECODE_ALLOCATED_BYTES = "[]";
    private static volatile double PROFILE_HIT_WARMUP_DECODE_LAST_DELTA_FRACTION = Double.NaN;
    private static volatile long PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS = -1L;
    private static volatile long PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES = -1L;
    private static volatile boolean PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_RAN = false;
    private static volatile long PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES = -1L;
    private static volatile long PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_COMPILATION_DELTA_MS = -1L;
    private static volatile int PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_LAYERS = 0;
    private static volatile String PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_STATUS = "NOT_RUN";
    private static volatile boolean PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_RAN = false;
    private static volatile int PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_PASSES = 0;
    private static volatile long PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_NANOS = 0L;
    // V6.32.0 targeted C2/allocation-gate diagnostics.
    private static volatile boolean PROFILE_HIT_WARMUP_TARGETED_C2_RAN = false;
    private static volatile int PROFILE_HIT_WARMUP_TARGETED_C2_Q4_PASSES = 0;
    private static volatile int PROFILE_HIT_WARMUP_TARGETED_C2_Q6_PASSES = 0;
    private static volatile long PROFILE_HIT_WARMUP_TARGETED_C2_Q4_NANOS = 0L;
    private static volatile long PROFILE_HIT_WARMUP_TARGETED_C2_Q6_NANOS = 0L;
    private static volatile double PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_BYTES_PER_ROW = Double.NaN;
    private static volatile double PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_BYTES_PER_ROW = Double.NaN;
    private static volatile long PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_COMPILATION_DELTA_MS = -1L;
    private static volatile long PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_COMPILATION_DELTA_MS = -1L;
    private static volatile String PROFILE_HIT_WARMUP_TARGETED_C2_Q4_STATUS = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_TARGETED_C2_Q6_STATUS = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_TARGETED_C2_Q4_SAMPLES = "[]";
    private static volatile String PROFILE_HIT_WARMUP_TARGETED_C2_Q6_SAMPLES = "[]";
    // V6.32.0 real-topology Q6 failover diagnostics.
    private static volatile double PROFILE_HIT_WARMUP_FULL_Q4_BYTES_PER_ROW = Double.NaN;
    private static volatile double PROFILE_HIT_WARMUP_FULL_Q6_BYTES_PER_ROW = Double.NaN;
    private static volatile boolean PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_RAN = false;
    private static volatile int PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_PASSES = 0;
    private static volatile long PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_NANOS = 0L;
    private static volatile double PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_BYTES_PER_ROW = Double.NaN;
    private static volatile long PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_COMPILATION_DELTA_MS = -1L;
    private static volatile String PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_SELECTED_MODE = "NOT_RUN";
    private static volatile String PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS = "NOT_RUN";
    private static volatile KAIQ6_KCodec.DecodeMode PROFILE_HIT_RUNTIME_Q6_OVERRIDE = null;
    private static volatile long PROFILE_HIT_WARMUP_TOTAL_NANOS = 0L;
    private static volatile boolean PROFILE_HIT_WARMUP_COUNTERS_RESET = false;

    private KAICpuThreadAutotuner() { }

    public static boolean enabled() { return ENABLED; }
    public static boolean conservativeThreadPolicyEnabled() { return CONSERVATIVE_THREAD_POLICY; }
    public static String threadSelectionPolicy() {
        return CONSERVATIVE_THREAD_POLICY
                ? "LOWEST_WITHIN_NEAR_TIE_OF_FASTEST"
                : "LEGACY_N_MINUS_1_INCUMBENT_CONFIRM";
    }
    public static int reservedLogicalProcessors() {
        int available = KAICpuParallelExecutor.availableProcessors();
        List<Integer> configured = candidates(available);
        if (configured.isEmpty()) return 0;
        return Math.max(0, available - configured.get(configured.size() - 1));
    }
    public static int samples() { return SAMPLES; }
    public static int warmups() { return WARMUPS; }
    public static int prefillBatchTokens() { return PREFILL_BATCH_TOKENS; }
    public static int physicalBenchmarkLayersRequested() { return PHYSICAL_BENCHMARK_LAYERS; }
    public static String physicalBenchmarkPolicy() {
        return "EVENLY_DISTRIBUTED_PHYSICAL_DECODER_LAYERS_SCALE_BY_SAMPLE_RATIO";
    }
    public static double nearTieFraction() { return NEAR_TIE_FRACTION; }
    public static double nearTiePercent() { return NEAR_TIE_FRACTION * 100.0; }
    public static double decodeReplacementFraction() { return DECODE_REPLACEMENT_FRACTION; }
    public static double decodeConfirmTriggerFraction() { return DECODE_CONFIRM_TRIGGER_FRACTION; }
    public static double decodeConfirmTriggerPercent() { return DECODE_CONFIRM_TRIGGER_FRACTION * 100.0; }
    public static double decodeReplacementPercent() { return DECODE_REPLACEMENT_FRACTION * 100.0; }
    public static int decodeConfirmSamples() { return DECODE_CONFIRM_SAMPLES; }
    public static int decodeConfirmWarmups() { return DECODE_CONFIRM_WARMUPS; }
    public static double q4ConfirmFraction() { return Q4_CONFIRM_FRACTION; }
    public static double q4ConfirmPercent() { return Q4_CONFIRM_FRACTION * 100.0; }
    public static int q4ConfirmSamples() { return Q4_CONFIRM_SAMPLES; }
    public static int q4ConfirmWarmups() { return Q4_CONFIRM_WARMUPS; }
    public static boolean q4ConfirmationRan() { return Q4_CONFIRMATION_RAN; }
    public static String q4ConfirmationIncumbentMode() { return Q4_CONFIRM_INCUMBENT_MODE; }
    public static String q4ConfirmationChallengerMode() { return Q4_CONFIRM_CHALLENGER_MODE; }
    public static double q4ConfirmationInitialIncumbentMillis() { return Q4_CONFIRM_INITIAL_INCUMBENT_MS; }
    public static double q4ConfirmationInitialChallengerMillis() { return Q4_CONFIRM_INITIAL_CHALLENGER_MS; }
    public static double q4ConfirmationIncumbentMillis() { return Q4_CONFIRM_INCUMBENT_MS; }
    public static double q4ConfirmationChallengerMillis() { return Q4_CONFIRM_CHALLENGER_MS; }
    // Compatibility aliases for older diagnostics. In V6.32.0 "vector" means the fastest challenger.
    public static double q4ConfirmationInitialFma2Millis() { return Q4_CONFIRM_INITIAL_INCUMBENT_MS; }
    public static double q4ConfirmationInitialVectorMillis() { return Q4_CONFIRM_INITIAL_CHALLENGER_MS; }
    public static double q4ConfirmationFma2Millis() { return Q4_CONFIRM_INCUMBENT_MS; }
    public static double q4ConfirmationVectorMillis() { return Q4_CONFIRM_CHALLENGER_MS; }
    public static double q4ConfirmationDeltaPercent() { return Q4_CONFIRM_DELTA_FRACTION * 100.0; }
    public static boolean q6KernelAbRan() { return Q6_KERNEL_AB_RAN; }
    public static double q6KernelFma4Millis() { return Q6_KERNEL_FMA4_MS; }
    public static double q6KernelVectorQ8OneReduceMillis() { return Q6_KERNEL_VECTOR_Q8_1RED_MS; }
    public static double q6KernelDeltaPercent() { return Q6_KERNEL_DELTA_FRACTION * 100.0; }
    public static String q6KernelSelected() { return Q6_KERNEL_SELECTED; }
    public static String q6KernelFastest() { return Q6_KERNEL_FASTEST; }
    public static String q6KernelReason() { return Q6_KERNEL_REASON; }
    public static int kernelStabilityWarmups() { return KAICpuKernelPairedStability.WARMUPS; }
    public static int kernelStabilityPairs() { return KAICpuKernelPairedStability.PAIRS; }
    public static int kernelStabilityConfirmPairs() { return KAICpuKernelPairedStability.CONFIRM_PAIRS; }
    public static double kernelStabilityMinWinPercent() { return KAICpuKernelPairedStability.MIN_WIN_FRACTION * 100.0; }
    public static double kernelStabilityMaxMadPercent() { return KAICpuKernelPairedStability.MAX_MAD_FRACTION * 100.0; }
    public static boolean q4StabilityRan() { return Q4_STABILITY_RAN; }
    public static int q4StabilityChallengerWins() { return Q4_STABILITY_CHALLENGER_WINS; }
    public static int q4StabilityTotalPairs() { return Q4_STABILITY_TOTAL_PAIRS; }
    public static double q4StabilityMedianRatio() { return Q4_STABILITY_MEDIAN_RATIO; }
    public static double q4StabilityMadPercent() { return Q4_STABILITY_MAD_FRACTION * 100.0; }
    public static boolean q4StabilityConfirmationRan() { return Q4_STABILITY_CONFIRMATION_RAN; }
    public static String q4StabilityScope() { return Q4_STABILITY_SCOPE; }
    public static boolean q6StabilityRan() { return Q6_STABILITY_RAN; }
    public static int q6StabilityChallengerWins() { return Q6_STABILITY_CHALLENGER_WINS; }
    public static int q6StabilityTotalPairs() { return Q6_STABILITY_TOTAL_PAIRS; }
    public static double q6StabilityMedianRatio() { return Q6_STABILITY_MEDIAN_RATIO; }
    public static double q6StabilityMadPercent() { return Q6_STABILITY_MAD_FRACTION * 100.0; }
    public static boolean q6StabilityConfirmationRan() { return Q6_STABILITY_CONFIRMATION_RAN; }
    public static String q6StabilityScope() { return Q6_STABILITY_SCOPE; }
    public static boolean decodeConfigTournamentRan() { return DECODE_CONFIG_TOURNAMENT_RAN; }
    public static String decodeConfigSelected() { return DECODE_CONFIG_SELECTED; }
    public static String decodeConfigSummary() { return DECODE_CONFIG_SUMMARY; }
    public static String decodeConfigRawQ4Fastest() { return DECODE_CONFIG_RAW_Q4_FASTEST; }
    public static String decodeConfigRawQ6Fastest() { return DECODE_CONFIG_RAW_Q6_FASTEST; }
    public static boolean decodeConfigSharedQ8() { return DECODE_CONFIG_SHARED_Q8; }
    public static int decodeConfigRaces() { return DECODE_CONFIG_RACES; }
    public static int decodeConfigLastChallengerWins() { return DECODE_CONFIG_LAST_CHALLENGER_WINS; }
    public static int decodeConfigLastTotalPairs() { return DECODE_CONFIG_LAST_TOTAL_PAIRS; }
    public static double decodeConfigLastMedianRatio() { return DECODE_CONFIG_LAST_MEDIAN_RATIO; }
    public static double decodeConfigLastMadPercent() { return DECODE_CONFIG_LAST_MAD_FRACTION * 100.0; }
    public static boolean decodeConfigLastConfirmationRan() { return DECODE_CONFIG_LAST_CONFIRMATION_RAN; }
    public static double decodeConfigTuningMillis() { return DECODE_CONFIG_TUNING_NANOS / 1_000_000.0; }
    public static int decodeConfigRankSamples() { return DECODE_CONFIG_RANK_SAMPLES; }
    public static int decodeConfigRankWarmups() { return DECODE_CONFIG_RANK_WARMUPS; }
    public static String decodeConfigRanking() { return DECODE_CONFIG_RANKING; }
    public static String decodeConfigTop1() { return DECODE_CONFIG_TOP1; }
    public static String decodeConfigTop2() { return DECODE_CONFIG_TOP2; }
    public static String decodeConfigRepackProbe() { return DECODE_CONFIG_REPACK_PROBE; }
    public static String decodeConfigLlamaX8Probe() { return DECODE_CONFIG_LLAMA_X8_PROBE; }
    public static boolean prefillKernelAbRan() { return PREFILL_KERNEL_AB_RAN; }
    public static double prefillKernelBaseMillis() { return PREFILL_KERNEL_BASE_MS; }
    public static double prefillKernelMatmulMillis() { return PREFILL_KERNEL_MATMUL_MS; }
    public static double prefillKernelVectorUnpackMillis() { return PREFILL_KERNEL_VECTOR_UNPACK_MS; }
    public static double prefillKernelHybridK9Millis() { return PREFILL_KERNEL_HYBRID_K9_MS; }
    public static double prefillKernelQ8K9Millis() { return PREFILL_KERNEL_Q8_K9_MS; }
    public static double prefillKernelFeatureMillis() { return PREFILL_KERNEL_FEATURE_MS; }
    public static double prefillKernelDeltaPercent() { return PREFILL_KERNEL_DELTA_FRACTION * 100.0; }
    public static String prefillKernelSelected() { return PREFILL_KERNEL_SELECTED; }
    public static String prefillKernelReason() { return PREFILL_KERNEL_REASON; }
    public static int prefillCandidateWarmupPasses() { return PREFILL_CANDIDATE_WARMUP_PASSES; }
    public static double prefillCandidateWarmupScalarMillis() { return PREFILL_CANDIDATE_WARMUP_SCALAR_NANOS / 1_000_000.0; }
    public static double prefillCandidateWarmupN16Millis() { return PREFILL_CANDIDATE_WARMUP_N16_NANOS / 1_000_000.0; }
    public static double prefillCandidateWarmupVectorUnpackMillis() { return PREFILL_CANDIDATE_WARMUP_VECTOR_UNPACK_NANOS / 1_000_000.0; }
    public static double prefillCandidateWarmupHybridK9Millis() { return PREFILL_CANDIDATE_WARMUP_HYBRID_K9_NANOS / 1_000_000.0; }
    public static double prefillCandidateWarmupQ8K9Millis() { return PREFILL_CANDIDATE_WARMUP_Q8_K9_NANOS / 1_000_000.0; }
    public static boolean prefillQ6KernelAbRan() { return PREFILL_Q6_KERNEL_AB_RAN; }
    public static double prefillQ6KernelScalarMillis() { return PREFILL_Q6_KERNEL_SCALAR_MS; }
    public static double prefillQ6KernelHybridK9Millis() { return PREFILL_Q6_KERNEL_HYBRID_K9_MS; }
    public static double prefillQ6KernelDeltaPercent() { return PREFILL_Q6_KERNEL_DELTA_FRACTION * 100.0; }
    public static String prefillQ6KernelSelected() { return PREFILL_Q6_KERNEL_SELECTED; }
    public static String prefillQ6KernelReason() { return PREFILL_Q6_KERNEL_REASON; }
    public static double prefillQ6CandidateWarmupScalarMillis() { return PREFILL_Q6_CANDIDATE_WARMUP_SCALAR_NANOS / 1_000_000.0; }
    public static double prefillQ6CandidateWarmupHybridK9Millis() { return PREFILL_Q6_CANDIDATE_WARMUP_HYBRID_K9_NANOS / 1_000_000.0; }
    public static int configuredDecodeIncumbentThreads() {
        int available = KAICpuParallelExecutor.availableProcessors();
        int configured = Integer.getInteger(
                "kai.cpu.autotune.decodeIncumbentThreads", Math.min(4, available));
        return Math.max(2, Math.min(available, configured));
    }
    public static Result lastResult() { return LAST; }
    public static boolean persistentProfilesEnabled() { return KAICpuAutotuneProfileStore.enabled(); }
    public static String persistentProfileCompatibility() { return KAICpuAutotuneProfileStore.COMPATIBILITY; }
    public static String persistentProfileDirectory() { return KAICpuAutotuneProfileStore.profileDirectory().toString(); }
    public static String persistentProfileStatus() { return PROFILE_STATUS; }
    public static boolean persistentProfileHit() { return "HIT".equals(PROFILE_STATUS); }
    public static String persistentProfileSaveStatus() { return PROFILE_SAVE_STATUS; }
    public static String persistentProfileFingerprint() { return PROFILE_FINGERPRINT; }
    public static String persistentProfileFingerprintShort() {
        return KAICpuAutotuneProfileStore.shortFingerprint(PROFILE_FINGERPRINT);
    }
    public static String persistentProfilePath() { return PROFILE_PATH; }
    public static double persistentProfileLoadMillis() { return PROFILE_LOAD_MS; }
    public static double persistentProfileSaveMillis() { return PROFILE_SAVE_MS; }
    public static boolean profileHitWarmupEnabled() { return PROFILE_HIT_WARMUP_ENABLED; }
    /** Compatibility alias: returns the adaptive representative maximum. */
    public static int profileHitWarmupPrefillPasses() { return PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES; }
    public static int profileHitWarmupPrefillMinPasses() { return PROFILE_HIT_PREFILL_WARMUP_MIN_PASSES; }
    public static int profileHitWarmupPrefillMaxPasses() { return PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES; }
    public static int profileHitWarmupPrefillMicroRows() { return PROFILE_HIT_PREFILL_MICRO_ROWS; }
    public static int profileHitWarmupPrefillMicroRepetitions() { return PROFILE_HIT_PREFILL_MICRO_REPETITIONS; }
    public static double profileHitWarmupStablePercent() { return PROFILE_HIT_PREFILL_WARMUP_STABLE_FRACTION * 100.0; }
    public static int profileHitWarmupStablePasses() { return PROFILE_HIT_PREFILL_WARMUP_STABLE_PASSES; }
    /** Compatibility alias: V6.32.0 reports bounded decode micro-passes. */
    public static int profileHitWarmupDecodePasses() { return PROFILE_HIT_DECODE_MICRO_PASSES; }
    public static int profileHitWarmupDecodeMicroPasses() { return PROFILE_HIT_DECODE_MICRO_PASSES; }
    public static int profileHitWarmupDecodeMicroRows() { return PROFILE_HIT_DECODE_MICRO_ROWS; }
    public static boolean profileHitBestHistoryC2PreserveEnabled() { return PROFILE_HIT_BEST_HISTORY_C2_PRESERVE; }
    public static int profileHitBestHistoryDecodeMicroPasses() { return PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_PASSES; }
    public static int profileHitBestHistoryDecodeMicroRows() { return PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_ROWS; }
    public static boolean profileHitBestHistoryFullDecodeEnabled() { return PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ENABLED; }
    public static long profileHitBestHistoryFullDecodeAllocationCeilingBytes() { return PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ALLOCATION_CEILING_BYTES; }
    public static boolean profileHitBestHistoryTargetedC2Enabled() { return PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED; }
    public static int profileHitBestHistoryTargetedC2MaxPasses() { return PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MAX_PASSES; }
    public static int profileHitBestHistoryTargetedC2MicroRows() { return PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS; }
    public static double profileHitBestHistoryTargetedC2AllocationBytesPerRow() { return PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ALLOCATION_BYTES_PER_ROW; }
    public static boolean profileHitPhysicalQ6FailoverEnabled() { return PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED; }
    public static double profileHitPhysicalQ6FailoverAllocationBytesPerRow() { return PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ALLOCATION_BYTES_PER_ROW; }
    public static double profileHitPhysicalQ6FailoverMinImprovementPercent() { return PROFILE_HIT_PHYSICAL_Q6_FAILOVER_MIN_IMPROVEMENT_FRACTION * 100.0; }
    public static boolean profileHitWarmupBestHistoryFullDecodeRan() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_RAN; }
    public static double profileHitWarmupBestHistoryFullDecodeMillis() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_NANOS / 1_000_000.0; }
    public static long profileHitWarmupBestHistoryFullDecodeAllocatedBytes() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES; }
    public static long profileHitWarmupBestHistoryFullDecodeCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_COMPILATION_DELTA_MS; }
    public static int profileHitWarmupBestHistoryFullDecodeLayers() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_LAYERS; }
    public static String profileHitWarmupBestHistoryFullDecodeStatus() { return PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_STATUS; }
    public static boolean profileHitWarmupDecodeStabilizeEnabled() { return PROFILE_HIT_DECODE_STABILIZE_ENABLED; }
    public static int profileHitWarmupDecodeStabilizeMinPasses() { return PROFILE_HIT_DECODE_STABILIZE_MIN_PASSES; }
    public static int profileHitWarmupDecodeStabilizeMaxPasses() { return PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES; }
    public static double profileHitWarmupDecodeStabilizeTimePercent() { return PROFILE_HIT_DECODE_STABILIZE_TIME_FRACTION * 100.0; }
    public static int profileHitWarmupDecodeStabilizeStablePasses() { return PROFILE_HIT_DECODE_STABILIZE_STABLE_PASSES; }
    public static long profileHitWarmupDecodeStabilizeCompilerDeltaMs() { return PROFILE_HIT_DECODE_STABILIZE_COMPILER_DELTA_MS; }
    public static long profileHitWarmupDecodeStabilizeAllocationCeilingBytes() { return PROFILE_HIT_DECODE_STABILIZE_ALLOCATION_CEILING_BYTES; }
    public static boolean profileHitWarmupRan() { return PROFILE_HIT_WARMUP_RAN; }
    public static String profileHitWarmupReason() { return PROFILE_HIT_WARMUP_REASON; }
    public static String profileHitWarmupPrefillStopReason() { return PROFILE_HIT_WARMUP_PREFILL_STOP_REASON; }
    public static String profileHitWarmupPrefillSamplesMillis() { return PROFILE_HIT_WARMUP_PREFILL_SAMPLES_MS; }
    public static double profileHitWarmupPrefillLastDeltaPercent() { return PROFILE_HIT_WARMUP_PREFILL_LAST_DELTA_FRACTION * 100.0; }
    public static int profileHitWarmupPrefillExecuted() { return PROFILE_HIT_WARMUP_PREFILL_EXECUTED; }
    public static int profileHitWarmupDecodeExecuted() { return PROFILE_HIT_WARMUP_DECODE_EXECUTED; }
    public static int profileHitWarmupDecodeStabilizeExecuted() { return PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED; }
    public static int profileHitWarmupPrefillMicroExecuted() { return PROFILE_HIT_WARMUP_PREFILL_MICRO_EXECUTED; }
    public static double profileHitWarmupPrefillMicroMillis() { return PROFILE_HIT_WARMUP_PREFILL_MICRO_NANOS / 1_000_000.0; }
    public static double profileHitWarmupDecodeMicroMillis() { return PROFILE_HIT_WARMUP_DECODE_MICRO_NANOS / 1_000_000.0; }
    public static double profileHitWarmupDecodeStabilizeMillis() { return PROFILE_HIT_WARMUP_DECODE_STABILIZE_NANOS / 1_000_000.0; }
    public static String profileHitWarmupDecodeStopReason() { return PROFILE_HIT_WARMUP_DECODE_STOP_REASON; }
    public static String profileHitWarmupDecodeSamplesMillis() { return PROFILE_HIT_WARMUP_DECODE_SAMPLES_MS; }
    public static String profileHitWarmupDecodeCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_DECODE_COMPILATION_DELTA_MS; }
    public static String profileHitWarmupDecodeAllocatedBytes() { return PROFILE_HIT_WARMUP_DECODE_ALLOCATED_BYTES; }
    public static double profileHitWarmupDecodeLastDeltaPercent() { return PROFILE_HIT_WARMUP_DECODE_LAST_DELTA_FRACTION * 100.0; }
    public static long profileHitWarmupDecodeLastCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS; }
    public static long profileHitWarmupDecodeLastAllocatedBytes() { return PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES; }
    public static boolean profileHitWarmupQ6V6213RecoveryRan() { return PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_RAN; }
    public static int profileHitWarmupQ6V6213RecoveryPasses() { return PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_PASSES; }
    public static int profileHitWarmupQ6V6213RecoveryRows() { return Q6_V6213_RECOVERY_WARMUP_ROWS; }
    public static double profileHitWarmupQ6V6213RecoveryMillis() { return PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_NANOS / 1_000_000.0; }
    public static boolean profileHitWarmupTargetedC2Ran() { return PROFILE_HIT_WARMUP_TARGETED_C2_RAN; }
    public static int profileHitWarmupTargetedC2Q4Passes() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_PASSES; }
    public static int profileHitWarmupTargetedC2Q6Passes() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_PASSES; }
    public static double profileHitWarmupTargetedC2Q4Millis() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_NANOS / 1_000_000.0; }
    public static double profileHitWarmupTargetedC2Q6Millis() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_NANOS / 1_000_000.0; }
    public static double profileHitWarmupTargetedC2Q4LastBytesPerRow() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_BYTES_PER_ROW; }
    public static double profileHitWarmupTargetedC2Q6LastBytesPerRow() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_BYTES_PER_ROW; }
    public static long profileHitWarmupTargetedC2Q4LastCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_COMPILATION_DELTA_MS; }
    public static long profileHitWarmupTargetedC2Q6LastCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_COMPILATION_DELTA_MS; }
    public static String profileHitWarmupTargetedC2Q4Status() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_STATUS; }
    public static String profileHitWarmupTargetedC2Q6Status() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_STATUS; }
    public static String profileHitWarmupTargetedC2Q4Samples() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q4_SAMPLES; }
    public static String profileHitWarmupTargetedC2Q6Samples() { return PROFILE_HIT_WARMUP_TARGETED_C2_Q6_SAMPLES; }
    public static double profileHitWarmupFullQ4BytesPerRow() { return PROFILE_HIT_WARMUP_FULL_Q4_BYTES_PER_ROW; }
    public static double profileHitWarmupFullQ6BytesPerRow() { return PROFILE_HIT_WARMUP_FULL_Q6_BYTES_PER_ROW; }
    public static boolean profileHitWarmupPhysicalQ6FailoverRan() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_RAN; }
    public static int profileHitWarmupPhysicalQ6FailoverPasses() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_PASSES; }
    public static double profileHitWarmupPhysicalQ6FailoverMillis() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_NANOS / 1_000_000.0; }
    public static double profileHitWarmupPhysicalQ6RecoveryBytesPerRow() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_BYTES_PER_ROW; }
    public static long profileHitWarmupPhysicalQ6RecoveryCompilationDeltaMillis() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_COMPILATION_DELTA_MS; }
    public static String profileHitWarmupPhysicalQ6FailoverSelectedMode() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_SELECTED_MODE; }
    public static String profileHitWarmupPhysicalQ6FailoverStatus() { return PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS; }
    public static double profileHitWarmupPrefillMillis() { return PROFILE_HIT_WARMUP_PREFILL_NANOS / 1_000_000.0; }
    public static double profileHitWarmupDecodeMillis() { return PROFILE_HIT_WARMUP_DECODE_NANOS / 1_000_000.0; }
    public static double profileHitWarmupTotalMillis() { return PROFILE_HIT_WARMUP_TOTAL_NANOS / 1_000_000.0; }
    public static boolean profileHitWarmupCountersReset() { return PROFILE_HIT_WARMUP_COUNTERS_RESET; }

    public static String configuredThreadCandidates() {
        return candidates(KAICpuParallelExecutor.availableProcessors()).toString();
    }

    /** V6.32.0: lock production prefill+decode to one user-selected worker count. */
    public static int setUiThreadOverride(int threads) {
        int selected = KAICpuParallelExecutor.setThreads(threads);
        UI_THREAD_OVERRIDE.set(selected);
        return selected;
    }

    /** V6.32.0: return phase worker selection to the normal autotuned result. */
    public static void clearUiThreadOverride() {
        UI_THREAD_OVERRIDE.set(0);
    }

    public static boolean uiThreadOverrideEnabled() {
        return UI_THREAD_OVERRIDE.get() > 0;
    }

    public static int uiThreadOverrideThreads() {
        return UI_THREAD_OVERRIDE.get();
    }

    public static String uiThreadOverrideScope() {
        return UI_THREAD_OVERRIDE_SCOPE;
    }

    private static int phaseThreads(int autotunedThreads) {
        int fixed = UI_THREAD_OVERRIDE.get();
        return fixed > 0 ? fixed : autotunedThreads;
    }

    /** Apply the worker count measured for the batched prompt phase, unless UI-fixed. */
    public static int selectPrefillPhase() {
        Result r = LAST;
        return KAICpuParallelExecutor.setThreads(phaseThreads(r.prefillThreads()));
    }

    /** Apply measured kernels and decode worker count, unless UI-fixed. */
    public static int selectDecodePhase() {
        Result r = LAST;
        applyQ4ModeName(r.q4SelectedMode());
        applyQ6ModeName(r.q6SelectedMode());
        applyProfileHitRuntimeQ6Override();
        return KAICpuParallelExecutor.setThreads(phaseThreads(r.decodeThreads()));
    }

    /**
     * V6.32.0: request one fresh tune across a possible thread handoff. The
     * next tuneOnce() consumes the request atomically, ignoring both the
     * in-process weight cache and any matching persistent profile.
     */
    public static void requestFreshTuneOnceProcessWide() {
        FRESH_REQUEST_THREAD = Thread.currentThread().getName();
        FRESH_CONSUME_THREAD = "";
        FRESH_REQUEST_CONSUMED = false;
        FORCE_FRESH_ONCE_PROCESS.set(true);
    }

    /** Clears an unconsumed V6.32.0 process-wide one-shot request. */
    public static void clearFreshTuneOnceProcessWide() {
        FORCE_FRESH_ONCE_PROCESS.set(false);
    }

    private static boolean consumeFreshTuneRequestProcessWide() {
        boolean requested = FORCE_FRESH_ONCE_PROCESS.getAndSet(false);
        if (requested) {
            FRESH_CONSUME_THREAD = Thread.currentThread().getName();
            FRESH_REQUEST_CONSUMED = true;
        }
        return requested;
    }

    public static String freshTuneRequestScope() { return "PROCESS_WIDE_ONE_SHOT_V62119"; }
    public static String freshTuneRequestThread() { return FRESH_REQUEST_THREAD; }
    public static String freshTuneConsumeThread() { return FRESH_CONSUME_THREAD; }
    public static boolean freshTuneRequestConsumed() { return FRESH_REQUEST_CONSUMED; }

    /**
     * V6.32.0: restore a valid persistent profile exactly once, but do not
     * execute profile-hit warmup, full topology, Q6 failover, or any measured
     * autotune.  This creates an inference context after an isolated Q4 warmup
     * without perturbing the Q4 C2 state we are trying to observe.
     */
    public static void requestProfileRestoreWithoutWarmupOnceProcessWide() {
        PROFILE_RESTORE_NO_WARMUP_REQUEST_THREAD = Thread.currentThread().getName();
        PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD = "";
        PROFILE_RESTORE_NO_WARMUP_CONSUMED = false;
        PROFILE_RESTORE_NO_WARMUP_ONCE_PROCESS.set(true);
    }

    public static void clearProfileRestoreWithoutWarmupOnceProcessWide() {
        PROFILE_RESTORE_NO_WARMUP_ONCE_PROCESS.set(false);
    }

    private static boolean consumeProfileRestoreWithoutWarmupOnceProcessWide() {
        boolean requested = PROFILE_RESTORE_NO_WARMUP_ONCE_PROCESS.getAndSet(false);
        if (requested) {
            PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD = Thread.currentThread().getName();
            PROFILE_RESTORE_NO_WARMUP_CONSUMED = true;
        }
        return requested;
    }

    public static String profileRestoreWithoutWarmupScope() {
        return "PROCESS_WIDE_ONE_SHOT_PROFILE_RESTORE_NO_WARMUP_V62124";
    }
    public static String profileRestoreWithoutWarmupRequestThread() {
        return PROFILE_RESTORE_NO_WARMUP_REQUEST_THREAD;
    }
    public static String profileRestoreWithoutWarmupConsumeThread() {
        return PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD;
    }
    public static boolean profileRestoreWithoutWarmupConsumed() {
        return PROFILE_RESTORE_NO_WARMUP_CONSUMED;
    }

    /**
     * V6.32.0: request one context bootstrap that does not read or execute
     * autotune/profile state. This request is process-wide because context
     * creation crosses SwingWorker -> Java2D Queue Flusher.
     */
    public static void requestWarmupNoAutotuneOnceProcessWide() {
        WARMUP_NO_AUTOTUNE_REQUEST_THREAD = Thread.currentThread().getName();
        WARMUP_NO_AUTOTUNE_CONSUME_THREAD = "";
        WARMUP_NO_AUTOTUNE_CONSUMED = false;
        WARMUP_NO_AUTOTUNE_ONCE_PROCESS.set(true);
    }

    public static void clearWarmupNoAutotuneOnceProcessWide() {
        WARMUP_NO_AUTOTUNE_ONCE_PROCESS.set(false);
    }

    private static boolean consumeWarmupNoAutotuneOnceProcessWide() {
        boolean requested = WARMUP_NO_AUTOTUNE_ONCE_PROCESS.getAndSet(false);
        if (requested) {
            WARMUP_NO_AUTOTUNE_CONSUME_THREAD = Thread.currentThread().getName();
            WARMUP_NO_AUTOTUNE_CONSUMED = true;
        }
        return requested;
    }

    public static String warmupNoAutotuneScope() {
        return "PROCESS_WIDE_ONE_SHOT_WARMUP_NO_AUTOTUNE_V62130";
    }
    public static String warmupNoAutotuneRequestThread() {
        return WARMUP_NO_AUTOTUNE_REQUEST_THREAD;
    }
    public static String warmupNoAutotuneConsumeThread() {
        return WARMUP_NO_AUTOTUNE_CONSUME_THREAD;
    }
    public static boolean warmupNoAutotuneConsumed() {
        return WARMUP_NO_AUTOTUNE_CONSUMED;
    }

    /**
     * V6.32.0: keep warmup-only policy active across context recreation.
     * This does not remove or disable the autotuner globally; it only scopes
     * context creation to the explicit Q4+Q6 Warmup workflow until ended.
     */
    public static void beginWarmupNoAutotuneSessionProcessWide() {
        WARMUP_NO_AUTOTUNE_SESSION_REQUEST_THREAD = Thread.currentThread().getName();
        WARMUP_NO_AUTOTUNE_SESSION_LAST_CONSUME_THREAD = "";
        WARMUP_NO_AUTOTUNE_SESSION_PROCESS.set(true);
    }

    /** V6.32.0: called only by the explicit Q4+Q6 Warmup workflow. */
    public static void setWarmupNoAutotuneQ4Override(String kernelName) {
        WARMUP_NO_AUTOTUNE_Q4_OVERRIDE = kernelName == null ? "" : kernelName.trim();
        KAIQ4KMemorySegmentF32Llama3V3Kernel.setRecoveryActive(
                WARMUP_NO_AUTOTUNE_Q4_OVERRIDE.contains("V3_RECOVERY"));
    }

    public static void clearWarmupNoAutotuneQ4Override() {
        WARMUP_NO_AUTOTUNE_Q4_OVERRIDE = "";
        KAIQ4KMemorySegmentF32Llama3V3Kernel.setRecoveryActive(false);
    }

    public static String warmupNoAutotuneQ4Override() {
        return WARMUP_NO_AUTOTUNE_Q4_OVERRIDE;
    }

    public static void setWarmupNoAutotuneQ6Override(String kernelName) {
        WARMUP_NO_AUTOTUNE_Q6_OVERRIDE = kernelName == null ? "" : kernelName.trim();
    }

    public static void clearWarmupNoAutotuneQ6Override() {
        WARMUP_NO_AUTOTUNE_Q6_OVERRIDE = "";
    }

    public static String warmupNoAutotuneQ6Override() {
        return WARMUP_NO_AUTOTUNE_Q6_OVERRIDE;
    }

    public static void endWarmupNoAutotuneSessionProcessWide() {
        WARMUP_NO_AUTOTUNE_SESSION_PROCESS.set(false);
        clearWarmupNoAutotuneQ4Override();
        clearWarmupNoAutotuneQ6Override();
    }

    public static boolean warmupNoAutotuneSessionActive() {
        return WARMUP_NO_AUTOTUNE_SESSION_PROCESS.get();
    }

    public static String warmupNoAutotuneSessionScope() {
        return "PROCESS_WIDE_WARMUP_ONLY_CONTEXT_LIFETIME_V62130";
    }

    public static String warmupNoAutotuneSessionRequestThread() {
        return WARMUP_NO_AUTOTUNE_SESSION_REQUEST_THREAD;
    }

    public static String warmupNoAutotuneSessionLastConsumeThread() {
        return WARMUP_NO_AUTOTUNE_SESSION_LAST_CONSUME_THREAD;
    }

    /**
     * Source-compatible V6.32.0 names. Semantics are intentionally upgraded
     * from ThreadLocal to process-wide one-shot in V6.32.0.
     */
    public static void requestFreshTuneForCurrentThread() {
        requestFreshTuneOnceProcessWide();
    }

    public static void clearFreshTuneRequestForCurrentThread() {
        clearFreshTuneOnceProcessWide();
    }

    private static Result bootstrapWarmupNoAutotune(KAILlamaForwardWeights weights) {
        final String defaultBootstrapQ4 =
                "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
        final String requestedWarmupQ4 = WARMUP_NO_AUTOTUNE_Q4_OVERRIDE;
        final String bootstrapQ4 = requestedWarmupQ4 == null || requestedWarmupQ4.isBlank()
                ? defaultBootstrapQ4 : requestedWarmupQ4;
        final String defaultBootstrapQ6 =
                "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
        final String requestedWarmupQ6 = WARMUP_NO_AUTOTUNE_Q6_OVERRIDE;
        final String bootstrapQ6 = requestedWarmupQ6 == null || requestedWarmupQ6.isBlank()
                ? defaultBootstrapQ6 : requestedWarmupQ6;

        applyQ4ModeName(bootstrapQ4);
        applyQ6ModeName(bootstrapQ6);
        prepareSelectedQ4Layout(weights, decodeQ4ModeName(bootstrapQ4));

        // Keep whichever prefill implementation is already selected by its
        // normal startup default. The warmup experiment is about Q4/Q6 decode
        // C2 only; it does not rank or restore prefill candidates.
        PREFILL_KERNEL_AB_RAN = false;
        PREFILL_KERNEL_SELECTED = KAIQ4KBatchMatmulVectorKernel.selectedMode();
        PREFILL_KERNEL_REASON = "WARMUP_NO_AUTOTUNE_V62130";
        PREFILL_Q6_KERNEL_AB_RAN = false;
        PREFILL_Q6_KERNEL_SELECTED = KAIQ6KBatchFeatureK9ReuseKernel.selectedMode();
        PREFILL_Q6_KERNEL_REASON = "WARMUP_NO_AUTOTUNE_V62130";

        Q6_KERNEL_AB_RAN = false;
        Q6_KERNEL_SELECTED = bootstrapQ6;
        Q6_KERNEL_FASTEST = bootstrapQ6;
        Q6_KERNEL_REASON = WARMUP_NO_AUTOTUNE_Q6_OVERRIDE.isBlank()
                ? "WARMUP_NO_AUTOTUNE_V62130"
                : "WARMUP_NO_AUTOTUNE_V62164_Q6_OVERRIDE";
        Q4_STABILITY_RAN = false;
        Q6_STABILITY_RAN = false;
        DECODE_CONFIG_TOURNAMENT_RAN = false;
        DECODE_CONFIG_SELECTED = configLabelFromModeNames(bootstrapQ4, bootstrapQ6);
        DECODE_CONFIG_SUMMARY = "{WARMUP_NO_AUTOTUNE_V62130}";
        DECODE_CONFIG_RAW_Q4_FASTEST = bootstrapQ4;
        DECODE_CONFIG_RAW_Q6_FASTEST = bootstrapQ6;
        DECODE_CONFIG_SHARED_Q8 = false;
        DECODE_CONFIG_RACES = 0;
        DECODE_CONFIG_LAST_CHALLENGER_WINS = 0;
        DECODE_CONFIG_LAST_TOTAL_PAIRS = 0;
        DECODE_CONFIG_LAST_MEDIAN_RATIO = Double.NaN;
        DECODE_CONFIG_LAST_MAD_FRACTION = Double.NaN;
        DECODE_CONFIG_LAST_CONFIRMATION_RAN = false;
        DECODE_CONFIG_TUNING_NANOS = 0L;
        DECODE_CONFIG_RANKING = "{WARMUP_NO_AUTOTUNE_V62130}";
        DECODE_CONFIG_TOP1 = DECODE_CONFIG_SELECTED;
        DECODE_CONFIG_TOP2 = "";
        DECODE_CONFIG_REPACK_PROBE = "NOT_RUN_WARMUP_ONLY";
        DECODE_CONFIG_LLAMA_X8_PROBE = "NOT_RUN_WARMUP_ONLY";

        PROFILE_STATUS = "BYPASSED_WARMUP_NO_AUTOTUNE_V62130";
        PROFILE_FINGERPRINT = "";
        PROFILE_PATH = "";
        PROFILE_LOAD_MS = 0.0;
        PROFILE_SAVE_STATUS = "NOT_ATTEMPTED_WARMUP_ONLY";
        PROFILE_SAVE_MS = 0.0;
        PROFILE_HIT_WARMUP_RAN = false;
        PROFILE_HIT_WARMUP_REASON = "SKIPPED_WARMUP_NO_AUTOTUNE_V62130";

        int threads = uiThreadOverrideEnabled()
                ? uiThreadOverrideThreads()
                : KAICpuParallelExecutor.threads();
        Result result = Result.notRun("WARMUP_NO_AUTOTUNE_V62130", threads)
                .withSource("WARMUP_NO_AUTOTUNE_V62130");
        LAST = result;
        selectPrefillPhase();
        System.out.printf(
                "[KAI-KQUANT-WARMUP] context.bootstrap.noAutotune=true profile.lookup=false autotune.run=false session.active=%s q4=%s q6=%s prefill=%s q6Prefill=%s threads=%d request.thread=%s consume.thread=%s session.request.thread=%s session.consume.thread=%s%n",
                WARMUP_NO_AUTOTUNE_SESSION_PROCESS.get(),
                result.q4SelectedMode(), result.q6SelectedMode(),
                PREFILL_KERNEL_SELECTED, PREFILL_Q6_KERNEL_SELECTED, threads,
                WARMUP_NO_AUTOTUNE_REQUEST_THREAD,
                WARMUP_NO_AUTOTUNE_CONSUME_THREAD,
                WARMUP_NO_AUTOTUNE_SESSION_REQUEST_THREAD,
                WARMUP_NO_AUTOTUNE_SESSION_LAST_CONSUME_THREAD);
        return result;
    }

    /**
     * Legacy measured-only entry point retained for source compatibility.
     * Persistent lookup requires the model identity, so callers that own a
     * KAILlamaModel should use the three-argument overload.
     */
    public static synchronized Result tuneOnce(
            KAILlamaForwardWeights weights,
            KAITensorExecutionRouter router) {
        return tuneOnce(null, weights, router);
    }

    public static synchronized Result tuneOnce(
            KAILlamaModel model,
            KAILlamaForwardWeights weights,
            KAITensorExecutionRouter router) {

        // V6.32.0 warmup bootstrap is deliberately independent of the
        // autotune enable switch: it is not an autotune operation. Consume it
        // first so -Dkai.cpu.autotune=false still permits Q4/Q6 warmup-only
        // context creation.
        final boolean warmupNoAutotuneOneShot =
                consumeWarmupNoAutotuneOnceProcessWide();
        final boolean warmupNoAutotuneSession =
                WARMUP_NO_AUTOTUNE_SESSION_PROCESS.get();
        final boolean warmupNoAutotuneThisRun =
                warmupNoAutotuneOneShot || warmupNoAutotuneSession;
        if (warmupNoAutotuneThisRun) {
            if (warmupNoAutotuneSession) {
                WARMUP_NO_AUTOTUNE_SESSION_LAST_CONSUME_THREAD =
                        Thread.currentThread().getName();
            }
            return bootstrapWarmupNoAutotune(weights);
        }
        if (!ENABLED) {
            return LAST = Result.notRun("DISABLED", KAICpuParallelExecutor.threads());
        }
        final boolean explicitFreshThisRun = consumeFreshTuneRequestProcessWide();
        final boolean profileRestoreNoWarmupThisRun =
                consumeProfileRestoreWithoutWarmupOnceProcessWide();
        final boolean forceFreshThisRun = FORCE || explicitFreshThisRun;
        if (forceFreshThisRun && profileRestoreNoWarmupThisRun) {
            throw new IllegalStateException(
                    "V6.32.0 profile-restore-without-warmup conflicts with fresh autotune");
        }
        if (profileRestoreNoWarmupThisRun
                && (model == null || !KAICpuAutotuneProfileStore.enabled())) {
            throw new IllegalStateException(
                    "V6.32.0 isolated Q4 context requires an enabled persistent profile");
        }
        if (KAICpuParallelExecutor.hasExplicitThreadOverride()
                && !forceFreshThisRun
                && !profileRestoreNoWarmupThisRun) {
            PROFILE_STATUS = "BYPASSED_EXPLICIT_THREAD_OVERRIDE";
            return LAST = Result.notRun(
                    "EXPLICIT_THREAD_OVERRIDE", KAICpuParallelExecutor.threads());
        }
        Result cached = (forceFreshThisRun || profileRestoreNoWarmupThisRun)
                ? null : CACHE.get(weights);
        if (cached != null) {
            applyQ4ModeName(cached.q4SelectedMode());
            applyQ6ModeName(cached.q6SelectedMode());
            DECODE_CONFIG_SELECTED = configLabelFromModeNames(
                    cached.q4SelectedMode(), cached.q6SelectedMode());
            DECODE_CONFIG_SHARED_Q8 = configUsesSharedQ8(
                    cached.q4SelectedMode(), cached.q6SelectedMode());
            DECODE_CONFIG_RAW_Q4_FASTEST = cached.q4FastestMode();
            DECODE_CONFIG_RAW_Q6_FASTEST = "CONFIG_DEPENDENT_CACHE_REUSE";
            DECODE_CONFIG_RANKING = "{CACHE_REUSE}";
            DECODE_CONFIG_TOP1 = DECODE_CONFIG_SELECTED;
            DECODE_CONFIG_TOP2 = "";
            DECODE_CONFIG_REPACK_PROBE = "NOT_RUN_CACHE_REUSE";
            DECODE_CONFIG_LLAMA_X8_PROBE = "NOT_RUN_CACHE_REUSE";
            prepareSelectedQ4Layout(weights, decodeQ4ModeName(cached.q4SelectedMode()));
            LAST = cached.withSource("CACHE_REUSE");
            selectPrefillPhase();
            return LAST;
        }

        resetProfileHitWarmupDiagnostics();

        /*
         * V6.32.0: before any expensive benchmark, attempt an exact
         * CPU/JVM/model/kernel fingerprint match. FORCE deliberately bypasses
         * the read but still refreshes the profile after a measured tune.
         */
        if (model != null && KAICpuAutotuneProfileStore.enabled() && !forceFreshThisRun) {
            KAICpuAutotuneProfileStore.LoadResult load =
                    KAICpuAutotuneProfileStore.load(model);
            PROFILE_STATUS = load.status();
            PROFILE_FINGERPRINT = load.fingerprint();
            PROFILE_PATH = load.path() == null ? "" : load.path().toString();
            PROFILE_LOAD_MS = load.loadMillis();
            PROFILE_SAVE_STATUS = "NOT_ATTEMPTED";
            PROFILE_SAVE_MS = 0.0;
            if (load.hit()) {
                KAIQ4KBatchMatmulVectorKernel.applyPersistentMode(load.snapshot().prefillQ4KernelMode());
                KAIQ6KBatchFeatureK9ReuseKernel.applyPersistentMode(load.snapshot().prefillQ6KernelMode());
                PREFILL_KERNEL_AB_RAN = false;
                PREFILL_KERNEL_SELECTED = load.snapshot().prefillQ4KernelMode();
                PREFILL_KERNEL_REASON = "PERSISTENT_PROFILE_MATCH";
                PREFILL_KERNEL_BASE_MS = Double.NaN;
                PREFILL_KERNEL_MATMUL_MS = Double.NaN;
                PREFILL_KERNEL_VECTOR_UNPACK_MS = Double.NaN;
                PREFILL_KERNEL_HYBRID_K9_MS = Double.NaN;
                PREFILL_KERNEL_Q8_K9_MS = Double.NaN;
                PREFILL_KERNEL_FEATURE_MS = Double.NaN;
                PREFILL_KERNEL_DELTA_FRACTION = Double.NaN;
                PREFILL_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
                PREFILL_CANDIDATE_WARMUP_N16_NANOS = 0L;
                PREFILL_CANDIDATE_WARMUP_VECTOR_UNPACK_NANOS = 0L;
                PREFILL_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;
                PREFILL_CANDIDATE_WARMUP_Q8_K9_NANOS = 0L;
                PREFILL_Q6_KERNEL_AB_RAN = false;
                PREFILL_Q6_KERNEL_SCALAR_MS = Double.NaN;
                PREFILL_Q6_KERNEL_HYBRID_K9_MS = Double.NaN;
                PREFILL_Q6_KERNEL_DELTA_FRACTION = Double.NaN;
                PREFILL_Q6_KERNEL_SELECTED = load.snapshot().prefillQ6KernelMode();
                PREFILL_Q6_KERNEL_REASON = "PERSISTENT_PROFILE_MATCH";
                PREFILL_Q6_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
                PREFILL_Q6_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;
                Result result = Result.fromPersistentProfile(load.snapshot());
                applyQ4ModeName(result.q4SelectedMode());
                applyQ6ModeName(result.q6SelectedMode());
                Q6_KERNEL_AB_RAN = false;
                Q6_KERNEL_SELECTED = result.q6SelectedMode();
                Q6_KERNEL_FASTEST = result.q6FastestMode();
                Q6_KERNEL_REASON = "PERSISTENT_PROFILE_MATCH";
                Q6_KERNEL_FMA4_MS = Double.NaN;
                Q6_KERNEL_VECTOR_Q8_1RED_MS = Double.NaN;
                Q6_KERNEL_DELTA_FRACTION = result.q6DeltaFraction();
                Q4_STABILITY_RAN = false;
                Q6_STABILITY_RAN = false;
                DECODE_CONFIG_TOURNAMENT_RAN = false;
                DECODE_CONFIG_SELECTED = configLabelFromModeNames(
                        result.q4SelectedMode(), result.q6SelectedMode());
                DECODE_CONFIG_SUMMARY = "{PERSISTENT_PROFILE_MATCH}";
                DECODE_CONFIG_RAW_Q4_FASTEST = result.q4FastestMode();
                DECODE_CONFIG_RAW_Q6_FASTEST = "CONFIG_DEPENDENT_PERSISTED";
                DECODE_CONFIG_SHARED_Q8 = configUsesSharedQ8(
                        result.q4SelectedMode(), result.q6SelectedMode());
                DECODE_CONFIG_RACES = 0;
                DECODE_CONFIG_LAST_CHALLENGER_WINS = 0;
                DECODE_CONFIG_LAST_TOTAL_PAIRS = 0;
                DECODE_CONFIG_LAST_MEDIAN_RATIO = Double.NaN;
                DECODE_CONFIG_LAST_MAD_FRACTION = Double.NaN;
                DECODE_CONFIG_LAST_CONFIRMATION_RAN = false;
                DECODE_CONFIG_TUNING_NANOS = 0L;
                DECODE_CONFIG_RANKING = "{PERSISTENT_PROFILE_MATCH}";
                DECODE_CONFIG_TOP1 = DECODE_CONFIG_SELECTED;
                DECODE_CONFIG_TOP2 = "";
                DECODE_CONFIG_REPACK_PROBE = "NOT_RUN_PERSISTENT_PROFILE";
                DECODE_CONFIG_LLAMA_X8_PROBE = "NOT_RUN_PERSISTENT_PROFILE";
                Q4_STABILITY_CHALLENGER_WINS = 0;
                Q4_STABILITY_TOTAL_PAIRS = 0;
                Q4_STABILITY_MEDIAN_RATIO = Double.NaN;
                Q4_STABILITY_MAD_FRACTION = Double.NaN;
                Q4_STABILITY_CONFIRMATION_RAN = false;
                Q6_STABILITY_CHALLENGER_WINS = 0;
                Q6_STABILITY_TOTAL_PAIRS = 0;
                Q6_STABILITY_MEDIAN_RATIO = Double.NaN;
                Q6_STABILITY_MAD_FRACTION = Double.NaN;
                Q6_STABILITY_CONFIRMATION_RAN = false;
                prepareSelectedQ4Layout(weights, decodeQ4ModeName(result.q4SelectedMode()));
                if (profileRestoreNoWarmupThisRun) {
                    PROFILE_HIT_WARMUP_RAN = false;
                    PROFILE_HIT_WARMUP_REASON =
                            "SKIPPED_Q4_ISOLATED_CONTEXT_V62124";
                    result = result.withSource(
                            "PERSISTENT_PROFILE_NO_WARMUP_V62124");
                    System.out.printf(
                            "[KAI-Q4-WARMUP] context.profileRestore.noWarmup=true request.thread=%s consume.thread=%s q4=%s q6=%s prefillThreads=%d decodeThreads=%d%n",
                            PROFILE_RESTORE_NO_WARMUP_REQUEST_THREAD,
                            PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD,
                            result.q4SelectedMode(), result.q6SelectedMode(),
                            result.prefillThreads(), result.decodeThreads());
                } else {
                    runPersistentProfileHitWarmup(weights, router, result);
                }
                CACHE.put(weights, result);
                LAST = result;
                selectPrefillPhase();
                return result;
            }
            if (profileRestoreNoWarmupThisRun) {
                /*
                 * V6.32.0: a profile MISS is expected the first time a new
                 * JVM family/fingerprint is used (notably Java 21 after the
                 * runtime floor was lowered in V6.32.0).  The isolated
                 * Q4+Q6 warmup must therefore be able to create a context
                 * without running Fresh/autotune/profile warmup first.
                 *
                 * Bootstrap only the already-certified production decode
                 * kernels and keep the currently selected prefill modes.  No
                 * benchmark is executed and nothing is persisted as a tuned
                 * profile.  A later explicit Fresh run can still measure and
                 * save a Java-version-specific profile normally.
                 */
                final String bootstrapQ4 =
                        "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
                final String bootstrapQ6 =
                        "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
                applyQ4ModeName(bootstrapQ4);
                applyQ6ModeName(bootstrapQ6);
                prepareSelectedQ4Layout(weights, decodeQ4ModeName(bootstrapQ4));

                PREFILL_KERNEL_AB_RAN = false;
                PREFILL_KERNEL_SELECTED = KAIQ4KBatchMatmulVectorKernel.selectedMode();
                PREFILL_KERNEL_REASON = "PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128";
                PREFILL_Q6_KERNEL_AB_RAN = false;
                PREFILL_Q6_KERNEL_SELECTED = KAIQ6KBatchFeatureK9ReuseKernel.selectedMode();
                PREFILL_Q6_KERNEL_REASON = "PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128";

                Q6_KERNEL_AB_RAN = false;
                Q6_KERNEL_SELECTED = bootstrapQ6;
                Q6_KERNEL_FASTEST = bootstrapQ6;
                Q6_KERNEL_REASON = "PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128";
                Q4_STABILITY_RAN = false;
                Q6_STABILITY_RAN = false;
                DECODE_CONFIG_TOURNAMENT_RAN = false;
                DECODE_CONFIG_SELECTED = configLabelFromModeNames(bootstrapQ4, bootstrapQ6);
                DECODE_CONFIG_SUMMARY = "{PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128}";
                DECODE_CONFIG_RAW_Q4_FASTEST = bootstrapQ4;
                DECODE_CONFIG_RAW_Q6_FASTEST = bootstrapQ6;
                DECODE_CONFIG_SHARED_Q8 = false;
                DECODE_CONFIG_RACES = 0;
                DECODE_CONFIG_LAST_CHALLENGER_WINS = 0;
                DECODE_CONFIG_LAST_TOTAL_PAIRS = 0;
                DECODE_CONFIG_LAST_MEDIAN_RATIO = Double.NaN;
                DECODE_CONFIG_LAST_MAD_FRACTION = Double.NaN;
                DECODE_CONFIG_LAST_CONFIRMATION_RAN = false;
                DECODE_CONFIG_TUNING_NANOS = 0L;
                DECODE_CONFIG_RANKING = "{PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128}";
                DECODE_CONFIG_TOP1 = DECODE_CONFIG_SELECTED;
                DECODE_CONFIG_TOP2 = "";
                DECODE_CONFIG_REPACK_PROBE = "NOT_RUN_BOOTSTRAP";
                DECODE_CONFIG_LLAMA_X8_PROBE = "NOT_RUN_BOOTSTRAP";

                PROFILE_HIT_WARMUP_RAN = false;
                PROFILE_HIT_WARMUP_REASON =
                        "SKIPPED_PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128";
                PROFILE_SAVE_STATUS = "NOT_ATTEMPTED_BOOTSTRAP_NO_PROFILE";
                PROFILE_STATUS = PROFILE_STATUS + "_BOOTSTRAP_NO_WARMUP";

                int bootstrapThreads = uiThreadOverrideEnabled()
                        ? uiThreadOverrideThreads()
                        : KAICpuParallelExecutor.threads();
                Result result = Result.notRun(
                        "PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128",
                        bootstrapThreads).withSource(
                                "PROFILE_MISS_BOOTSTRAP_NO_WARMUP_V62128");
                CACHE.put(weights, result);
                LAST = result;
                selectPrefillPhase();
                System.out.printf(
                        "[KAI-KQUANT-WARMUP] context.profileRestore.noWarmup=true profile.hit=false bootstrap=true profile.status=%s q4=%s q6=%s prefill=%s q6Prefill=%s threads=%d request.thread=%s consume.thread=%s%n",
                        PROFILE_STATUS,
                        result.q4SelectedMode(), result.q6SelectedMode(),
                        PREFILL_KERNEL_SELECTED, PREFILL_Q6_KERNEL_SELECTED,
                        bootstrapThreads,
                        PROFILE_RESTORE_NO_WARMUP_REQUEST_THREAD,
                        PROFILE_RESTORE_NO_WARMUP_CONSUME_THREAD);
                return result;
            }
        } else if (model == null) {
            PROFILE_STATUS = "UNAVAILABLE_NO_MODEL_IDENTITY";
        } else if (forceFreshThisRun) {
            PROFILE_STATUS = FORCE
                    ? "BYPASSED_FORCE"
                    : "BYPASSED_EXPLICIT_FRESH_BUTTON";
            PROFILE_LOAD_MS = 0.0;
            PROFILE_SAVE_STATUS = "NOT_ATTEMPTED";
            PROFILE_SAVE_MS = 0.0;
            try {
                PROFILE_FINGERPRINT = KAICpuAutotuneProfileStore.fingerprint(model);
                PROFILE_PATH = KAICpuAutotuneProfileStore.profileDirectory()
                        .resolve(PROFILE_FINGERPRINT + ".properties").toString();
            } catch (RuntimeException ignored) {
                PROFILE_FINGERPRINT = "";
                PROFILE_PATH = "";
            }
        } else {
            PROFILE_STATUS = "DISABLED";
        }

        int available = KAICpuParallelExecutor.availableProcessors();
        List<Integer> candidates = candidates(available);
        if (candidates.isEmpty()) {
            Result result = Result.notRun("NO_CANDIDATES", KAICpuParallelExecutor.threads());
            CACHE.put(weights, result);
            return LAST = result;
        }

        DecodeBenchmarkPlan decodePlan = DecodeBenchmarkPlan.create(weights);
        PrefillBenchmarkPlan prefillPlan = PrefillBenchmarkPlan.create(
                weights, PREFILL_BATCH_TOKENS);
        int originalThreads = KAICpuParallelExecutor.threads();
        KAIQ4_KCodec.DecodeMode originalQ4 = KAIQ4_KCodec.activeDecodeMode();
        KAIQ6_KCodec.DecodeMode originalQ6 = KAIQ6_KCodec.activeDecodeMode();
        long tuneStart = System.nanoTime();

        try {
            /*
             * Stage 1 (V6.32.0): deterministic/interleaved ranking of all normal
             * Q4+Q6 AUTO configurations followed by one paired top-2 confirmation.
             * No candidate inherits an advantage from being the current champion.
             * The V6.32.0 LOWREG repack is explicitly probe-only.
             */
            long q4Start = System.nanoTime();
            int q4RepresentativeThreads = representativeThreads(candidates, available);
            JointConfigTournament jointTournament = null;
            boolean jointEligible = decodePlan.hasQ4K() && decodePlan.hasQ6K()
                    && KAIQ4_KCodec.autoDecodeMode() && KAIQ6_KCodec.autoDecodeMode()
                    && KAIQ4KVectorApiKernel.moduleResolved()
                    && KAIQ4KVectorApiKernel.available();
            if (jointEligible) {
                jointTournament = tuneJointDecodeConfigurations(
                        router, decodePlan, q4RepresentativeThreads);
                DECODE_CONFIG_TOURNAMENT_RAN = true;
                DECODE_CONFIG_SELECTED = jointTournament.selected().label();
                DECODE_CONFIG_SUMMARY = jointTournament.summary();
                DECODE_CONFIG_RAW_Q4_FASTEST = KAIQ4_KCodec.modeName(
                        jointTournament.rawQ4Fastest());
                DECODE_CONFIG_RAW_Q6_FASTEST = jointTournament.q6Medians().isEmpty()
                        ? "CONFIG_DEPENDENT_USE_TOURNAMENT"
                        : KAIQ6_KCodec.modeName(jointTournament.rawQ6Fastest());
                DECODE_CONFIG_SHARED_Q8 = jointTournament.selected().sharedQ8();
                DECODE_CONFIG_RACES = jointTournament.races();
                DECODE_CONFIG_TUNING_NANOS = jointTournament.nanos();
                DECODE_CONFIG_RANKING = jointTournament.ranking();
                DECODE_CONFIG_TOP1 = jointTournament.top1();
                DECODE_CONFIG_TOP2 = jointTournament.top2();
                DECODE_CONFIG_REPACK_PROBE = jointTournament.repackProbe();
                DECODE_CONFIG_LLAMA_X8_PROBE = jointTournament.llamaX8Probe();
                KAICpuKernelPairedStability.Result lastRace = jointTournament.lastRace();
                if (lastRace != null) {
                    DECODE_CONFIG_LAST_CHALLENGER_WINS = lastRace.challengerWins();
                    DECODE_CONFIG_LAST_TOTAL_PAIRS = lastRace.totalPairs();
                    DECODE_CONFIG_LAST_MEDIAN_RATIO = lastRace.medianRatio();
                    DECODE_CONFIG_LAST_MAD_FRACTION = lastRace.madFraction();
                    DECODE_CONFIG_LAST_CONFIRMATION_RAN = lastRace.confirmationRan();
                }
            } else {
                DECODE_CONFIG_TOURNAMENT_RAN = false;
                DECODE_CONFIG_SELECTED = "";
                DECODE_CONFIG_SUMMARY = "{}";
                DECODE_CONFIG_RAW_Q4_FASTEST = "";
                DECODE_CONFIG_RAW_Q6_FASTEST = "CONFIG_DEPENDENT";
                DECODE_CONFIG_SHARED_Q8 = false;
                DECODE_CONFIG_RACES = 0;
                DECODE_CONFIG_LAST_CHALLENGER_WINS = 0;
                DECODE_CONFIG_LAST_TOTAL_PAIRS = 0;
                DECODE_CONFIG_LAST_MEDIAN_RATIO = Double.NaN;
                DECODE_CONFIG_LAST_MAD_FRACTION = Double.NaN;
                DECODE_CONFIG_LAST_CONFIRMATION_RAN = false;
                DECODE_CONFIG_TUNING_NANOS = 0L;
                DECODE_CONFIG_RANKING = "{}";
                DECODE_CONFIG_TOP1 = "";
                DECODE_CONFIG_TOP2 = "";
                DECODE_CONFIG_REPACK_PROBE = "NOT_ELIGIBLE";
                DECODE_CONFIG_LLAMA_X8_PROBE = "NOT_ELIGIBLE";
            }
            LinkedHashMap<String, Map<Integer, Double>> q4Medians = new LinkedHashMap<>();
            LinkedHashMap<String, Map<Integer, List<Double>>> q4Samples = new LinkedHashMap<>();

            KAIQ4_KCodec.DecodeMode bestQ4;
            Q4Selection q4Selection;
            Q4_CONFIRMATION_RAN = false;
            Q4_CONFIRM_INCUMBENT_MODE = "";
            Q4_CONFIRM_CHALLENGER_MODE = "";
            Q4_CONFIRM_INITIAL_INCUMBENT_MS = Double.NaN;
            Q4_CONFIRM_INITIAL_CHALLENGER_MS = Double.NaN;
            Q4_CONFIRM_INCUMBENT_MS = Double.NaN;
            Q4_CONFIRM_CHALLENGER_MS = Double.NaN;
            Q4_CONFIRM_DELTA_FRACTION = Double.NaN;
            Q4_STABILITY_RAN = false;
            Q4_STABILITY_CHALLENGER_WINS = 0;
            Q4_STABILITY_TOTAL_PAIRS = 0;
            Q4_STABILITY_MEDIAN_RATIO = Double.NaN;
            Q4_STABILITY_MAD_FRACTION = Double.NaN;
            Q4_STABILITY_CONFIRMATION_RAN = false;

            if (jointTournament != null) {
                bestQ4 = jointTournament.selected().q4();
                q4Medians.putAll(jointTournament.q4Medians());
                q4Samples.putAll(jointTournament.q4Samples());
                q4Selection = new Q4Selection(
                        bestQ4, jointTournament.rawQ4Fastest(), false, 0.0,
                        "JOINT_DECODE_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED_SELECTED_"
                                + jointTournament.selected().label());
                // Old per-kernel stability fields are deliberately not reused:
                // V6.32.0 retains the complete Q4+Q6 configuration as the unit of
                // selection. The decodeConfig.* diagnostics below are canonical.
                Q4_STABILITY_SCOPE = "SUPERSEDED_BY_JOINT_DECODE_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED";
                Q4_STABILITY_RAN = false;
                Q4_CONFIRMATION_RAN = false;
                Q4_CONFIRM_INCUMBENT_MODE = "";
                Q4_CONFIRM_CHALLENGER_MODE = "";
                Q4_CONFIRM_INITIAL_INCUMBENT_MS = Double.NaN;
                Q4_CONFIRM_INITIAL_CHALLENGER_MS = Double.NaN;
                Q4_CONFIRM_INCUMBENT_MS = Double.NaN;
                Q4_CONFIRM_CHALLENGER_MS = Double.NaN;
                Q4_CONFIRM_DELTA_FRACTION = Double.NaN;
            } else if (decodePlan.hasQ4K() && KAIQ4_KCodec.autoDecodeMode()) {
                Q4_STABILITY_SCOPE = "FULL_DECODE_TOPOLOGY";
                List<KAIQ4_KCodec.DecodeMode> modes = q4Modes(decodePlan);
                KAICpuParallelExecutor.setThreads(q4RepresentativeThreads);
                // Q4 is tuned first with the stable Q6 incumbent.  Q6 is then
                // tuned production-real with the selected Q4 fixed below.
                KAIQ6_KCodec.DecodeMode q6DuringQ4 = KAIQ6_KCodec.autoDecodeMode()
                        ? KAIQ6_KCodec.DecodeMode.FMA4 : KAIQ6_KCodec.activeDecodeMode();
                KAIQ6_KCodec.setBenchmarkDecodeMode(q6DuringQ4);

                if (modes.contains(KAIQ4_KCodec.DecodeMode.FMA2) && modes.size() > 1) {
                    KAIQ4_KCodec.DecodeMode incumbent = KAIQ4_KCodec.DecodeMode.FMA2;
                    ArrayList<Double> incumbentSamples = new ArrayList<>();
                    KAICpuKernelPairedStability.Result bestStable = null;
                    KAIQ4_KCodec.DecodeMode bestStableMode = null;
                    KAICpuKernelPairedStability.Result strongest = null;
                    KAIQ4_KCodec.DecodeMode strongestMode = null;

                    for (KAIQ4_KCodec.DecodeMode challenger : modes) {
                        if (challenger == incumbent) continue;
                        KAICpuKernelPairedStability.Result paired =
                                KAICpuKernelPairedStability.compare(
                                        KAIQ4_KCodec.modeName(incumbent),
                                        KAIQ4_KCodec.modeName(challenger),
                                        () -> KAIQ4_KCodec.setBenchmarkDecodeMode(incumbent),
                                        () -> KAIQ4_KCodec.setBenchmarkDecodeMode(challenger),
                                        () -> decodePlan.measure(router),
                                        NEAR_TIE_FRACTION);
                        incumbentSamples.addAll(paired.incumbentSamples());
                        q4Medians.put(KAIQ4_KCodec.modeName(challenger),
                                Map.of(q4RepresentativeThreads, paired.challengerMedianMs()));
                        q4Samples.put(KAIQ4_KCodec.modeName(challenger),
                                Map.of(q4RepresentativeThreads, paired.challengerSamples()));

                        if (strongest == null
                                || paired.medianRatio() > strongest.medianRatio()) {
                            strongest = paired;
                            strongestMode = challenger;
                        }
                        if (paired.challengerSelected()
                                && (bestStable == null
                                    || paired.medianRatio() > bestStable.medianRatio())) {
                            bestStable = paired;
                            bestStableMode = challenger;
                        }
                    }

                    double incumbentMedian = medianList(incumbentSamples);
                    q4Medians.put(KAIQ4_KCodec.modeName(incumbent),
                            Map.of(q4RepresentativeThreads, incumbentMedian));
                    q4Samples.put(KAIQ4_KCodec.modeName(incumbent),
                            Map.of(q4RepresentativeThreads, List.copyOf(incumbentSamples)));

                    KAICpuKernelPairedStability.Result diagnostic =
                            bestStable != null ? bestStable : strongest;
                    if (bestStable != null) {
                        bestQ4 = bestStableMode;
                        q4Selection = new Q4Selection(
                                bestQ4, bestQ4, false, bestStable.deltaFraction(),
                                bestStable.reason() + "_FULL_DECODE_TOPOLOGY");
                    } else {
                        bestQ4 = incumbent;
                        KAIQ4_KCodec.DecodeMode rawFastest = incumbent;
                        boolean nearTie = false;
                        double delta = 0.0;
                        String reason = "PAIRED_STABILITY_PREFER_FMA2";
                        if (strongest != null) {
                            if (strongest.challengerMedianMs() < strongest.incumbentMedianMs()) {
                                rawFastest = strongestMode;
                            }
                            nearTie = strongest.nearTie();
                            delta = strongest.deltaFraction();
                            reason += "_" + strongest.reason();
                        }
                        q4Selection = new Q4Selection(
                                bestQ4, rawFastest, nearTie, delta, reason);
                    }

                    if (diagnostic != null) {
                        Q4_CONFIRMATION_RAN = diagnostic.confirmationRan();
                        Q4_CONFIRM_INCUMBENT_MODE = diagnostic.incumbentName();
                        Q4_CONFIRM_CHALLENGER_MODE = diagnostic.challengerName();
                        Q4_CONFIRM_INITIAL_INCUMBENT_MS = diagnostic.initialIncumbentMedianMs();
                        Q4_CONFIRM_INITIAL_CHALLENGER_MS = diagnostic.initialChallengerMedianMs();
                        Q4_CONFIRM_INCUMBENT_MS = diagnostic.incumbentMedianMs();
                        Q4_CONFIRM_CHALLENGER_MS = diagnostic.challengerMedianMs();
                        Q4_CONFIRM_DELTA_FRACTION = diagnostic.deltaFraction();
                        Q4_STABILITY_RAN = true;
                        Q4_STABILITY_CHALLENGER_WINS = diagnostic.challengerWins();
                        Q4_STABILITY_TOTAL_PAIRS = diagnostic.totalPairs();
                        Q4_STABILITY_MEDIAN_RATIO = diagnostic.medianRatio();
                        Q4_STABILITY_MAD_FRACTION = diagnostic.madFraction();
                        Q4_STABILITY_CONFIRMATION_RAN = diagnostic.confirmationRan();
                    }
                } else {
                    bestQ4 = modes.get(0);
                    KAIQ4_KCodec.setBenchmarkDecodeMode(bestQ4);
                    for (int warm = 0; warm < KAICpuKernelPairedStability.WARMUPS; warm++) {
                        decodePlan.measure(router);
                    }
                    double[] single = new double[Math.max(3, SAMPLES)];
                    for (int i = 0; i < single.length; i++) {
                        single[i] = decodePlan.measure(router) / 1_000_000.0;
                    }
                    q4Medians.put(KAIQ4_KCodec.modeName(bestQ4),
                            Map.of(q4RepresentativeThreads, median(single)));
                    q4Samples.put(KAIQ4_KCodec.modeName(bestQ4),
                            Map.of(q4RepresentativeThreads, immutableSamples(single)));
                    q4Selection = new Q4Selection(
                            bestQ4, bestQ4, false, 0.0,
                            "SINGLE_Q4_MODE_PRODUCTION_REAL");
                }
            } else {
                bestQ4 = KAIQ4_KCodec.activeDecodeMode();
                q4Selection = new Q4Selection(
                        bestQ4, bestQ4, false, 0.0, "EXPLICIT_Q4_MODE");
            }
            KAIQ4_KCodec.selectAutotunedDecodeMode(bestQ4);
            prepareSelectedQ4Layout(weights, bestQ4);
            long q4TuneNanos = System.nanoTime() - q4Start;

            /*
             * V6.32.0 fallback: independent Q6 A/B is used only when joint AUTO is unavailable.  With the Q4 winner
             * fixed, vary only Q6 and measure DecodeBenchmarkPlan.measure(),
             * i.e. the same group3/group2 topology used by production.  This
             * naturally includes V6.32.0 cross-type shared-Q8 reuse.
             */
            long q6Start = System.nanoTime();
            LinkedHashMap<String, Map<Integer, Double>> q6MediansMutable = new LinkedHashMap<>();
            KAIQ6_KCodec.DecodeMode bestQ6 = KAIQ6_KCodec.activeDecodeMode();
            KAIQ6_KCodec.DecodeMode fastestQ6 = bestQ6;
            boolean q6NearTie = false;
            double q6DeltaFraction = 0.0;
            String q6SelectionReason = "EXPLICIT_Q6_MODE";
            Q6_KERNEL_AB_RAN = false;
            Q6_KERNEL_FMA4_MS = Double.NaN;
            Q6_KERNEL_VECTOR_Q8_1RED_MS = Double.NaN;
            Q6_KERNEL_DELTA_FRACTION = Double.NaN;
            Q6_KERNEL_SELECTED = KAIQ6_KCodec.modeName(bestQ6);
            Q6_KERNEL_FASTEST = Q6_KERNEL_SELECTED;
            Q6_KERNEL_REASON = q6SelectionReason;
            Q6_STABILITY_RAN = false;
            Q6_STABILITY_CHALLENGER_WINS = 0;
            Q6_STABILITY_TOTAL_PAIRS = 0;
            Q6_STABILITY_MEDIAN_RATIO = Double.NaN;
            Q6_STABILITY_MAD_FRACTION = Double.NaN;
            Q6_STABILITY_CONFIRMATION_RAN = false;

            if (jointTournament != null) {
                bestQ6 = jointTournament.selected().q6();
                fastestQ6 = jointTournament.rawQ6Fastest();
                q6MediansMutable.putAll(jointTournament.q6Medians());
                q6NearTie = false;
                q6DeltaFraction = 0.0;
                q6SelectionReason = "JOINT_DECODE_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED_SELECTED_"
                        + jointTournament.selected().label();
                Q6_KERNEL_AB_RAN = false;
                Q6_KERNEL_SELECTED = KAIQ6_KCodec.modeName(bestQ6);
                Q6_KERNEL_FASTEST = jointTournament.q6Medians().isEmpty()
                        ? "CONFIG_DEPENDENT_USE_TOURNAMENT"
                        : KAIQ6_KCodec.modeName(fastestQ6);
                Q6_KERNEL_REASON = q6SelectionReason;
                Q6_KERNEL_DELTA_FRACTION = q6DeltaFraction;
                Q6_STABILITY_SCOPE = "SUPERSEDED_BY_JOINT_DECODE_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED";
                Q6_STABILITY_RAN = false;
            } else if (decodePlan.hasQ6K() && KAIQ6_KCodec.autoDecodeMode()
                    && KAIQ4KVectorApiKernel.moduleResolved()
                    && KAIQ6KVectorQ8OneReduceKernel.available()) {
                Q6_STABILITY_SCOPE = "FULL_DECODE_TOPOLOGY_WITH_SELECTED_Q4";
                Q6_KERNEL_AB_RAN = true;
                KAICpuParallelExecutor.setThreads(q4RepresentativeThreads);
                KAIQ6_KCodec.DecodeMode incumbent = KAIQ6_KCodec.DecodeMode.FMA4;
                KAIQ6_KCodec.DecodeMode challenger = KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED;
                KAICpuKernelPairedStability.Result paired =
                        KAICpuKernelPairedStability.compare(
                                KAIQ6_KCodec.modeName(incumbent),
                                KAIQ6_KCodec.modeName(challenger),
                                () -> KAIQ6_KCodec.setBenchmarkDecodeMode(incumbent),
                                () -> KAIQ6_KCodec.setBenchmarkDecodeMode(challenger),
                                () -> decodePlan.measure(router),
                                NEAR_TIE_FRACTION);

                Q6_KERNEL_FMA4_MS = paired.incumbentMedianMs();
                Q6_KERNEL_VECTOR_Q8_1RED_MS = paired.challengerMedianMs();
                q6MediansMutable.put(KAIQ6_KCodec.modeName(incumbent),
                        Map.of(q4RepresentativeThreads, Q6_KERNEL_FMA4_MS));
                q6MediansMutable.put(KAIQ6_KCodec.modeName(challenger),
                        Map.of(q4RepresentativeThreads, Q6_KERNEL_VECTOR_Q8_1RED_MS));
                bestQ6 = paired.challengerSelected() ? challenger : incumbent;
                fastestQ6 = paired.fastestName().equals(KAIQ6_KCodec.modeName(challenger))
                        ? challenger : incumbent;
                q6NearTie = paired.nearTie();
                q6DeltaFraction = paired.deltaFraction();
                q6SelectionReason = paired.reason() + "_FULL_DECODE_TOPOLOGY";
                Q6_KERNEL_DELTA_FRACTION = q6DeltaFraction;
                Q6_KERNEL_SELECTED = KAIQ6_KCodec.modeName(bestQ6);
                Q6_KERNEL_FASTEST = KAIQ6_KCodec.modeName(fastestQ6);
                Q6_KERNEL_REASON = q6SelectionReason;
                Q6_STABILITY_RAN = true;
                Q6_STABILITY_CHALLENGER_WINS = paired.challengerWins();
                Q6_STABILITY_TOTAL_PAIRS = paired.totalPairs();
                Q6_STABILITY_MEDIAN_RATIO = paired.medianRatio();
                Q6_STABILITY_MAD_FRACTION = paired.madFraction();
                Q6_STABILITY_CONFIRMATION_RAN = paired.confirmationRan();
            }
            KAIQ6_KCodec.selectAutotunedDecodeMode(bestQ6);
            if (!DECODE_CONFIG_TOURNAMENT_RAN) {
                DECODE_CONFIG_SELECTED = configLabelFromModeNames(
                        KAIQ4_KCodec.modeName(bestQ4), KAIQ6_KCodec.modeName(bestQ6));
                DECODE_CONFIG_SHARED_Q8 = configUsesSharedQ8(
                        KAIQ4_KCodec.modeName(bestQ4), KAIQ6_KCodec.modeName(bestQ6));
            }
            long q6TuneNanos = System.nanoTime() - q6Start;
            Map<String, Map<Integer, Double>> q6Medians = immutableVariantMedians(q6MediansMutable);

            /*
             * Stage 2: tune decode worker count for the Q4_K/Q6_K winners.
             * V6.32.0 intentionally measures a conservative 4/6/8 set and,
             * by default, keeps the smallest candidate within the near-tie
             * window of the fastest median.
             */
            long decodeStart = System.nanoTime();
            LinkedHashMap<Integer, Double> decodeMediansMutable = new LinkedHashMap<>();
            LinkedHashMap<Integer, List<Double>> decodeSamplesMutable = new LinkedHashMap<>();

            for (int candidate : candidates) {
                KAICpuParallelExecutor.setThreads(candidate);
                for (int warm = 0; warm < WARMUPS; warm++) decodePlan.measure(router);
            }
            LinkedHashMap<Integer, double[]> decodeRaw = allocateSamples(candidates, SAMPLES);
            for (int sample = 0; sample < SAMPLES; sample++) {
                for (int step = 0; step < candidates.size(); step++) {
                    int candidate = candidates.get((step + sample) % candidates.size());
                    KAICpuParallelExecutor.setThreads(candidate);
                    decodeRaw.get(candidate)[sample] =
                            decodePlan.measure(router) / 1_000_000.0;
                }
            }
            for (int candidate : candidates) {
                double[] values = decodeRaw.get(candidate);
                decodeMediansMutable.put(candidate, median(values));
                decodeSamplesMutable.put(candidate, immutableSamples(values));
            }
            Map<Integer, Double> decodeMedians = immutableLinked(decodeMediansMutable);
            Map<Integer, List<Double>> decodeSamples =
                    immutableNestedSamples(decodeSamplesMutable);
            int fastestDecodeThreads = fastestCandidate(decodeMedians);
            boolean decodeNearTie = hasNearTie(decodeMedians, NEAR_TIE_FRACTION);

            int decodeIncumbentThreads = CONSERVATIVE_THREAD_POLICY
                    ? lowestNearBestCandidate(decodeMedians, NEAR_TIE_FRACTION)
                    : decodeIncumbentThreads(available, decodeMedians);
            int decodeChallengerThreads = fastestDecodeThreads;
            double decodeInitialDeltaFraction = challengerAdvantageFraction(
                    decodeMedians, decodeIncumbentThreads, decodeChallengerThreads);

            boolean decodeConfirmationRan = false;
            LinkedHashMap<Integer, Double> decodeConfirmationMediansMutable =
                    new LinkedHashMap<>();
            LinkedHashMap<Integer, List<Double>> decodeConfirmationSamplesMutable =
                    new LinkedHashMap<>();
            double decodeConfirmationDeltaFraction = 0.0;
            int bestDecodeThreads = decodeIncumbentThreads;
            String decodeSelectionReason;

            if (CONSERVATIVE_THREAD_POLICY) {
                bestDecodeThreads = decodeIncumbentThreads;
                decodeSelectionReason = decodeChallengerThreads == decodeIncumbentThreads
                        ? "CONSERVATIVE_LOWEST_IS_FASTEST"
                        : "CONSERVATIVE_LOWEST_WITHIN_NEAR_TIE";
            } else if (decodeChallengerThreads == decodeIncumbentThreads) {
                decodeSelectionReason = "INCUMBENT_FASTEST";
            } else if (!(decodeInitialDeltaFraction >= DECODE_CONFIRM_TRIGGER_FRACTION)) {
                decodeSelectionReason = "CHALLENGER_BELOW_CONFIRM_TRIGGER";
            } else {
                decodeConfirmationRan = true;
                int[] confirmationCandidates = {
                        decodeIncumbentThreads, decodeChallengerThreads
                };

                for (int candidate : confirmationCandidates) {
                    KAICpuParallelExecutor.setThreads(candidate);
                    for (int warm = 0; warm < DECODE_CONFIRM_WARMUPS; warm++) {
                        decodePlan.measure(router);
                    }
                }

                LinkedHashMap<Integer, double[]> confirmRaw = new LinkedHashMap<>();
                confirmRaw.put(decodeIncumbentThreads, new double[DECODE_CONFIRM_SAMPLES]);
                confirmRaw.put(decodeChallengerThreads, new double[DECODE_CONFIRM_SAMPLES]);

                for (int sample = 0; sample < DECODE_CONFIRM_SAMPLES; sample++) {
                    for (int step = 0; step < confirmationCandidates.length; step++) {
                        int candidate = confirmationCandidates[(step + sample)
                                % confirmationCandidates.length];
                        KAICpuParallelExecutor.setThreads(candidate);
                        confirmRaw.get(candidate)[sample] =
                                decodePlan.measure(router) / 1_000_000.0;
                    }
                }

                for (int candidate : confirmationCandidates) {
                    double[] values = confirmRaw.get(candidate);
                    decodeConfirmationMediansMutable.put(candidate, median(values));
                    decodeConfirmationSamplesMutable.put(candidate, immutableSamples(values));
                }

                decodeConfirmationDeltaFraction = challengerAdvantageFraction(
                        decodeConfirmationMediansMutable,
                        decodeIncumbentThreads,
                        decodeChallengerThreads);

                int confirmedFastest = fastestCandidate(decodeConfirmationMediansMutable);
                if (confirmedFastest == decodeChallengerThreads
                        && decodeConfirmationDeltaFraction >= DECODE_CONFIRM_TRIGGER_FRACTION) {
                    bestDecodeThreads = decodeChallengerThreads;
                    decodeSelectionReason = decodeInitialDeltaFraction >= DECODE_REPLACEMENT_FRACTION
                            ? "CHALLENGER_CONFIRMED_REPLACEMENT"
                            : "MARGINAL_CHALLENGER_CONFIRMED_REPLACEMENT";
                } else {
                    bestDecodeThreads = decodeIncumbentThreads;
                    decodeSelectionReason = "CHALLENGER_NOT_CONFIRMED";
                }
            }

            Map<Integer, Double> decodeConfirmationMedians =
                    immutableLinked(decodeConfirmationMediansMutable);
            Map<Integer, List<Double>> decodeConfirmationSamples =
                    immutableNestedSamples(decodeConfirmationSamplesMutable);
            long decodeTuneNanos = System.nanoTime() - decodeStart;

            /*
             * Stage 3: independently tune physical batched prefill. Running this
             * last leaves the CPU in a workload closer to the phase that will
             * execute immediately after context creation.
             */
            long prefillStart = System.nanoTime();

            PREFILL_KERNEL_AB_RAN = false;
            PREFILL_KERNEL_BASE_MS = Double.NaN;
            PREFILL_KERNEL_MATMUL_MS = Double.NaN;
            PREFILL_KERNEL_VECTOR_UNPACK_MS = Double.NaN;
            PREFILL_KERNEL_HYBRID_K9_MS = Double.NaN;
            PREFILL_KERNEL_Q8_K9_MS = Double.NaN;
            PREFILL_KERNEL_FEATURE_MS = Double.NaN;
            PREFILL_KERNEL_DELTA_FRACTION = Double.NaN;
            PREFILL_KERNEL_SELECTED = KAIQ4KBatchMatmulVectorKernel.selectedMode();
            PREFILL_KERNEL_REASON = "EXPLICIT_OR_UNAVAILABLE";
            PREFILL_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
            PREFILL_CANDIDATE_WARMUP_N16_NANOS = 0L;
            PREFILL_CANDIDATE_WARMUP_VECTOR_UNPACK_NANOS = 0L;
            PREFILL_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;
            PREFILL_CANDIDATE_WARMUP_Q8_K9_NANOS = 0L;
            if (KAIQ4KVectorApiKernel.moduleResolved()
                    && KAIQ4KBatchMatmulVectorKernel.available()
                    && KAIQ4KBatchFeatureK9ReuseKernel.available()
                    && KAIQ4KBatchQ8K9OneReduceKernel.available()
                    && KAIQ4KBatchMatmulVectorKernel.autoRequested()) {
                PREFILL_KERNEL_AB_RAN = true;
                int abThreads = representativeThreads(candidates, available);
                KAICpuParallelExecutor.setThreads(abThreads);
                // V6.32.0 production tournament. FEATURE_K8 remains explicit/probe-only.
                // HYBRID_K9 keeps SIMD weights in vector form and consumes the original
                // token-major batch so the common batch-9 prompt traverses each Q4 weight
                // only once without the V52 scalar re-broadcast stage.
                KAIQ4KBatchMatmulVectorKernel.PrefillMode[] modes = {
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode.SCALAR,
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16,
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16_VECTOR_UNPACK,
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode.HYBRID_K9,
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode.Q8_K9_PACKED_1RED
                };
                // V6.32.0: symmetric candidate-specific JIT warm-up. Every
                // candidate gets the same number of real-model passes before
                // timing begins. Rotate order per pass to reduce thermal/order bias.
                for (int warm = 0; warm < PREFILL_CANDIDATE_WARMUP_PASSES; warm++) {
                    for (int step = 0; step < modes.length; step++) {
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode mode =
                                modes[(step + warm) % modes.length];
                        KAIQ4KBatchMatmulVectorKernel.setBenchmarkMode(mode);
                        long candidateWarmStart = System.nanoTime();
                        prefillPlan.measure(router);
                        long candidateWarmNanos = System.nanoTime() - candidateWarmStart;
                        switch (mode) {
                            case SCALAR -> PREFILL_CANDIDATE_WARMUP_SCALAR_NANOS += candidateWarmNanos;
                            case N16 -> PREFILL_CANDIDATE_WARMUP_N16_NANOS += candidateWarmNanos;
                            case N16_VECTOR_UNPACK -> PREFILL_CANDIDATE_WARMUP_VECTOR_UNPACK_NANOS += candidateWarmNanos;
                            case HYBRID_K9 -> PREFILL_CANDIDATE_WARMUP_HYBRID_K9_NANOS += candidateWarmNanos;
                            case Q8_K9_PACKED_1RED -> PREFILL_CANDIDATE_WARMUP_Q8_K9_NANOS += candidateWarmNanos;
                            case FEATURE_K8 -> { /* probe-only; never in production AUTO */ }
                        }
                    }
                }
                // Candidate warm-up is not a production diagnostic.
                resetPrefillKernelStats();
                double[] baseRaw = new double[SAMPLES];
                double[] matmulRaw = new double[SAMPLES];
                double[] vectorUnpackRaw = new double[SAMPLES];
                double[] hybridK9Raw = new double[SAMPLES];
                double[] q8K9Raw = new double[SAMPLES];
                for (int sample = 0; sample < SAMPLES; sample++) {
                    for (int step = 0; step < modes.length; step++) {
                        KAIQ4KBatchMatmulVectorKernel.PrefillMode mode =
                                modes[(step + sample) % modes.length];
                        KAIQ4KBatchMatmulVectorKernel.setBenchmarkMode(mode);
                        double ms = prefillPlan.measure(router) / 1_000_000.0;
                        switch (mode) {
                            case SCALAR -> baseRaw[sample] = ms;
                            case N16 -> matmulRaw[sample] = ms;
                            case N16_VECTOR_UNPACK -> vectorUnpackRaw[sample] = ms;
                            case HYBRID_K9 -> hybridK9Raw[sample] = ms;
                            case Q8_K9_PACKED_1RED -> q8K9Raw[sample] = ms;
                            case FEATURE_K8 -> { /* probe-only; never in production AUTO */ }
                        }
                    }
                }
                PREFILL_KERNEL_BASE_MS = median(baseRaw);
                PREFILL_KERNEL_MATMUL_MS = median(matmulRaw);
                PREFILL_KERNEL_VECTOR_UNPACK_MS = median(vectorUnpackRaw);
                PREFILL_KERNEL_HYBRID_K9_MS = median(hybridK9Raw);
                PREFILL_KERNEL_Q8_K9_MS = median(q8K9Raw);
                PREFILL_KERNEL_FEATURE_MS = Double.NaN;

                // Preserve the certified V52/V54 incumbent policy first. The V56
                // hybrid must beat that selected incumbent by the same near-tie margin
                // before it can enter production. This prevents a new experimental
                // topology from winning on measurement noise alone.
                double bestBaseN16 = Math.min(PREFILL_KERNEL_BASE_MS, PREFILL_KERNEL_MATMUL_MS);
                KAIQ4KBatchMatmulVectorKernel.PrefillMode baseN16Mode =
                        PREFILL_KERNEL_MATMUL_MS < PREFILL_KERNEL_BASE_MS
                                ? KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16
                                : KAIQ4KBatchMatmulVectorKernel.PrefillMode.SCALAR;
                double vectorAdvantage = bestBaseN16 > 0.0
                        ? Math.max(0.0, (bestBaseN16 - PREFILL_KERNEL_VECTOR_UNPACK_MS) / bestBaseN16)
                        : 0.0;

                KAIQ4KBatchMatmulVectorKernel.PrefillMode legacyMode;
                double legacyMs;
                String legacyReason;
                if (PREFILL_KERNEL_VECTOR_UNPACK_MS < bestBaseN16
                        && vectorAdvantage >= NEAR_TIE_FRACTION) {
                    legacyMode = KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16_VECTOR_UNPACK;
                    legacyMs = PREFILL_KERNEL_VECTOR_UNPACK_MS;
                    legacyReason = "N16_VECTOR_UNPACK_FASTEST_OUTSIDE_NEAR_TIE";
                } else {
                    double incumbentGap = relativeGapFraction(PREFILL_KERNEL_BASE_MS, PREFILL_KERNEL_MATMUL_MS);
                    boolean incumbentNearTie = Double.isFinite(incumbentGap)
                            && incumbentGap < NEAR_TIE_FRACTION;
                    legacyMode = incumbentNearTie
                            ? KAIQ4KBatchMatmulVectorKernel.PrefillMode.SCALAR
                            : baseN16Mode;
                    legacyMs = legacyMode == KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16
                            ? PREFILL_KERNEL_MATMUL_MS : PREFILL_KERNEL_BASE_MS;
                    legacyReason = incumbentNearTie
                            ? "SCALAR_N16_NEAR_TIE_PREFER_SCALAR_STABILITY"
                            : (baseN16Mode == KAIQ4KBatchMatmulVectorKernel.PrefillMode.N16
                                    ? "N16_INCUMBENT_VECTOR_UNPACK_NOT_CLEAR_WIN"
                                    : "SCALAR_INCUMBENT_VECTOR_UNPACK_NOT_CLEAR_WIN");
                }

                double hybridAdvantage = legacyMs > 0.0
                        ? Math.max(0.0, (legacyMs - PREFILL_KERNEL_HYBRID_K9_MS) / legacyMs)
                        : 0.0;
                KAIQ4KBatchMatmulVectorKernel.PrefillMode v56Mode;
                double v56Ms;
                String v56Reason;
                if (PREFILL_KERNEL_HYBRID_K9_MS < legacyMs
                        && hybridAdvantage >= NEAR_TIE_FRACTION) {
                    v56Mode = KAIQ4KBatchMatmulVectorKernel.PrefillMode.HYBRID_K9;
                    v56Ms = PREFILL_KERNEL_HYBRID_K9_MS;
                    v56Reason = "HYBRID_K9_WEIGHT_VECTOR_REUSE_FASTEST_OUTSIDE_NEAR_TIE";
                } else {
                    v56Mode = legacyMode;
                    v56Ms = legacyMs;
                    v56Reason = legacyReason + "_HYBRID_K9_NOT_CLEAR_WIN";
                }

                // V6.32.0 is a challenger to the already-certified V56 policy.
                // It must beat the selected incumbent by the same 3% near-tie margin.
                double q8Advantage = v56Ms > 0.0
                        ? Math.max(0.0, (v56Ms - PREFILL_KERNEL_Q8_K9_MS) / v56Ms)
                        : 0.0;
                KAIQ4KBatchMatmulVectorKernel.PrefillMode selectedMode;
                double selectedMs;
                if (PREFILL_KERNEL_Q8_K9_MS < v56Ms
                        && q8Advantage >= NEAR_TIE_FRACTION) {
                    selectedMode = KAIQ4KBatchMatmulVectorKernel.PrefillMode.Q8_K9_PACKED_1RED;
                    selectedMs = PREFILL_KERNEL_Q8_K9_MS;
                    PREFILL_KERNEL_REASON = "Q8_K_BATCH9_PACKED_1RED_FASTEST_OUTSIDE_NEAR_TIE";
                } else {
                    selectedMode = v56Mode;
                    selectedMs = v56Ms;
                    PREFILL_KERNEL_REASON = v56Reason + "_Q8_K9_NOT_CLEAR_WIN";
                }
                KAIQ4KBatchMatmulVectorKernel.selectAutotunedMode(selectedMode);
                PREFILL_KERNEL_SELECTED = KAIQ4KBatchMatmulVectorKernel.selectedMode();
                PREFILL_KERNEL_DELTA_FRACTION = relativeGapFraction(
                        PREFILL_KERNEL_BASE_MS, selectedMs);
            } else {
                KAIQ4KBatchMatmulVectorKernel.setBenchmarkMode(null);
            }

            // V6.32.0: tune Q6_K prefill independently after the Q4 winner is fixed.
            // The isolated measurement includes only real Q6_K layer projections,
            // topology-scaled across the decoder, so a Q6 gain is not diluted by Q4.
            PREFILL_Q6_KERNEL_AB_RAN = false;
            PREFILL_Q6_KERNEL_SCALAR_MS = Double.NaN;
            PREFILL_Q6_KERNEL_HYBRID_K9_MS = Double.NaN;
            PREFILL_Q6_KERNEL_DELTA_FRACTION = Double.NaN;
            PREFILL_Q6_KERNEL_SELECTED = KAIQ6KBatchFeatureK9ReuseKernel.selectedMode();
            PREFILL_Q6_KERNEL_REASON = "EXPLICIT_OR_UNAVAILABLE";
            PREFILL_Q6_CANDIDATE_WARMUP_SCALAR_NANOS = 0L;
            PREFILL_Q6_CANDIDATE_WARMUP_HYBRID_K9_NANOS = 0L;
            if (prefillPlan.hasQ6()
                    && KAIQ6KBatchFeatureK9ReuseKernel.available()
                    && KAIQ6KBatchFeatureK9ReuseKernel.autoRequested()) {
                PREFILL_Q6_KERNEL_AB_RAN = true;
                int q6Threads = representativeThreads(candidates, available);
                KAICpuParallelExecutor.setThreads(q6Threads);
                KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode[] q6Modes = {
                        KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.SCALAR,
                        KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.HYBRID_K9
                };
                for (int warm = 0; warm < PREFILL_CANDIDATE_WARMUP_PASSES; warm++) {
                    for (int step = 0; step < q6Modes.length; step++) {
                        KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode mode =
                                q6Modes[(step + warm) % q6Modes.length];
                        KAIQ6KBatchFeatureK9ReuseKernel.setBenchmarkMode(mode);
                        long ws = System.nanoTime();
                        prefillPlan.measureQ6Only(router);
                        long wn = System.nanoTime() - ws;
                        if (mode == KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.SCALAR)
                            PREFILL_Q6_CANDIDATE_WARMUP_SCALAR_NANOS += wn;
                        else PREFILL_Q6_CANDIDATE_WARMUP_HYBRID_K9_NANOS += wn;
                    }
                }
                resetPrefillKernelStats();
                double[] scalarRaw = new double[SAMPLES];
                double[] hybridRaw = new double[SAMPLES];
                for (int sample = 0; sample < SAMPLES; sample++) {
                    for (int step = 0; step < q6Modes.length; step++) {
                        KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode mode =
                                q6Modes[(step + sample) % q6Modes.length];
                        KAIQ6KBatchFeatureK9ReuseKernel.setBenchmarkMode(mode);
                        double ms = prefillPlan.measureQ6Only(router) / 1_000_000.0;
                        if (mode == KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.SCALAR) scalarRaw[sample] = ms;
                        else hybridRaw[sample] = ms;
                    }
                }
                PREFILL_Q6_KERNEL_SCALAR_MS = median(scalarRaw);
                PREFILL_Q6_KERNEL_HYBRID_K9_MS = median(hybridRaw);
                double q6Adv = PREFILL_Q6_KERNEL_SCALAR_MS > 0.0
                        ? Math.max(0.0, (PREFILL_Q6_KERNEL_SCALAR_MS - PREFILL_Q6_KERNEL_HYBRID_K9_MS)
                                / PREFILL_Q6_KERNEL_SCALAR_MS)
                        : 0.0;
                KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode q6Selected;
                if (PREFILL_Q6_KERNEL_HYBRID_K9_MS < PREFILL_Q6_KERNEL_SCALAR_MS
                        && q6Adv >= NEAR_TIE_FRACTION) {
                    q6Selected = KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.HYBRID_K9;
                    PREFILL_Q6_KERNEL_REASON = "Q6_HYBRID_K9_WEIGHT_VECTOR_REUSE_FASTEST_OUTSIDE_NEAR_TIE";
                } else {
                    q6Selected = KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.SCALAR;
                    PREFILL_Q6_KERNEL_REASON = PREFILL_Q6_KERNEL_HYBRID_K9_MS < PREFILL_Q6_KERNEL_SCALAR_MS
                            ? "Q6_HYBRID_K9_NEAR_TIE_PREFER_SCALAR_STABILITY"
                            : "Q6_SCALAR_FASTEST";
                }
                KAIQ6KBatchFeatureK9ReuseKernel.selectAutotunedMode(q6Selected);
                PREFILL_Q6_KERNEL_SELECTED = KAIQ6KBatchFeatureK9ReuseKernel.selectedMode();
                double q6SelectedMs = q6Selected == KAIQ6KBatchFeatureK9ReuseKernel.PrefillMode.HYBRID_K9
                        ? PREFILL_Q6_KERNEL_HYBRID_K9_MS : PREFILL_Q6_KERNEL_SCALAR_MS;
                PREFILL_Q6_KERNEL_DELTA_FRACTION = relativeGapFraction(
                        PREFILL_Q6_KERNEL_SCALAR_MS, q6SelectedMs);
            } else {
                KAIQ6KBatchFeatureK9ReuseKernel.setBenchmarkMode(null);
            }

            LinkedHashMap<Integer, Double> prefillMediansMutable = new LinkedHashMap<>();
            LinkedHashMap<Integer, List<Double>> prefillSamplesMutable = new LinkedHashMap<>();

            for (int candidate : candidates) {
                KAICpuParallelExecutor.setThreads(candidate);
                for (int warm = 0; warm < WARMUPS; warm++) prefillPlan.measure(router);
            }
            LinkedHashMap<Integer, double[]> prefillRaw = allocateSamples(candidates, SAMPLES);
            for (int sample = 0; sample < SAMPLES; sample++) {
                for (int step = 0; step < candidates.size(); step++) {
                    int candidate = candidates.get((step + sample) % candidates.size());
                    KAICpuParallelExecutor.setThreads(candidate);
                    prefillRaw.get(candidate)[sample] =
                            prefillPlan.measure(router) / 1_000_000.0;
                }
            }
            for (int candidate : candidates) {
                double[] values = prefillRaw.get(candidate);
                prefillMediansMutable.put(candidate, median(values));
                prefillSamplesMutable.put(candidate, immutableSamples(values));
            }
            Map<Integer, Double> prefillMedians = immutableLinked(prefillMediansMutable);
            Map<Integer, List<Double>> prefillSamples =
                    immutableNestedSamples(prefillSamplesMutable);
            int fastestPrefillThreads = fastestCandidate(prefillMedians);
            boolean prefillNearTie = hasNearTie(prefillMedians, NEAR_TIE_FRACTION);
            int bestPrefillThreads = CONSERVATIVE_THREAD_POLICY
                    ? lowestNearBestCandidate(prefillMedians, NEAR_TIE_FRACTION)
                    : selectPrefillCandidate(
                            prefillMedians, available, NEAR_TIE_FRACTION);
            long prefillTuneNanos = System.nanoTime() - prefillStart;
            KAIQ4KBatchMatmulVectorKernel.setBenchmarkEnabled(null);
            KAIQ6KBatchFeatureK9ReuseKernel.setBenchmarkEnabled(null);
            // Keep production counters clean: isolated A/B diagnostics above
            // retain tuning results while kernel counters start at real prefill.
            if (KAIQ4KVectorApiKernel.moduleResolved()) {
                resetPrefillKernelStats();
            }

            Map<String, Map<Integer, Double>> frozenQ4Medians =
                    immutableVariantMedians(q4Medians);
            Map<String, Map<Integer, List<Double>>> frozenQ4Samples =
                    immutableVariantSamples(q4Samples);

            KAICpuParallelExecutor.setThreads(bestPrefillThreads);
            long tuneNanos = System.nanoTime() - tuneStart;
            Result result = new Result(
                    true,
                    bestDecodeThreads,
                    fastestDecodeThreads,
                    available,
                    MODE,
                    decodePlan.label(),
                    null,
                    decodePlan.layerCount(),
                    decodePlan.projectionsPerToken(),
                    decodeMedians,
                    KAIQ4_KCodec.requestedDecodeMode(),
                    KAIQ4_KCodec.modeName(bestQ4),
                    frozenQ4Medians,
                    "JOINT_Q4_Q6_CONFIG_INTERLEAVED_RANK_TOP2_PAIRED_SHARED_Q8_PREFILL_KERNEL_AB_DECODE_INCUMBENT_CONFIRM",
                    "MEASURED",
                    bestPrefillThreads,
                    bestDecodeThreads,
                    prefillMedians,
                    prefillSamples,
                    decodeSamples,
                    frozenQ4Samples,
                    SAMPLES,
                    WARMUPS,
                    PREFILL_BATCH_TOKENS,
                    tuneNanos,
                    q4RepresentativeThreads,
                    prefillNearTie,
                    decodeNearTie,
                    NEAR_TIE_FRACTION,
                    q4TuneNanos,
                    decodeTuneNanos,
                    prefillTuneNanos,
                    fastestPrefillThreads,
                    KAIQ4_KCodec.modeName(q4Selection.fastest()),
                    q4Selection.nearTie(),
                    q4Selection.deltaFraction(),
                    q4Selection.reason(),
                    KAIQ6_KCodec.requestedDecodeMode(),
                    KAIQ6_KCodec.modeName(bestQ6),
                    q6Medians,
                    q6TuneNanos,
                    KAIQ6_KCodec.modeName(fastestQ6),
                    q6NearTie,
                    q6DeltaFraction,
                    q6SelectionReason,
                    decodeIncumbentThreads,
                    decodeChallengerThreads,
                    decodeInitialDeltaFraction,
                    decodeConfirmationRan,
                    decodeConfirmationMedians,
                    decodeConfirmationSamples,
                    decodeConfirmationDeltaFraction,
                    DECODE_REPLACEMENT_FRACTION,
                    decodeSelectionReason);
            CACHE.put(weights, result);
            LAST = result;

            if (model != null && KAICpuAutotuneProfileStore.enabled()) {
                try {
                    KAICpuAutotuneProfileStore.Snapshot snapshot =
                            KAICpuAutotuneProfileStore.snapshotFromResult(model, result);
                    KAICpuAutotuneProfileStore.SaveResult save =
                            KAICpuAutotuneProfileStore.save(model, snapshot);
                    PROFILE_SAVE_STATUS = save.status();
                    PROFILE_SAVE_MS = save.saveMillis();
                    PROFILE_FINGERPRINT = snapshot.fingerprint();
                    PROFILE_PATH = save.path() == null ? PROFILE_PATH : save.path().toString();
                    String priorProfileStatus = PROFILE_STATUS;
                    if ("BYPASSED_EXPLICIT_FRESH_BUTTON".equals(priorProfileStatus)) {
                        PROFILE_STATUS = "MEASURED_FRESH_AND_" + save.status();
                    } else if ("MISS".equals(priorProfileStatus) || priorProfileStatus.startsWith("BYPASSED_")
                            || "NOT_CHECKED".equals(priorProfileStatus)) {
                        PROFILE_STATUS = "MEASURED_AND_" + save.status();
                    } else if (!"DISABLED".equals(priorProfileStatus)) {
                        PROFILE_STATUS = "MEASURED_AFTER_" + priorProfileStatus + "_AND_" + save.status();
                    }
                } catch (RuntimeException profileFailure) {
                    PROFILE_SAVE_STATUS = "WRITE_ERROR";
                    PROFILE_STATUS = "MEASURED_PROFILE_WRITE_ERROR";
                }
            }
            return result;
        } catch (RuntimeException | Error failure) {
            KAICpuParallelExecutor.setThreads(originalThreads);
            KAIQ4_KCodec.setBenchmarkDecodeMode(originalQ4);
            KAIQ6_KCodec.setBenchmarkDecodeMode(originalQ6);
            KAIQ4KBatchMatmulVectorKernel.setBenchmarkEnabled(null);
            KAIQ6KBatchFeatureK9ReuseKernel.setBenchmarkEnabled(null);
            throw failure;
        }
    }

    /**
     * V6.32.0 persistent-profile warm-up. Prefill retains the V6.32.0
     * micro-trigger + adaptive validation. Decode now receives both a bounded
     * real-tensor seed and representative grouped-dispatch passes using the
     * selected production kernels. The representative phase stops only after
     * wall time stabilizes, compiler activity is quiet enough and (when the
     * public ThreadMXBean counter is available) allocation pressure has fallen
     * below a generous ceiling. This deliberately changes execution warm-up
     * only; persisted kernel/thread selection remains V6.32.0-P1 compatible.
     */
    private static void runPersistentProfileHitWarmup(
            KAILlamaForwardWeights weights,
            KAITensorExecutionRouter router,
            Result result) {
        resetProfileHitWarmupDiagnostics();
        if (!PROFILE_HIT_WARMUP_ENABLED) {
            PROFILE_HIT_WARMUP_REASON = "DISABLED";
            PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "DISABLED";
            PROFILE_HIT_WARMUP_DECODE_STOP_REASON = "DISABLED";
            resetPrefillKernelStats();
            return;
        }
        if (PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES <= 0
                && PROFILE_HIT_DECODE_MICRO_PASSES <= 0
                && !PROFILE_HIT_DECODE_STABILIZE_ENABLED) {
            PROFILE_HIT_WARMUP_REASON = "NO_PASSES";
            PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "NO_PASSES";
            PROFILE_HIT_WARMUP_DECODE_STOP_REASON = "NO_PASSES";
            resetPrefillKernelStats();
            return;
        }

        long totalStart = System.nanoTime();
        try {
            applyQ4ModeName(result.q4SelectedMode());
            applyQ6ModeName(result.q6SelectedMode());
            // V6.32.0: inspect the physical modes after production promotion.
            // V6.32.0 persisted Q6_F32_ROW but physically executed V6213_RECOVERY;
            // looking only at the persisted name skipped the recovery warm-up.
            KAIQ4_KCodec.DecodeMode activeQ4Mode = KAIQ4_KCodec.activeDecodeMode();
            KAIQ6_KCodec.DecodeMode activeQ6Mode = KAIQ6_KCodec.activeDecodeMode();
            boolean q6HistoricalRecovery = activeQ6Mode
                    == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY;
            boolean preserveBestHistoryC2 = PROFILE_HIT_BEST_HISTORY_C2_PRESERVE
                    && activeQ4Mode == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                    && (activeQ6Mode == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW
                        || activeQ6Mode == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);
            int effectiveDecodeMicroPasses = preserveBestHistoryC2
                    ? PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_PASSES
                    : PROFILE_HIT_DECODE_MICRO_PASSES;
            boolean runBestHistoryFullDecode = preserveBestHistoryC2
                    && PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ENABLED;
            int effectiveDecodeMicroRows = preserveBestHistoryC2
                    ? PROFILE_HIT_BEST_HISTORY_DECODE_MICRO_ROWS
                    : PROFILE_HIT_DECODE_MICRO_ROWS;

            // Prefill first. V6.32.0 deliberately leaves representative decode
            // stabilization as the final synthetic phase so Q4/Q6 C2 code is
            // fully prepared before the real prompt eventually reaches decode.
            if (PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES > 0) {
                KAICpuParallelExecutor.setThreads(result.prefillThreads());
                PrefillBenchmarkPlan prefillPlan = PrefillBenchmarkPlan.create(
                        weights, Math.max(2, result.prefillBatchTokens()));

                long microStart = System.nanoTime();
                prefillPlan.microWarmup(
                        PROFILE_HIT_PREFILL_MICRO_ROWS,
                        PROFILE_HIT_PREFILL_MICRO_REPETITIONS);
                PROFILE_HIT_WARMUP_PREFILL_MICRO_NANOS = System.nanoTime() - microStart;
                PROFILE_HIT_WARMUP_PREFILL_MICRO_EXECUTED =
                        PROFILE_HIT_PREFILL_MICRO_REPETITIONS;

                ArrayList<Double> passMillis = new ArrayList<>(
                        PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES);
                long start = System.nanoTime();
                double previousMs = Double.NaN;
                int stableTransitions = 0;
                for (int i = 0; i < PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES; i++) {
                    long passStart = System.nanoTime();
                    prefillPlan.measure(router);
                    double passMs = (System.nanoTime() - passStart) / 1_000_000.0;
                    passMillis.add(passMs);
                    PROFILE_HIT_WARMUP_PREFILL_EXECUTED++;

                    if (Double.isFinite(previousMs)) {
                        PROFILE_HIT_WARMUP_PREFILL_LAST_DELTA_FRACTION =
                                warmupDeltaFraction(previousMs, passMs);
                        if (PROFILE_HIT_WARMUP_PREFILL_LAST_DELTA_FRACTION
                                <= PROFILE_HIT_PREFILL_WARMUP_STABLE_FRACTION) {
                            stableTransitions++;
                        } else {
                            stableTransitions = 0;
                        }
                    }
                    previousMs = passMs;

                    if (PROFILE_HIT_WARMUP_PREFILL_EXECUTED
                                >= PROFILE_HIT_PREFILL_WARMUP_MIN_PASSES
                            && stableTransitions
                                >= PROFILE_HIT_PREFILL_WARMUP_STABLE_PASSES) {
                        PROFILE_HIT_WARMUP_PREFILL_STOP_REASON =
                                "STABLE_AFTER_MICRO_JIT";
                        break;
                    }
                }
                PROFILE_HIT_WARMUP_PREFILL_NANOS = System.nanoTime() - start;
                PROFILE_HIT_WARMUP_PREFILL_SAMPLES_MS = passMillis.toString();
                if ("NOT_RUN".equals(PROFILE_HIT_WARMUP_PREFILL_STOP_REASON)) {
                    PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "MAX_PASSES_AFTER_MICRO_JIT";
                }
            } else {
                PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "PREFILL_DISABLED";
            }

            // Decode seed + representative stabilization. measure(router) uses
            // the same QKV3 / attention output / gate-up2 / down / output path
            // as the real-model tournament, across physical sampled layers.
            if (effectiveDecodeMicroPasses > 0
                    || runBestHistoryFullDecode
                    || (PROFILE_HIT_DECODE_STABILIZE_ENABLED && !preserveBestHistoryC2)
                    || q6HistoricalRecovery) {
                KAICpuParallelExecutor.setThreads(result.decodeThreads());
                boolean sampledDecodePlanNeeded = effectiveDecodeMicroPasses > 0
                        || (PROFILE_HIT_DECODE_STABILIZE_ENABLED && !preserveBestHistoryC2)
                        || q6HistoricalRecovery;
                DecodeBenchmarkPlan decodePlan = sampledDecodePlanNeeded
                        ? DecodeBenchmarkPlan.create(weights) : null;

                if (effectiveDecodeMicroPasses > 0) {
                    long microStart = System.nanoTime();
                    for (int i = 0; i < effectiveDecodeMicroPasses; i++) {
                        if (q6HistoricalRecovery) {
                            decodePlan.microWarmupQ4(effectiveDecodeMicroRows);
                        } else {
                            decodePlan.microWarmup(effectiveDecodeMicroRows);
                        }
                        PROFILE_HIT_WARMUP_DECODE_EXECUTED++;
                    }
                    PROFILE_HIT_WARMUP_DECODE_MICRO_NANOS =
                            System.nanoTime() - microStart;
                }

                // V6.32.0: stabilize the two already-proven kernels before
                // paying for the grouped full-topology pass.  The allocation
                // gate is the actual evidence that C2 scalar replacement is
                // effective; timing alone was not deterministic across JVM runs.
                if (preserveBestHistoryC2 && PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED) {
                    if (decodePlan == null) decodePlan = DecodeBenchmarkPlan.create(weights);
                    TargetedC2Result q4Target = stabilizeTargetedBestHistoryKernel(
                            decodePlan, router, true, "PRE_FULL");
                    applyTargetedC2Result(q4Target, true);
                    TargetedC2Result q6Target = stabilizeTargetedBestHistoryKernel(
                            decodePlan, router, false, "PRE_FULL");
                    applyTargetedC2Result(q6Target, false);
                    PROFILE_HIT_WARMUP_TARGETED_C2_RAN = q4Target.ran() || q6Target.ran();
                }

                if (runBestHistoryFullDecode) {
                    DecodeBenchmarkPlan fullDecodePlan = DecodeBenchmarkPlan.createFullTopology(weights);
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_LAYERS = fullDecodePlan.physicalLayerCount();
                    // V6.32.0: this is the first decode JIT training shape for the
                    // proven pair. Keep the allocation categories isolated so the
                    // regular Q6 identity can be judged from this real topology.
                    KAICpuAllocationDiagnostics.resetDecode();
                    long compilerBefore = profileWarmupCompilerMillis();
                    long allocatedBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
                    long fullStart = System.nanoTime();
                    fullDecodePlan.measure(router);
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_NANOS = System.nanoTime() - fullStart;
                    long compilerAfter = awaitCompilerQuiescence();
                    long allocatedAfter = KAICpuAllocationDiagnostics.markTrackedThreads();
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_COMPILATION_DELTA_MS =
                            compilerBefore >= 0L && compilerAfter >= compilerBefore
                                    ? compilerAfter - compilerBefore : -1L;
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES =
                            allocatedBefore >= 0L && allocatedAfter >= allocatedBefore
                                    ? allocatedAfter - allocatedBefore : -1L;
                    PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES =
                            PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES;
                    PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS =
                            PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_COMPILATION_DELTA_MS;
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_RAN = true;
                    boolean allocationHigh = PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES >= 0L
                            && PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES
                                    > PROFILE_HIT_BEST_HISTORY_FULL_DECODE_ALLOCATION_CEILING_BYTES;
                    PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_STATUS = allocationHigh
                            ? "ALLOCATION_HIGH_SINGLE_PASS_NO_REPEAT"
                            : "COMPLETED_SINGLE_PASS_OUTPUT_DISCARDED";

                    long fullQ4Rows = KAICpuAllocationDiagnostics.q4Rows();
                    long fullQ6Rows = KAICpuAllocationDiagnostics.q6Rows();
                    long fullQ4Bytes = KAICpuAllocationDiagnostics.q4AllocatedBytes();
                    long fullQ6Bytes = KAICpuAllocationDiagnostics.q6AllocatedBytes();
                    PROFILE_HIT_WARMUP_FULL_Q4_BYTES_PER_ROW = allocationBytesPerRow(fullQ4Bytes, fullQ4Rows);
                    PROFILE_HIT_WARMUP_FULL_Q6_BYTES_PER_ROW = allocationBytesPerRow(fullQ6Bytes, fullQ6Rows);

                    // V6.32.0: never micro-train Q4. Only when the regular Q6
                    // identity is demonstrably bad after the real topology do we
                    // give the isolated V6.32.0 identity an independent physical
                    // Q6-only warm + verification attempt.
                    if (preserveBestHistoryC2
                            && PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED
                            && activeQ6Mode == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW
                            && fullDecodePlan.hasQ6K()) {
                        PhysicalQ6FailoverResult failover = physicalQ6FailoverAfterFullTopology(
                                fullDecodePlan, router, PROFILE_HIT_WARMUP_FULL_Q6_BYTES_PER_ROW);
                        applyPhysicalQ6FailoverResult(failover);
                    } else if (preserveBestHistoryC2) {
                        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_SELECTED_MODE =
                                KAIQ6_KCodec.modeName(KAIQ6_KCodec.activeDecodeMode());
                        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS =
                                PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED
                                    ? "NOT_ELIGIBLE_KEEP_ACTIVE" : "DISABLED_KEEP_ACTIVE";
                    }

                    // V6.32.0 legacy diagnostic only. Disabled by default in
                    // V6.32.0 so it cannot pre-train the production hot path.
                    if (preserveBestHistoryC2 && PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED) {
                        if (decodePlan == null) decodePlan = DecodeBenchmarkPlan.create(weights);
                        TargetedC2Result q4Post = stabilizeTargetedBestHistoryKernel(
                                decodePlan, router, true, "POST_FULL");
                        applyTargetedC2Result(q4Post, true);
                        TargetedC2Result q6Post = stabilizeTargetedBestHistoryKernel(
                                decodePlan, router, false, "POST_FULL");
                        applyTargetedC2Result(q6Post, false);
                        PROFILE_HIT_WARMUP_TARGETED_C2_RAN = true;
                    }
                }

                if (PROFILE_HIT_DECODE_STABILIZE_ENABLED && !preserveBestHistoryC2) {
                    ArrayList<Double> samplesMs = new ArrayList<>(
                            PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES);
                    ArrayList<Long> compilationDeltaMs = new ArrayList<>(
                            PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES);
                    ArrayList<Long> allocatedBytes = new ArrayList<>(
                            PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES);
                    double previousMs = Double.NaN;
                    int stableTransitions = 0;
                    long stabilizeStart = System.nanoTime();

                    for (int i = 0; i < PROFILE_HIT_DECODE_STABILIZE_MAX_PASSES; i++) {
                        long compilerBefore = profileWarmupCompilerMillis();
                        long allocatedBefore = KAICpuAllocationDiagnostics.markTrackedThreads();
                        long passStart = System.nanoTime();
                        if (q6HistoricalRecovery) {
                            decodePlan.measureQ4(router);
                        } else {
                            decodePlan.measure(router);
                        }
                        double passMs = (System.nanoTime() - passStart) / 1_000_000.0;
                        long compilerAfter = awaitCompilerQuiescence();
                        long allocatedAfter = KAICpuAllocationDiagnostics.markTrackedThreads();

                        long compilerDelta = compilerBefore >= 0L && compilerAfter >= compilerBefore
                                ? compilerAfter - compilerBefore : -1L;
                        long allocationDelta = allocatedBefore >= 0L && allocatedAfter >= allocatedBefore
                                ? allocatedAfter - allocatedBefore : -1L;
                        samplesMs.add(passMs);
                        compilationDeltaMs.add(compilerDelta);
                        allocatedBytes.add(allocationDelta);
                        PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED++;
                        PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS = compilerDelta;
                        PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES = allocationDelta;

                        if (Double.isFinite(previousMs)) {
                            PROFILE_HIT_WARMUP_DECODE_LAST_DELTA_FRACTION =
                                    warmupDeltaFraction(previousMs, passMs);
                            if (PROFILE_HIT_WARMUP_DECODE_LAST_DELTA_FRACTION
                                    <= PROFILE_HIT_DECODE_STABILIZE_TIME_FRACTION) {
                                stableTransitions++;
                            } else {
                                stableTransitions = 0;
                            }
                        }
                        previousMs = passMs;

                        boolean timeStable = PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED
                                        >= PROFILE_HIT_DECODE_STABILIZE_MIN_PASSES
                                && stableTransitions >= PROFILE_HIT_DECODE_STABILIZE_STABLE_PASSES;
                        boolean compilerStable = compilerDelta < 0L
                                || compilerDelta <= PROFILE_HIT_DECODE_STABILIZE_COMPILER_DELTA_MS;
                        boolean allocationStable = allocationDelta < 0L
                                || allocationDelta <= PROFILE_HIT_DECODE_STABILIZE_ALLOCATION_CEILING_BYTES;

                        if (timeStable && compilerStable && allocationStable) {
                            PROFILE_HIT_WARMUP_DECODE_STOP_REASON =
                                    "STABLE_C2_TIME_COMPILER_ALLOCATION";
                            break;
                        }
                    }
                    PROFILE_HIT_WARMUP_DECODE_STABILIZE_NANOS =
                            System.nanoTime() - stabilizeStart;
                    PROFILE_HIT_WARMUP_DECODE_SAMPLES_MS = samplesMs.toString();
                    PROFILE_HIT_WARMUP_DECODE_COMPILATION_DELTA_MS =
                            compilationDeltaMs.toString();
                    PROFILE_HIT_WARMUP_DECODE_ALLOCATED_BYTES =
                            allocatedBytes.toString();

                    if ("NOT_RUN".equals(PROFILE_HIT_WARMUP_DECODE_STOP_REASON)) {
                        boolean compilerHigh = PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS
                                > PROFILE_HIT_DECODE_STABILIZE_COMPILER_DELTA_MS;
                        boolean allocationHigh = PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES
                                > PROFILE_HIT_DECODE_STABILIZE_ALLOCATION_CEILING_BYTES;
                        PROFILE_HIT_WARMUP_DECODE_STOP_REASON = allocationHigh
                                ? "MAX_PASSES_ALLOCATION_HIGH"
                                : (compilerHigh ? "MAX_PASSES_COMPILER_ACTIVE"
                                : "MAX_PASSES_TIME_UNSTABLE");
                    }
                } else {
                    if (preserveBestHistoryC2 && PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED) {
                        boolean q4Ready = PROFILE_HIT_WARMUP_TARGETED_C2_Q4_STATUS.startsWith("READY_");
                        boolean q6Ready = PROFILE_HIT_WARMUP_TARGETED_C2_Q6_STATUS.startsWith("READY_");
                        PROFILE_HIT_WARMUP_DECODE_STOP_REASON = q4Ready && q6Ready
                                ? "TARGETED_C2_ALLOCATION_GATE_READY_AFTER_FULL_V62113_DIAGNOSTIC"
                                : "TARGETED_C2_ALLOCATION_GATE_MAX_PASSES_NOT_READY_V62113_DIAGNOSTIC";
                    } else if (preserveBestHistoryC2 && PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED) {
                        PROFILE_HIT_WARMUP_DECODE_STOP_REASON =
                                "PHYSICAL_Q6_FAILOVER_" + PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS + "_V62114";
                    } else {
                        PROFILE_HIT_WARMUP_DECODE_STOP_REASON = preserveBestHistoryC2
                                ? ("ALLOCATION_HIGH_SINGLE_PASS_NO_REPEAT".equals(
                                        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_STATUS)
                                    ? "FULL_TOPOLOGY_ALLOCATION_HIGH_NO_REPEAT_V62111"
                                    : "SINGLE_FULL_TOPOLOGY_PROVEN_BEST_HISTORY_C2_PRESERVE_V62111")
                                : "STABILIZE_DISABLED";
                    }
                }

                // Legacy V6.32.0 recovery path only.  For the protected V6.32.0
                // pair the targeted allocation-gated Q6 pass above is the final
                // warm-up; never perturb the verified C2 state with a later 1x128 seed.
                if (q6HistoricalRecovery && !preserveBestHistoryC2) {
                    applyQ6ModeName(result.q6SelectedMode());
                    long historicalStart = System.nanoTime();
                    for (int i = 0; i < Q6_V6213_RECOVERY_WARMUP_PASSES; i++) {
                        decodePlan.microWarmupQ6(Q6_V6213_RECOVERY_WARMUP_ROWS);
                        PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_PASSES++;
                    }
                    PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_NANOS =
                            System.nanoTime() - historicalStart;
                    PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_RAN = true;
                }

                PROFILE_HIT_WARMUP_DECODE_NANOS =
                        PROFILE_HIT_WARMUP_DECODE_MICRO_NANOS
                        + PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_NANOS
                        + PROFILE_HIT_WARMUP_DECODE_STABILIZE_NANOS
                        + PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_NANOS
                        + PROFILE_HIT_WARMUP_TARGETED_C2_Q4_NANOS
                        + PROFILE_HIT_WARMUP_TARGETED_C2_Q6_NANOS
                        + PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_NANOS;
            } else {
                PROFILE_HIT_WARMUP_DECODE_STOP_REASON = "DECODE_DISABLED";
            }

            PROFILE_HIT_WARMUP_RAN = PROFILE_HIT_WARMUP_PREFILL_EXECUTED > 0
                    || PROFILE_HIT_WARMUP_PREFILL_MICRO_EXECUTED > 0
                    || PROFILE_HIT_WARMUP_DECODE_EXECUTED > 0
                    || PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED > 0
                    || PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_RAN
                    || PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_RAN
                    || PROFILE_HIT_WARMUP_TARGETED_C2_RAN
                    || PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_RAN;
            PROFILE_HIT_WARMUP_REASON = PROFILE_HIT_WARMUP_RAN
                    ? (preserveBestHistoryC2
                        ? (PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ENABLED
                            ? "PERSISTENT_PROFILE_PREFILL_PLUS_V62113_TARGETED_DIAGNOSTIC_AND_PHYSICAL_Q6_FAILOVER_V62114"
                            : "PERSISTENT_PROFILE_PREFILL_PLUS_SINGLE_FULL_TOPOLOGY_AND_PHYSICAL_Q6_FAILOVER_V62114")
                        : (q6HistoricalRecovery
                            ? "BEST_OF_HISTORY_Q4_C2_STABILIZE_PLUS_Q6_V6213_1X128_RECOVERY_V6219"
                            : "PERSISTENT_PROFILE_PREFILL_ADAPTIVE_PLUS_DECODE_C2_STABILIZATION_V6215"))
                    : "NO_EXECUTION";
        } catch (RuntimeException warmupFailure) {
            PROFILE_HIT_WARMUP_REASON =
                    "FAILED_" + warmupFailure.getClass().getSimpleName();
            PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = PROFILE_HIT_WARMUP_REASON;
            PROFILE_HIT_WARMUP_DECODE_STOP_REASON = PROFILE_HIT_WARMUP_REASON;
        } finally {
            PROFILE_HIT_WARMUP_TOTAL_NANOS = System.nanoTime() - totalStart;
            resetPrefillKernelStats();
            KAILlamaWeightMatrix.resetQ4KDecodeKernelStats();
            KAILlamaWeightMatrix.resetQ6KDecodeKernelStats();
            KAICpuAllocationDiagnostics.resetDecode();
            PROFILE_HIT_WARMUP_COUNTERS_RESET = true;
            applyQ4ModeName(result.q4SelectedMode());
            applyQ6ModeName(result.q6SelectedMode());
            applyProfileHitRuntimeQ6Override();
            KAICpuParallelExecutor.setThreads(result.prefillThreads());
        }
    }

    private static double allocationBytesPerRow(long bytes, long rows) {
        return rows > 0L && bytes >= 0L ? (double) bytes / rows : Double.NaN;
    }

    private record PhysicalQ6FailoverResult(
            boolean ran, int passes, long nanos, double recoveryBytesPerRow,
            long recoveryCompilationDeltaMs, KAIQ6_KCodec.DecodeMode selectedMode,
            String status) { }

    /** V6.32.0 physical-only second compilation identity for a bad regular Q6. */
    private static PhysicalQ6FailoverResult physicalQ6FailoverAfterFullTopology(
            DecodeBenchmarkPlan fullPlan, KAITensorExecutionRouter router,
            double regularBytesPerRow) {
        KAIQ6_KCodec.DecodeMode regularMode = KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW;
        if (!KAICpuAllocationDiagnostics.available() || !Double.isFinite(regularBytesPerRow)) {
            KAIQ6_KCodec.setBenchmarkDecodeMode(regularMode);
            return new PhysicalQ6FailoverResult(false, 0, 0L, Double.NaN, -1L,
                    regularMode, "ALLOCATION_DIAGNOSTICS_UNAVAILABLE_KEEP_REGULAR");
        }
        if (regularBytesPerRow <= PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ALLOCATION_BYTES_PER_ROW) {
            KAIQ6_KCodec.setBenchmarkDecodeMode(regularMode);
            return new PhysicalQ6FailoverResult(false, 0, 0L, Double.NaN, -1L,
                    regularMode, "REGULAR_READY_KEEP_REGULAR");
        }
        if (!KAIQ6KMemorySegmentF32RowV6213Kernel.available()) {
            KAIQ6_KCodec.setBenchmarkDecodeMode(regularMode);
            return new PhysicalQ6FailoverResult(false, 0, 0L, Double.NaN, -1L,
                    regularMode, "RECOVERY_UNAVAILABLE_KEEP_REGULAR");
        }

        long totalStart = System.nanoTime();
        int passes = 0;
        try {
            KAIQ6_KCodec.setBenchmarkDecodeMode(
                    KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);

            // Physical warm pass: all real Q6 projections over all physical layers.
            KAICpuAllocationDiagnostics.resetDecode();
            fullPlan.measureQ6(router);
            passes++;
            awaitCompilerQuiescence();

            // Physical verification pass: allocation rate is measured only here.
            KAICpuAllocationDiagnostics.resetDecode();
            long compilerBefore = profileWarmupCompilerMillis();
            fullPlan.measureQ6(router);
            passes++;
            long compilerAfter = awaitCompilerQuiescence();
            long compilerDelta = compilerBefore >= 0L && compilerAfter >= compilerBefore
                    ? compilerAfter - compilerBefore : -1L;
            double recoveryBytesPerRow = allocationBytesPerRow(
                    KAICpuAllocationDiagnostics.q6AllocatedBytes(),
                    KAICpuAllocationDiagnostics.q6Rows());

            boolean recoveryReady = Double.isFinite(recoveryBytesPerRow)
                    && recoveryBytesPerRow
                        <= PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ALLOCATION_BYTES_PER_ROW;
            boolean recoveryWins = physicalQ6RecoveryWinsForProbe(
                    regularBytesPerRow, recoveryBytesPerRow);
            boolean materiallyBetter = recoveryWins && !recoveryReady;
            KAIQ6_KCodec.DecodeMode selected = recoveryWins
                    ? KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY
                    : regularMode;
            KAIQ6_KCodec.setBenchmarkDecodeMode(selected);
            String status = recoveryReady
                    ? "RECOVERY_READY_SELECTED"
                    : (materiallyBetter
                        ? "RECOVERY_BETTER_SELECTED_ABOVE_GATE"
                        : "RECOVERY_NOT_BETTER_KEEP_REGULAR");
            return new PhysicalQ6FailoverResult(true, passes, System.nanoTime() - totalStart,
                    recoveryBytesPerRow, compilerDelta, selected, status);
        } catch (RuntimeException failure) {
            KAIQ6_KCodec.setBenchmarkDecodeMode(regularMode);
            return new PhysicalQ6FailoverResult(true, passes, System.nanoTime() - totalStart,
                    Double.NaN, -1L, regularMode,
                    "RECOVERY_FAILED_" + failure.getClass().getSimpleName() + "_KEEP_REGULAR");
        } finally {
            KAICpuAllocationDiagnostics.resetDecode();
        }
    }

    private static void applyPhysicalQ6FailoverResult(PhysicalQ6FailoverResult result) {
        if (result == null) return;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_RAN = result.ran();
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_PASSES = result.passes();
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_NANOS = result.nanos();
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_BYTES_PER_ROW = result.recoveryBytesPerRow();
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_COMPILATION_DELTA_MS = result.recoveryCompilationDeltaMs();
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_SELECTED_MODE = KAIQ6_KCodec.modeName(result.selectedMode());
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS = result.status();
        PROFILE_HIT_RUNTIME_Q6_OVERRIDE = result.selectedMode()
                == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY
                    ? result.selectedMode() : null;
    }

    private static void applyProfileHitRuntimeQ6Override() {
        KAIQ6_KCodec.DecodeMode override = PROFILE_HIT_RUNTIME_Q6_OVERRIDE;
        if (override != null && KAIQ6_KCodec.autoDecodeMode()) {
            KAIQ6_KCodec.setBenchmarkDecodeMode(override);
        }
    }

    private record TargetedC2Result(
            boolean ran, int passes, long nanos, double lastBytesPerRow,
            long lastCompilationDeltaMs, String status, String samples) { }

    /** V6.32.0 allocation-gated C2 stabilization for one proven kernel. */
    private static TargetedC2Result stabilizeTargetedBestHistoryKernel(
            DecodeBenchmarkPlan plan, KAITensorExecutionRouter router,
            boolean q4, String phase) {
        if (plan == null || (q4 ? !plan.hasQ4K() : !plan.hasQ6K())) {
            return new TargetedC2Result(false, 0, 0L, Double.NaN, -1L,
                    "NOT_PRESENT", "[]");
        }

        long totalStart = System.nanoTime();
        ArrayList<String> samples = new ArrayList<>(
                PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MAX_PASSES);
        double lastBytesPerRow = Double.NaN;
        long lastCompilerDelta = -1L;
        int passes = 0;
        String status = "MAX_PASSES_NOT_READY";

        // A larger real-tensor prefix than the old 1x128 seed gives the hot
        // dotRows body enough executions to reach C2 without traversing all 28
        // physical layers. The throw-away output allocation is outside the
        // allocation-rate measurement below.
        if (q4) plan.microWarmupQ4(PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS);
        else plan.microWarmupQ6(PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS);
        awaitCompilerQuiescence();

        for (int i = 0; i < PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MAX_PASSES; i++) {
            KAICpuAllocationDiagnostics.resetDecode();
            long compilerBefore = profileWarmupCompilerMillis();
            long passStart = System.nanoTime();
            if (q4) plan.measureQ4(router);
            else plan.measureQ6(router);
            double passMs = (System.nanoTime() - passStart) / 1_000_000.0;
            long compilerAfter = awaitCompilerQuiescence();
            lastCompilerDelta = compilerBefore >= 0L && compilerAfter >= compilerBefore
                    ? compilerAfter - compilerBefore : -1L;
            long rows = q4 ? KAICpuAllocationDiagnostics.q4Rows()
                    : KAICpuAllocationDiagnostics.q6Rows();
            long bytes = q4 ? KAICpuAllocationDiagnostics.q4AllocatedBytes()
                    : KAICpuAllocationDiagnostics.q6AllocatedBytes();
            lastBytesPerRow = rows > 0L ? (double) bytes / rows : Double.NaN;
            passes++;
            samples.add(String.format(java.util.Locale.ROOT,
                    "%s#%d:%.3fms,%.6fB/row,c2=%dms",
                    phase, passes, passMs, lastBytesPerRow, lastCompilerDelta));

            boolean allocationReady = KAICpuAllocationDiagnostics.available()
                    && Double.isFinite(lastBytesPerRow)
                    && lastBytesPerRow
                        <= PROFILE_HIT_BEST_HISTORY_TARGETED_C2_ALLOCATION_BYTES_PER_ROW;
            boolean fallbackReady = !KAICpuAllocationDiagnostics.available()
                    && passes >= 2
                    && (lastCompilerDelta < 0L
                        || lastCompilerDelta <= PROFILE_HIT_DECODE_STABILIZE_COMPILER_DELTA_MS);
            if (allocationReady || fallbackReady) {
                status = allocationReady
                        ? "READY_ALLOCATION_GATE"
                        : "READY_COMPILER_FALLBACK_NO_ALLOCATION_COUNTER";
                break;
            }

            // Only the failing kernel gets another JIT trigger.
            if (q4) plan.microWarmupQ4(PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS);
            else plan.microWarmupQ6(PROFILE_HIT_BEST_HISTORY_TARGETED_C2_MICRO_ROWS);
            awaitCompilerQuiescence();
        }
        KAICpuAllocationDiagnostics.resetDecode();
        return new TargetedC2Result(true, passes, System.nanoTime() - totalStart,
                lastBytesPerRow, lastCompilerDelta, status, samples.toString());
    }

    private static void applyTargetedC2Result(TargetedC2Result result, boolean q4) {
        if (result == null || !result.ran()) return;
        if (q4) {
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_PASSES += result.passes();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_NANOS += result.nanos();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_BYTES_PER_ROW = result.lastBytesPerRow();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_COMPILATION_DELTA_MS = result.lastCompilationDeltaMs();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_STATUS = result.status();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q4_SAMPLES = appendWarmupSamples(
                    PROFILE_HIT_WARMUP_TARGETED_C2_Q4_SAMPLES, result.samples());
        } else {
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_PASSES += result.passes();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_NANOS += result.nanos();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_BYTES_PER_ROW = result.lastBytesPerRow();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_COMPILATION_DELTA_MS = result.lastCompilationDeltaMs();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_STATUS = result.status();
            PROFILE_HIT_WARMUP_TARGETED_C2_Q6_SAMPLES = appendWarmupSamples(
                    PROFILE_HIT_WARMUP_TARGETED_C2_Q6_SAMPLES, result.samples());
        }
    }

    private static String appendWarmupSamples(String existing, String addition) {
        if (addition == null || "[]".equals(addition)) return existing;
        if (existing == null || "[]".equals(existing)) return addition;
        if (existing.endsWith("]") && addition.startsWith("[")) {
            return existing.substring(0, existing.length() - 1) + ", "
                    + addition.substring(1);
        }
        return existing + ";" + addition;
    }

    private static long profileWarmupCompilerMillis() {
        try {
            if (PROFILE_HIT_COMPILER == null
                    || !PROFILE_HIT_COMPILER.isCompilationTimeMonitoringSupported()) return -1L;
            return PROFILE_HIT_COMPILER.getTotalCompilationTime();
        } catch (Throwable ignored) {
            return -1L;
        }
    }

    /**
     * Allow asynchronous compiler threads to finish work triggered by the pass.
     * This runs only between representative warm-up passes, never inside a
     * kernel or timed inference region.
     */
    private static long awaitCompilerQuiescence() {
        long previous = profileWarmupCompilerMillis();
        if (previous < 0L || PROFILE_HIT_DECODE_COMPILER_SETTLE_MAX_MS <= 0) return previous;
        int stablePolls = 0;
        int waited = 0;
        while (waited < PROFILE_HIT_DECODE_COMPILER_SETTLE_MAX_MS) {
            try {
                Thread.sleep(PROFILE_HIT_DECODE_COMPILER_SETTLE_POLL_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return profileWarmupCompilerMillis();
            }
            waited += PROFILE_HIT_DECODE_COMPILER_SETTLE_POLL_MS;
            long now = profileWarmupCompilerMillis();
            if (now < 0L) return now;
            if (now == previous) {
                if (++stablePolls >= 3) return now;
            } else {
                stablePolls = 0;
            }
            previous = now;
        }
        return profileWarmupCompilerMillis();
    }

    private static double warmupDeltaFraction(double previousMs, double currentMs) {
        if (!Double.isFinite(previousMs) || !Double.isFinite(currentMs)) {
            return Double.POSITIVE_INFINITY;
        }
        double scale = Math.max(Math.abs(previousMs), Math.abs(currentMs));
        if (scale <= 0.0) return 0.0;
        return Math.abs(currentMs - previousMs) / scale;
    }

    /** Package-private deterministic policy hook retained for V54/V55 probes. */
    static int adaptiveWarmupStopPassForProbe(
            double[] passMillis,
            int minPasses,
            int maxPasses,
            double stableFraction,
            int stablePasses) {
        int limit = Math.min(Math.max(0, maxPasses), passMillis.length);
        int min = Math.max(0, Math.min(minPasses, limit));
        int requiredStable = Math.max(1, stablePasses);
        int stableTransitions = 0;
        double previous = Double.NaN;
        for (int i = 0; i < limit; i++) {
            double current = passMillis[i];
            if (Double.isFinite(previous)) {
                double delta = warmupDeltaFraction(previous, current);
                if (delta <= Math.max(0.0, stableFraction)) stableTransitions++;
                else stableTransitions = 0;
            }
            previous = current;
            int executed = i + 1;
            if (executed >= min && stableTransitions >= requiredStable) {
                return executed;
            }
        }
        return limit;
    }

    private static void resetPrefillKernelStats() {
        KAIQ4KBatchMatmulVectorKernel.resetStats();
        KAIQ4KBatchVectorUnpackReuseKernel.resetStats();
        KAIQ4KBatchFeatureK9ReuseKernel.resetStats();
        KAIQ4KBatchQ8K9OneReduceKernel.resetStats();
        KAIQ6KBatchFeatureK9ReuseKernel.resetStats();
        KAIQ4KBatchFeatureVectorKernel.resetStats();
    }

    private static void resetProfileHitWarmupDiagnostics() {
        PROFILE_HIT_WARMUP_RAN = false;
        PROFILE_HIT_WARMUP_REASON = "NOT_RUN";
        PROFILE_HIT_WARMUP_PREFILL_STOP_REASON = "NOT_RUN";
        PROFILE_HIT_WARMUP_PREFILL_SAMPLES_MS = "[]";
        PROFILE_HIT_WARMUP_PREFILL_LAST_DELTA_FRACTION = Double.NaN;
        PROFILE_HIT_WARMUP_PREFILL_EXECUTED = 0;
        PROFILE_HIT_WARMUP_DECODE_EXECUTED = 0;
        PROFILE_HIT_WARMUP_DECODE_STABILIZE_EXECUTED = 0;
        PROFILE_HIT_WARMUP_PREFILL_MICRO_EXECUTED = 0;
        PROFILE_HIT_WARMUP_PREFILL_MICRO_NANOS = 0L;
        PROFILE_HIT_WARMUP_DECODE_MICRO_NANOS = 0L;
        PROFILE_HIT_WARMUP_DECODE_STABILIZE_NANOS = 0L;
        PROFILE_HIT_WARMUP_PREFILL_NANOS = 0L;
        PROFILE_HIT_WARMUP_DECODE_NANOS = 0L;
        PROFILE_HIT_WARMUP_DECODE_STOP_REASON = "NOT_RUN";
        PROFILE_HIT_WARMUP_DECODE_SAMPLES_MS = "[]";
        PROFILE_HIT_WARMUP_DECODE_COMPILATION_DELTA_MS = "[]";
        PROFILE_HIT_WARMUP_DECODE_ALLOCATED_BYTES = "[]";
        PROFILE_HIT_WARMUP_DECODE_LAST_DELTA_FRACTION = Double.NaN;
        PROFILE_HIT_WARMUP_DECODE_LAST_COMPILATION_DELTA_MS = -1L;
        PROFILE_HIT_WARMUP_DECODE_LAST_ALLOCATED_BYTES = -1L;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_RAN = false;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_NANOS = 0L;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_ALLOCATED_BYTES = -1L;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_COMPILATION_DELTA_MS = -1L;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_LAYERS = 0;
        PROFILE_HIT_WARMUP_BEST_HISTORY_FULL_DECODE_STATUS = "NOT_RUN";
        PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_RAN = false;
        PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_PASSES = 0;
        PROFILE_HIT_WARMUP_Q6_V6213_RECOVERY_NANOS = 0L;
        PROFILE_HIT_WARMUP_TARGETED_C2_RAN = false;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_PASSES = 0;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_PASSES = 0;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_NANOS = 0L;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_NANOS = 0L;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_BYTES_PER_ROW = Double.NaN;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_BYTES_PER_ROW = Double.NaN;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_LAST_COMPILATION_DELTA_MS = -1L;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_LAST_COMPILATION_DELTA_MS = -1L;
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_STATUS = "NOT_RUN";
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_STATUS = "NOT_RUN";
        PROFILE_HIT_WARMUP_TARGETED_C2_Q4_SAMPLES = "[]";
        PROFILE_HIT_WARMUP_TARGETED_C2_Q6_SAMPLES = "[]";
        PROFILE_HIT_WARMUP_FULL_Q4_BYTES_PER_ROW = Double.NaN;
        PROFILE_HIT_WARMUP_FULL_Q6_BYTES_PER_ROW = Double.NaN;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_RAN = false;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_PASSES = 0;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_NANOS = 0L;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_BYTES_PER_ROW = Double.NaN;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_RECOVERY_COMPILATION_DELTA_MS = -1L;
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_SELECTED_MODE = "NOT_RUN";
        PROFILE_HIT_WARMUP_PHYSICAL_Q6_FAILOVER_STATUS = "NOT_RUN";
        PROFILE_HIT_RUNTIME_Q6_OVERRIDE = null;
        PROFILE_HIT_WARMUP_TOTAL_NANOS = 0L;
        PROFILE_HIT_WARMUP_COUNTERS_RESET = false;
    }

    static boolean profileHitBestHistoryC2PreservePolicyForProbe(String q4ModeName, String q6ModeName) {
        return PROFILE_HIT_BEST_HISTORY_C2_PRESERVE
                && decodeQ4ModeName(q4ModeName) == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                && decodeQ6ModeName(q6ModeName) == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW;
    }

    /** V6.32.0 physical-mode policy probe; unlike the historical persisted-name
     * probe above, production recovery is intentionally part of the protected pair. */
    static boolean profileHitBestHistoryActiveC2PolicyForProbe(String q4ModeName, String q6ModeName) {
        KAIQ6_KCodec.DecodeMode q6 = decodeQ6ModeName(q6ModeName);
        return PROFILE_HIT_BEST_HISTORY_C2_PRESERVE
                && decodeQ4ModeName(q4ModeName) == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                && (q6 == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW
                    || q6 == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);
    }

    /** V6.32.0 failover starts only from the proven regular Q6 identity. */
    static boolean profileHitPhysicalQ6FailoverPolicyForProbe(String q4ModeName, String q6ModeName) {
        return PROFILE_HIT_BEST_HISTORY_C2_PRESERVE
                && PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ENABLED
                && decodeQ4ModeName(q4ModeName) == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                && decodeQ6ModeName(q6ModeName) == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW;
    }

    static boolean physicalQ6RecoveryWinsForProbe(double regularBytesPerRow, double recoveryBytesPerRow) {
        if (!Double.isFinite(regularBytesPerRow) || !Double.isFinite(recoveryBytesPerRow)) return false;
        return recoveryBytesPerRow <= PROFILE_HIT_PHYSICAL_Q6_FAILOVER_ALLOCATION_BYTES_PER_ROW
                || recoveryBytesPerRow < regularBytesPerRow
                    * (1.0 - PROFILE_HIT_PHYSICAL_Q6_FAILOVER_MIN_IMPROVEMENT_FRACTION);
    }

    static boolean profileHitWarmupPolicyForProbe(boolean profileHit) {
        return profileHit && PROFILE_HIT_WARMUP_ENABLED
                && (PROFILE_HIT_PREFILL_WARMUP_MAX_PASSES > 0
                    || PROFILE_HIT_DECODE_MICRO_PASSES > 0);
    }

    private static double positiveDoubleProperty(String key, double defaultValue) {
        try {
            double value = Double.parseDouble(System.getProperty(key, Double.toString(defaultValue)));
            return Double.isFinite(value) && value >= 0.0 ? value : defaultValue;
        } catch (RuntimeException ignored) {
            return defaultValue;
        }
    }

    private static int clampWarmupPasses(int value, int max) {
        return Math.max(0, Math.min(max, value));
    }

    private static LinkedHashMap<Integer, double[]> allocateSamples(
            List<Integer> candidates, int sampleCount) {
        LinkedHashMap<Integer, double[]> out = new LinkedHashMap<>();
        for (int c : candidates) out.put(c, new double[sampleCount]);
        return out;
    }

    private static Map<Integer, Double> immutableLinked(Map<Integer, Double> input) {
        return Collections.unmodifiableMap(new LinkedHashMap<>(input));
    }

    private static Map<Integer, List<Double>> immutableNestedSamples(
            Map<Integer, List<Double>> input) {
        LinkedHashMap<Integer, List<Double>> out = new LinkedHashMap<>();
        for (Map.Entry<Integer, List<Double>> e : input.entrySet()) {
            out.put(e.getKey(), List.copyOf(e.getValue()));
        }
        return Collections.unmodifiableMap(out);
    }

    private static Map<String, Map<Integer, Double>> immutableVariantMedians(
            Map<String, Map<Integer, Double>> input) {
        LinkedHashMap<String, Map<Integer, Double>> out = new LinkedHashMap<>();
        for (Map.Entry<String, Map<Integer, Double>> e : input.entrySet()) {
            out.put(e.getKey(), immutableLinked(e.getValue()));
        }
        return Collections.unmodifiableMap(out);
    }

    private static Map<String, Map<Integer, List<Double>>> immutableVariantSamples(
            Map<String, Map<Integer, List<Double>>> input) {
        LinkedHashMap<String, Map<Integer, List<Double>>> out = new LinkedHashMap<>();
        for (Map.Entry<String, Map<Integer, List<Double>>> e : input.entrySet()) {
            out.put(e.getKey(), immutableNestedSamples(e.getValue()));
        }
        return Collections.unmodifiableMap(out);
    }

    private static List<Double> immutableSamples(double[] values) {
        ArrayList<Double> out = new ArrayList<>(values.length);
        for (double v : values) out.add(v);
        return List.copyOf(out);
    }

    static double medianForProbe(double... values) {
        return median(values);
    }

    static String q4FastestChallengerForProbe(
            double fma2Ms, double vectorF32Ms, double vectorQ8Ms) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR), Map.of(threads, vectorF32Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8), Map.of(threads, vectorQ8Ms));
        KAIQ4_KCodec.DecodeMode mode = fastestAlternative(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2,
                        KAIQ4_KCodec.DecodeMode.VECTOR,
                        KAIQ4_KCodec.DecodeMode.VECTOR_Q8),
                medians, threads, KAIQ4_KCodec.DecodeMode.FMA2);
        return KAIQ4_KCodec.modeName(mode);
    }

    static String q4FastestChallengerV38ForProbe(
            double fma2Ms, double vectorF32Ms, double vectorQ8Ms, double vectorQ8OneReduceMs) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR), Map.of(threads, vectorF32Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8), Map.of(threads, vectorQ8Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED), Map.of(threads, vectorQ8OneReduceMs));
        KAIQ4_KCodec.DecodeMode mode = fastestAlternative(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2,
                        KAIQ4_KCodec.DecodeMode.VECTOR,
                        KAIQ4_KCodec.DecodeMode.VECTOR_Q8,
                        KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED),
                medians, threads, KAIQ4_KCodec.DecodeMode.FMA2);
        return KAIQ4_KCodec.modeName(mode);
    }

    static String q4ShortModeForProbe(String mode) {
        return Result.shortMode(mode);
    }

    static String prefillKernelCandidateForProbe(
            double baseMs, double matmulMs, double tieFraction) {
        double delta = relativeGapFraction(baseMs, matmulMs);
        boolean matmulFastest = matmulMs < baseMs;
        boolean nearTie = Double.isFinite(delta) && delta < Math.max(0.0, tieFraction);
        return matmulFastest && !nearTie
                ? "Q4_K_PREFILL_AVX2_MATMUL_N16"
                : "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
    }

    static String prefillKernelCandidateV51ForProbe(
            double baseMs, double n16Ms, double featureMs, double tieFraction) {
        double tie = Math.max(0.0, tieFraction);
        double incumbent = Math.min(baseMs, n16Ms);
        double featureAdv = incumbent > 0.0 ? Math.max(0.0, (incumbent - featureMs) / incumbent) : 0.0;
        if (featureMs < incumbent && featureAdv >= tie) return "Q4_K_PREFILL_AVX2_FEATURE_K8";
        double gap = relativeGapFraction(baseMs, n16Ms);
        if (Double.isFinite(gap) && gap < tie) return "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
        return n16Ms < baseMs ? "Q4_K_PREFILL_AVX2_MATMUL_N16"
                : "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
    }

    static String prefillKernelCandidateV52ForProbe(
            double baseMs, double n16Ms, double vectorUnpackMs, double tieFraction) {
        double tie = Math.max(0.0, tieFraction);
        double incumbent = Math.min(baseMs, n16Ms);
        double vectorAdv = incumbent > 0.0
                ? Math.max(0.0, (incumbent - vectorUnpackMs) / incumbent) : 0.0;
        if (vectorUnpackMs < incumbent && vectorAdv >= tie) {
            return "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE";
        }
        double gap = relativeGapFraction(baseMs, n16Ms);
        if (Double.isFinite(gap) && gap < tie) return "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
        return n16Ms < baseMs ? "Q4_K_PREFILL_AVX2_MATMUL_N16"
                : "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
    }

    static String prefillKernelCandidateV56ForProbe(
            double baseMs, double n16Ms, double vectorUnpackMs, double hybridK9Ms, double tieFraction) {
        double tie = Math.max(0.0, tieFraction);
        String legacy = prefillKernelCandidateV52ForProbe(baseMs, n16Ms, vectorUnpackMs, tie);
        double legacyMs = switch (legacy) {
            case "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE" -> vectorUnpackMs;
            case "Q4_K_PREFILL_AVX2_MATMUL_N16" -> n16Ms;
            default -> baseMs;
        };
        double hybridAdv = legacyMs > 0.0
                ? Math.max(0.0, (legacyMs - hybridK9Ms) / legacyMs) : 0.0;
        return hybridK9Ms < legacyMs && hybridAdv >= tie
                ? "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE" : legacy;
    }

    static String prefillKernelCandidateV58ForProbe(
            double baseMs, double n16Ms, double vectorUnpackMs, double hybridK9Ms,
            double q8K9Ms, double tieFraction) {
        double tie = Math.max(0.0, tieFraction);
        String incumbent = prefillKernelCandidateV56ForProbe(
                baseMs, n16Ms, vectorUnpackMs, hybridK9Ms, tie);
        double incumbentMs = switch (incumbent) {
            case "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE" -> hybridK9Ms;
            case "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE" -> vectorUnpackMs;
            case "Q4_K_PREFILL_AVX2_MATMUL_N16" -> n16Ms;
            default -> baseMs;
        };
        double advantage = incumbentMs > 0.0
                ? Math.max(0.0, (incumbentMs - q8K9Ms) / incumbentMs) : 0.0;
        return q8K9Ms < incumbentMs && advantage >= tie
                ? "Q4_K_PREFILL_AVX2_Q8_K_BATCH9_PACKED_1RED" : incumbent;
    }

    static String prefillQ6KernelCandidateV57ForProbe(
            double scalarMs, double hybridK9Ms, double tieFraction) {
        double tie = Math.max(0.0, tieFraction);
        double advantage = scalarMs > 0.0
                ? Math.max(0.0, (scalarMs - hybridK9Ms) / scalarMs) : 0.0;
        return hybridK9Ms < scalarMs && advantage >= tie
                ? "Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE"
                : "Q6_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
    }

    static int bestCandidateForProbe(int[] candidates, double[][] samples) {
        if (candidates == null || samples == null || candidates.length == 0
                || candidates.length != samples.length) {
            throw new IllegalArgumentException("candidate/sample shape mismatch");
        }
        LinkedHashMap<Integer, Double> medians = new LinkedHashMap<>();
        for (int i = 0; i < candidates.length; i++) {
            medians.put(candidates[i], median(samples[i]));
        }
        return fastestCandidate(medians);
    }

    static int decodeTieCandidateForProbe(
            int available, int[] candidates, double[][] samples, double tieFraction) {
        return selectDecodeCandidate(sampleMedians(candidates, samples), available, tieFraction);
    }

    static int prefillTieCandidateForProbe(
            int available, int[] candidates, double[][] samples, double tieFraction) {
        return selectPrefillCandidate(sampleMedians(candidates, samples), available, tieFraction);
    }

    static List<Integer> candidateThreadsForProbe(int available) {
        return candidates(available);
    }

    private static Map<Integer, Double> sampleMedians(int[] candidates, double[][] samples) {
        if (candidates == null || samples == null || candidates.length == 0
                || candidates.length != samples.length) {
            throw new IllegalArgumentException("candidate/sample shape mismatch");
        }
        LinkedHashMap<Integer, Double> medians = new LinkedHashMap<>();
        for (int i = 0; i < candidates.length; i++) {
            medians.put(candidates[i], median(samples[i]));
        }
        return medians;
    }

    private static double median(double[] values) {
        if (values == null || values.length == 0) return Double.NaN;
        double[] copy = values.clone();
        Arrays.sort(copy);
        int mid = copy.length >>> 1;
        return (copy.length & 1) != 0
                ? copy[mid]
                : (copy[mid - 1] + copy[mid]) * 0.5;
    }

    private static double medianList(List<Double> values) {
        if (values == null || values.isEmpty()) return Double.NaN;
        double[] raw = new double[values.size()];
        for (int i = 0; i < raw.length; i++) raw[i] = values.get(i);
        return median(raw);
    }

    /** V6.32.0 one complete production AUTO decode-kernel configuration. */
    private record DecodeKernelConfig(
            String label,
            KAIQ4_KCodec.DecodeMode q4,
            KAIQ6_KCodec.DecodeMode q6) {
        boolean sharedQ8() {
            boolean q4ConsumesQ8 = q4 == KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED
                    || q4 == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED
                    || q4 == KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8
                    || q4 == KAIQ4_KCodec.DecodeMode.REPACK8
                    || q4 == KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT
                    || q4 == KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG;
            return q4ConsumesQ8 && (q6 == KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED
                    || q6 == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED
                    || q6 == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873);
        }
        void select() {
            KAIQ4_KCodec.setBenchmarkDecodeMode(q4);
            KAIQ6_KCodec.setBenchmarkDecodeMode(q6);
        }
    }

    /** Result of the V6.32.0 interleaved ranking + top-2 paired confirmation. */
    private record JointConfigTournament(
            DecodeKernelConfig selected,
            KAIQ4_KCodec.DecodeMode rawQ4Fastest,
            KAIQ6_KCodec.DecodeMode rawQ6Fastest,
            Map<String, Map<Integer, Double>> q4Medians,
            Map<String, Map<Integer, List<Double>>> q4Samples,
            Map<String, Map<Integer, Double>> q6Medians,
            KAICpuKernelPairedStability.Result lastRace,
            String summary,
            String ranking,
            String top1,
            String top2,
            String repackProbe,
            String llamaX8Probe,
            int races,
            long nanos) { }

    private static JointConfigTournament tuneJointDecodeConfigurations(
            KAITensorExecutionRouter router,
            DecodeBenchmarkPlan plan,
            int representativeThreads) {
        long start = System.nanoTime();
        KAICpuParallelExecutor.setThreads(representativeThreads);

        // V6.32.0 production AUTO is deliberately the V6.32.0 certified
        // D/A/B/C set. Experimental E is not built here: even a losing repack
        // can perturb caches, memory pressure and thermal state for later rounds.
        ArrayList<DecodeKernelConfig> configs = new ArrayList<>();
        configs.add(new DecodeKernelConfig(
                "D_FMA2_FMA4",
                KAIQ4_KCodec.DecodeMode.FMA2,
                KAIQ6_KCodec.DecodeMode.FMA4));
        if (KAIQ4KVectorApiKernel.available()) {
            configs.add(new DecodeKernelConfig(
                    "A_VECTOR_F32_FMA4",
                    KAIQ4_KCodec.DecodeMode.VECTOR,
                    KAIQ6_KCodec.DecodeMode.FMA4));
        }
        if (KAIQ4KVectorQ8OneReduceKernel.available()) {
            configs.add(new DecodeKernelConfig(
                    "B_Q4_Q8_1RED_FMA4",
                    KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED,
                    KAIQ6_KCodec.DecodeMode.FMA4));
            if (KAIQ4KMemorySegmentQ8OneReduceKernel.available()) {
                configs.add(new DecodeKernelConfig(
                        "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4",
                        KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.FMA4));
                if (KAIQ6KMemorySegmentQ8OneReduceKernel.available()) {
                    configs.add(new DecodeKernelConfig(
                            "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED,
                            KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED));
                }
            }
            if (KAIQ6KVectorQ8OneReduceKernel.available()) {
                configs.add(new DecodeKernelConfig(
                        "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                        KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED,
                        KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED));
            }
        }

        // Warm every candidate in rotating order. The starting slot changes on
        // every round so no candidate systematically owns the cold/hot position.
        int n = configs.size();
        for (int warm = 0; warm < DECODE_CONFIG_RANK_WARMUPS; warm++) {
            for (int step = 0; step < n; step++) {
                DecodeKernelConfig config = configs.get((step + warm) % n);
                config.select();
                plan.measure(router);
            }
        }

        LinkedHashMap<DecodeKernelConfig, ArrayList<Double>> rankSamples = new LinkedHashMap<>();
        for (DecodeKernelConfig config : configs) rankSamples.put(config, new ArrayList<>());
        for (int sample = 0; sample < DECODE_CONFIG_RANK_SAMPLES; sample++) {
            for (int step = 0; step < n; step++) {
                DecodeKernelConfig config = configs.get((step + sample) % n);
                config.select();
                rankSamples.get(config).add(plan.measure(router) / 1_000_000.0);
            }
        }

        LinkedHashMap<DecodeKernelConfig, Double> medians = new LinkedHashMap<>();
        for (DecodeKernelConfig config : configs) {
            medians.put(config, medianList(rankSamples.get(config)));
        }
        ArrayList<DecodeKernelConfig> ranked = new ArrayList<>(configs);
        ranked.sort((left, right) -> {
            int byTime = Double.compare(medians.get(left), medians.get(right));
            return byTime != 0 ? byTime : left.label().compareTo(right.label());
        });

        DecodeKernelConfig top1 = ranked.get(0);
        DecodeKernelConfig top2 = ranked.size() > 1 ? ranked.get(1) : top1;
        DecodeKernelConfig selected = top1;
        KAICpuKernelPairedStability.Result paired = null;
        if (ranked.size() > 1) {
            // The ranking winner is the paired incumbent. The runner-up can
            // replace it only if the paired/MAD evidence says it is stably >3%
            // faster. This makes the decision independent of D/A/B/C input order.
            paired = KAICpuKernelPairedStability.compare(
                    top1.label(), top2.label(),
                    top1::select, top2::select,
                    () -> plan.measure(router),
                    NEAR_TIE_FRACTION);
            if (paired.challengerSelected()) selected = top2;
        }
        selected.select();

        // V6.32.0: challenge the selected configuration with the b8873-style
        // Q6 zero-point algebra while keeping Q4 unchanged. The incumbent kernel
        // remains available and this candidate can only replace it through the
        // same paired/MAD stability gate.
        String q6B8873Probe = "DISABLED";
        KAICpuKernelPairedStability.Result q6B8873Race = null;
        if (Q6_B8873_AUTO_CHALLENGER
                && plan.hasQ6K()
                && KAIQ6KMemorySegmentQ8B8873Kernel.available()) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(incumbent.q4(),
                            KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873),
                    incumbent.q4(), KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873);
            q6B8873Race = KAICpuKernelPairedStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router),
                    NEAR_TIE_FRACTION);
            if (q6B8873Race.challengerSelected()) {
                selected = challenger;
                selected.select();
                q6B8873Probe = String.format(java.util.Locale.ROOT,
                        "V59_AUTO_SELECTED inc=%s %.3fms q6b8873=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q6B8873Race.incumbentMedianMs(),
                        q6B8873Race.challengerMedianMs(), q6B8873Race.challengerWins(),
                        q6B8873Race.totalPairs(), q6B8873Race.medianRatio(),
                        q6B8873Race.madPercent(), q6B8873Race.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                q6B8873Probe = String.format(java.util.Locale.ROOT,
                        "V59_AUTO_REJECTED inc=%s %.3fms q6b8873=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q6B8873Race.incumbentMedianMs(),
                        q6B8873Race.challengerMedianMs(), q6B8873Race.challengerWins(),
                        q6B8873Race.totalPairs(), q6B8873Race.medianRatio(),
                        q6B8873Race.madPercent(), q6B8873Race.reason());
            }
        }

        // V6.32.0: source-corrected X8 is an isolated *production challenger*.
        // The incumbent is the already-fixed normal tournament winner and X8
        // keeps exactly the same Q6 mode, so this race isolates the Q4 layout/
        // kernel change. The challenger is selected only through the existing
        // paired/MAD stability gate.
        String llamaX8Probe = "DISABLED";
        KAICpuKernelPairedStability.Result x8Race = null;
        if (LLAMA_X8_AUTO_CHALLENGER
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KLlamaX8VectorKernel.available()) {
            DecodeKernelConfig incumbent = selected;
            if (!plan.prepareLlamaX8Repack()) {
                llamaX8Probe = "V59_AUTO_NOT_ELIGIBLE_REPACK_FAILED";
                incumbent.select();
            } else {
                DecodeKernelConfig challenger = new DecodeKernelConfig(
                        configLabelFromModes(
                                KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8, incumbent.q6()),
                        KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8,
                        incumbent.q6());
                x8Race = KAICpuKernelPairedStability.compare(
                        incumbent.label(), challenger.label(),
                        incumbent::select, challenger::select,
                        () -> plan.measure(router),
                        NEAR_TIE_FRACTION);
                if (x8Race.challengerSelected()) {
                    selected = challenger;
                    selected.select();
                    llamaX8Probe = String.format(java.util.Locale.ROOT,
                            "V59_AUTO_SELECTED inc=%s %.3fms x8=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                            incumbent.label(), x8Race.incumbentMedianMs(),
                            x8Race.challengerMedianMs(), x8Race.challengerWins(),
                            x8Race.totalPairs(), x8Race.medianRatio(),
                            x8Race.madPercent(), x8Race.reason());
                } else {
                    plan.discardLlamaX8Repack();
                    incumbent.select();
                    selected = incumbent;
                    llamaX8Probe = String.format(java.util.Locale.ROOT,
                            "V59_AUTO_REJECTED inc=%s %.3fms x8=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                            incumbent.label(), x8Race.incumbentMedianMs(),
                            x8Race.challengerMedianMs(), x8Race.challengerWins(),
                            x8Race.totalPairs(), x8Race.medianRatio(),
                            x8Race.madPercent(), x8Race.reason());
                }
            }
        } else if (LLAMA_X8_PROBE
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KLlamaX8VectorKernel.available()) {
            // Historical V6.32.0 diagnostic remains available when automatic
            // challenge is explicitly disabled.
            DecodeKernelConfig a = findConfig(configs, "A_VECTOR_F32_FMA4");
            if (a == null) {
                llamaX8Probe = "NOT_ELIGIBLE_NO_A";
            } else if (!plan.prepareLlamaX8Repack()) {
                llamaX8Probe = "NOT_ELIGIBLE_REPACK_FAILED";
            } else {
                DecodeKernelConfig e = new DecodeKernelConfig(
                        "E_LLAMA_Q4_KX8_Q8K_FMA4",
                        KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8,
                        KAIQ6_KCodec.DecodeMode.FMA4);
                try {
                    KAICpuKernelPairedStability.Result diagnostic =
                            KAICpuKernelPairedStability.compare(
                                    a.label(), e.label(),
                                    a::select, e::select,
                                    () -> plan.measure(router),
                                    NEAR_TIE_FRACTION);
                    llamaX8Probe = String.format(java.util.Locale.ROOT,
                            "PROBE_ONLY_A_VS_E a=%.3fms e=%.3fms eWins=%d/%d ratio=%.4f selectedIgnored=%s",
                            diagnostic.incumbentMedianMs(),
                            diagnostic.challengerMedianMs(),
                            diagnostic.challengerWins(),
                            diagnostic.totalPairs(),
                            diagnostic.medianRatio(),
                            diagnostic.selectedName());
                } finally {
                    plan.discardLlamaX8Repack();
                    selected.select();
                }
            }
        }

        // V6.32.0: challenge the incumbent with the Java-friendly F32 row
        // topology adapted from the successful pure-Java llama3.java strategy.
        // Q4 and Q6 are isolated sequentially so a win identifies which weight
        // type benefits. Incumbent Q8 kernels remain untouched and selectable.
        String q4F32RowProbe = "DISABLED";
        KAICpuKernelPairedStability.Result q4F32RowRace = null;
        if (Q4_F32_ROW_AUTO_CHALLENGER
                && plan.hasQ4K()
                && KAIQ4KMemorySegmentF32RowKernel.available()
                && selected.q4() != KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW, incumbent.q6()),
                    KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW,
                    incumbent.q6());
            q4F32RowRace = KAICpuKernelPairedStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router),
                    NEAR_TIE_FRACTION);
            if (q4F32RowRace.challengerSelected()) {
                selected = challenger;
                selected.select();
                q4F32RowProbe = String.format(java.util.Locale.ROOT,
                        "V6211_SELECTED inc=%s %.3fms q4f32row=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q4F32RowRace.incumbentMedianMs(),
                        q4F32RowRace.challengerMedianMs(), q4F32RowRace.challengerWins(),
                        q4F32RowRace.totalPairs(), q4F32RowRace.medianRatio(),
                        q4F32RowRace.madPercent(), q4F32RowRace.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                q4F32RowProbe = String.format(java.util.Locale.ROOT,
                        "V6211_REJECTED inc=%s %.3fms q4f32row=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q4F32RowRace.incumbentMedianMs(),
                        q4F32RowRace.challengerMedianMs(), q4F32RowRace.challengerWins(),
                        q4F32RowRace.totalPairs(), q4F32RowRace.medianRatio(),
                        q4F32RowRace.madPercent(), q4F32RowRace.reason());
            }
        } else if (selected.q4() == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW) {
            q4F32RowProbe = "ALREADY_SELECTED";
        }

        String q6F32RowProbe = "DISABLED";
        KAICpuKernelPairedStability.Result q6F32RowRace = null;
        if (Q6_F32_ROW_AUTO_CHALLENGER
                && plan.hasQ6K()
                && KAIQ6KMemorySegmentF32RowKernel.available()
                && selected.q6() != KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            incumbent.q4(), KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW),
                    incumbent.q4(),
                    KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW);
            q6F32RowRace = KAICpuKernelPairedStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router),
                    NEAR_TIE_FRACTION);
            if (q6F32RowRace.challengerSelected()) {
                selected = challenger;
                selected.select();
                q6F32RowProbe = String.format(java.util.Locale.ROOT,
                        "V6211_SELECTED inc=%s %.3fms q6f32row=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q6F32RowRace.incumbentMedianMs(),
                        q6F32RowRace.challengerMedianMs(), q6F32RowRace.challengerWins(),
                        q6F32RowRace.totalPairs(), q6F32RowRace.medianRatio(),
                        q6F32RowRace.madPercent(), q6F32RowRace.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                q6F32RowProbe = String.format(java.util.Locale.ROOT,
                        "V6211_REJECTED inc=%s %.3fms q6f32row=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% reason=%s",
                        incumbent.label(), q6F32RowRace.incumbentMedianMs(),
                        q6F32RowRace.challengerMedianMs(), q6F32RowRace.challengerWins(),
                        q6F32RowRace.totalPairs(), q6F32RowRace.medianRatio(),
                        q6F32RowRace.madPercent(), q6F32RowRace.reason());
            }
        } else if (selected.q6() == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW) {
            q6F32RowProbe = "ALREADY_SELECTED";
        }

        boolean q4V4FrozenBaseline = false;
        if (Q4_LLAMA3_V4_PROVEN_BASELINE
                && plan.hasQ4K()
                && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available()) {
            selected = new DecodeKernelConfig(
                    configLabelFromModes(
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                            selected.q6()),
                    KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                    selected.q6());
            selected.select();
            q4V4FrozenBaseline = true;
        }

        // V6.32.0: after Q6 has reached its selected production mode, race the
        // flattened llama3.java-style Q4 V2 against the current Q4 incumbent.
        // Promotion requires the established paired timing stability AND no
        // material allocation regression measured outside the worker kernels.
        String q4Llama3V2Probe = "DISABLED";
        KAICpuKernelTimeAllocationStability.Result q4Llama3V2Race = null;
        if (Q4_LLAMA3_V2_AUTO_CHALLENGER
                && !q4V4FrozenBaseline
                && plan.hasQ4K()
                && KAIQ4KMemorySegmentF32Llama3V2Kernel.available()
                && selected.q4() != KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2, incumbent.q6()),
                    KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2,
                    incumbent.q6());
            q4Llama3V2Race = KAICpuKernelTimeAllocationStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router), NEAR_TIE_FRACTION);
            if (q4Llama3V2Race.challengerSelected()) {
                selected = challenger;
                selected.select();
                q4Llama3V2Probe = String.format(java.util.Locale.ROOT,
                        "V6216_SELECTED inc=%s %.3fms alloc=%d q4Llama3V2=%.3fms alloc=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s reason=%s",
                        incumbent.label(), q4Llama3V2Race.incumbentMedianMs(),
                        q4Llama3V2Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V2Race.challengerMedianMs(),
                        q4Llama3V2Race.challengerMedianAllocatedBytes(),
                        q4Llama3V2Race.challengerWins(), q4Llama3V2Race.totalPairs(),
                        q4Llama3V2Race.medianRatio(), q4Llama3V2Race.madPercent(),
                        q4Llama3V2Race.allocationNoWorse(), q4Llama3V2Race.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                q4Llama3V2Probe = String.format(java.util.Locale.ROOT,
                        "V6216_REJECTED inc=%s %.3fms alloc=%d q4Llama3V2=%.3fms alloc=%d allowed=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s reason=%s",
                        incumbent.label(), q4Llama3V2Race.incumbentMedianMs(),
                        q4Llama3V2Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V2Race.challengerMedianMs(),
                        q4Llama3V2Race.challengerMedianAllocatedBytes(),
                        q4Llama3V2Race.challengerAllowedAllocatedBytes(),
                        q4Llama3V2Race.challengerWins(), q4Llama3V2Race.totalPairs(),
                        q4Llama3V2Race.medianRatio(), q4Llama3V2Race.madPercent(),
                        q4Llama3V2Race.allocationNoWorse(), q4Llama3V2Race.reason());
            }
        } else if (selected.q4() == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2) {
            q4Llama3V2Probe = "ALREADY_SELECTED";
        }

        // V6.32.0: race a more faithful llama3.java Q4_K topology after V2.
        // The candidate uses group-local broadcast vectors plus castShape/
        // reinterpretAsFloats and separate low/high dependency chains. As in
        // V6.32.0, promotion requires stable timing and no allocation regression.
        String q4Llama3V3Probe = "DISABLED";
        KAICpuKernelTimeAllocationStability.Result q4Llama3V3Race = null;
        if (Q4_LLAMA3_V3_AUTO_CHALLENGER
                && plan.hasQ4K()
                && KAIQ4KMemorySegmentF32Llama3V3Kernel.available()
                && selected.q4() != KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3, incumbent.q6()),
                    KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3,
                    incumbent.q6());
            q4Llama3V3Race = KAICpuKernelTimeAllocationStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router), NEAR_TIE_FRACTION);
            boolean allocationImproved = KAICpuKernelTimeAllocationStability.allocationMateriallyImprovedForProbe(
                    q4Llama3V3Race.incumbentMedianAllocatedBytes(),
                    q4Llama3V3Race.challengerMedianAllocatedBytes());
            boolean selectV3 = q4Llama3V3Race.challengerSelected() && allocationImproved;
            if (selectV3) {
                selected = challenger;
                selected.select();
                q4Llama3V3Probe = String.format(java.util.Locale.ROOT,
                        "V6217_SELECTED inc=%s %.3fms alloc=%d q4Llama3V3=%.3fms alloc=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s allocImproved=%s reason=%s",
                        incumbent.label(), q4Llama3V3Race.incumbentMedianMs(),
                        q4Llama3V3Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V3Race.challengerMedianMs(),
                        q4Llama3V3Race.challengerMedianAllocatedBytes(),
                        q4Llama3V3Race.challengerWins(), q4Llama3V3Race.totalPairs(),
                        q4Llama3V3Race.medianRatio(), q4Llama3V3Race.madPercent(),
                        q4Llama3V3Race.allocationNoWorse(), allocationImproved, q4Llama3V3Race.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                String v3Reason = q4Llama3V3Race.challengerSelected() && !allocationImproved
                        ? "PAIRED_CHALLENGER_REJECTED_NO_MATERIAL_ALLOCATION_IMPROVEMENT"
                        : q4Llama3V3Race.reason();
                q4Llama3V3Probe = String.format(java.util.Locale.ROOT,
                        "V6217_REJECTED inc=%s %.3fms alloc=%d q4Llama3V3=%.3fms alloc=%d allowed=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s allocImproved=%s reason=%s",
                        incumbent.label(), q4Llama3V3Race.incumbentMedianMs(),
                        q4Llama3V3Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V3Race.challengerMedianMs(),
                        q4Llama3V3Race.challengerMedianAllocatedBytes(),
                        q4Llama3V3Race.challengerAllowedAllocatedBytes(),
                        q4Llama3V3Race.challengerWins(), q4Llama3V3Race.totalPairs(),
                        q4Llama3V3Race.medianRatio(), q4Llama3V3Race.madPercent(),
                        q4Llama3V3Race.allocationNoWorse(), allocationImproved, v3Reason);
            }
        } else if (selected.q4() == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3) {
            q4Llama3V3Probe = "ALREADY_SELECTED";
        }

        // V6.32.0: keep V2 as the incumbent and isolate packed-Q4 transport. V4 keeps the same B2F/scalar-FMA math,
        // but replaces each pair of ByteVector128 packed loads with one ByteVector256 load while preserving row semantics.
        String q4Llama3V4Probe = "DISABLED";
        KAICpuKernelTimeAllocationStability.Result q4Llama3V4Race = null;
        if (Q4_LLAMA3_V4_WIDEBYTE_AUTO_CHALLENGER
                && plan.hasQ4K()
                && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available()
                && selected.q4() != KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE, incumbent.q6()),
                    KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
                    incumbent.q6());
            q4Llama3V4Race = KAICpuKernelTimeAllocationStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measure(router), NEAR_TIE_FRACTION);
            boolean allocationImproved = KAICpuKernelTimeAllocationStability.allocationMateriallyImprovedForProbe(
                    q4Llama3V4Race.incumbentMedianAllocatedBytes(),
                    q4Llama3V4Race.challengerMedianAllocatedBytes());
            boolean selectV4 = q4Llama3V4Race.challengerSelected() && allocationImproved;
            if (selectV4) {
                selected = challenger;
                selected.select();
                q4Llama3V4Probe = String.format(java.util.Locale.ROOT,
                        "V6218_SELECTED inc=%s %.3fms alloc=%d q4Llama3V4=%.3fms alloc=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s allocImproved=%s reason=%s",
                        incumbent.label(), q4Llama3V4Race.incumbentMedianMs(),
                        q4Llama3V4Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V4Race.challengerMedianMs(),
                        q4Llama3V4Race.challengerMedianAllocatedBytes(),
                        q4Llama3V4Race.challengerWins(), q4Llama3V4Race.totalPairs(),
                        q4Llama3V4Race.medianRatio(), q4Llama3V4Race.madPercent(),
                        q4Llama3V4Race.allocationNoWorse(), allocationImproved, q4Llama3V4Race.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                String v4Reason = q4Llama3V4Race.challengerSelected() && !allocationImproved
                        ? "PAIRED_CHALLENGER_REJECTED_NO_MATERIAL_ALLOCATION_IMPROVEMENT"
                        : q4Llama3V4Race.reason();
                q4Llama3V4Probe = String.format(java.util.Locale.ROOT,
                        "V6218_REJECTED inc=%s %.3fms alloc=%d q4Llama3V4=%.3fms alloc=%d allowed=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s allocImproved=%s reason=%s",
                        incumbent.label(), q4Llama3V4Race.incumbentMedianMs(),
                        q4Llama3V4Race.incumbentMedianAllocatedBytes(),
                        q4Llama3V4Race.challengerMedianMs(),
                        q4Llama3V4Race.challengerMedianAllocatedBytes(),
                        q4Llama3V4Race.challengerAllowedAllocatedBytes(),
                        q4Llama3V4Race.challengerWins(), q4Llama3V4Race.totalPairs(),
                        q4Llama3V4Race.medianRatio(), q4Llama3V4Race.madPercent(),
                        q4Llama3V4Race.allocationNoWorse(), allocationImproved, v4Reason);
            }
        } else if (selected.q4() == KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE) {
            q4Llama3V4Probe = q4V4FrozenBaseline
                    ? "V6219_RETAINED_PROVEN_V6218_BASELINE"
                    : "ALREADY_SELECTED";
        }

        // V6.32.0 best-of-history Q6 recovery. The V6.32.0 run that reached
        // 609.795 ms / 0.077 B-per-row used exactly the same Q6 source as the
        // current production kernel. A byte-for-byte source copy under a new
        // class identity lets HotSpot build an independent C2 version. Before
        // the race it receives the historical 1x128-row decode micro warm-up.
        // The race times Q6 only so the already-proven Q4 V4 cannot mask the
        // result; allocation is still measured outside the persistent workers.
        String q6V6213RecoveryProbe = "DISABLED";
        KAICpuKernelTimeAllocationStability.Result q6V6213RecoveryRace = null;
        if (Q6_V6213_RECOVERY_AUTO_CHALLENGER
                && plan.hasQ6K()
                && KAIQ6KMemorySegmentF32RowV6213Kernel.available()
                && selected.q6() != KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY) {
            DecodeKernelConfig incumbent = selected;
            DecodeKernelConfig challenger = new DecodeKernelConfig(
                    configLabelFromModes(
                            incumbent.q4(), KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY),
                    incumbent.q4(),
                    KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY);

            challenger.select();
            for (int i = 0; i < Q6_V6213_RECOVERY_WARMUP_PASSES; i++) {
                plan.microWarmupQ6(Q6_V6213_RECOVERY_WARMUP_ROWS);
            }
            incumbent.select();

            q6V6213RecoveryRace = KAICpuKernelTimeAllocationStability.compare(
                    incumbent.label(), challenger.label(),
                    incumbent::select, challenger::select,
                    () -> plan.measureQ6(router), NEAR_TIE_FRACTION);
            if (q6V6213RecoveryRace.challengerSelected()) {
                selected = challenger;
                selected.select();
                q6V6213RecoveryProbe = String.format(java.util.Locale.ROOT,
                        "V6219_SELECTED inc=%s %.3fms alloc=%d q6V6213=%.3fms alloc=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s warmup=%dx%d reason=%s",
                        incumbent.label(), q6V6213RecoveryRace.incumbentMedianMs(),
                        q6V6213RecoveryRace.incumbentMedianAllocatedBytes(),
                        q6V6213RecoveryRace.challengerMedianMs(),
                        q6V6213RecoveryRace.challengerMedianAllocatedBytes(),
                        q6V6213RecoveryRace.challengerWins(), q6V6213RecoveryRace.totalPairs(),
                        q6V6213RecoveryRace.medianRatio(), q6V6213RecoveryRace.madPercent(),
                        q6V6213RecoveryRace.allocationNoWorse(),
                        Q6_V6213_RECOVERY_WARMUP_PASSES, Q6_V6213_RECOVERY_WARMUP_ROWS,
                        q6V6213RecoveryRace.reason());
            } else {
                incumbent.select();
                selected = incumbent;
                q6V6213RecoveryProbe = String.format(java.util.Locale.ROOT,
                        "V6219_REJECTED inc=%s %.3fms alloc=%d q6V6213=%.3fms alloc=%d allowed=%d wins=%d/%d ratio=%.4f mad=%.2f%% allocNoWorse=%s warmup=%dx%d reason=%s",
                        incumbent.label(), q6V6213RecoveryRace.incumbentMedianMs(),
                        q6V6213RecoveryRace.incumbentMedianAllocatedBytes(),
                        q6V6213RecoveryRace.challengerMedianMs(),
                        q6V6213RecoveryRace.challengerMedianAllocatedBytes(),
                        q6V6213RecoveryRace.challengerAllowedAllocatedBytes(),
                        q6V6213RecoveryRace.challengerWins(), q6V6213RecoveryRace.totalPairs(),
                        q6V6213RecoveryRace.medianRatio(), q6V6213RecoveryRace.madPercent(),
                        q6V6213RecoveryRace.allocationNoWorse(),
                        Q6_V6213_RECOVERY_WARMUP_PASSES, Q6_V6213_RECOVERY_WARMUP_ROWS,
                        q6V6213RecoveryRace.reason());
            }
        } else if (selected.q6() == KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY) {
            q6V6213RecoveryProbe = "ALREADY_SELECTED";
        }

        String ranking = rankingString(ranked, medians);
        StringBuilder summary = new StringBuilder();
        summary.append("{rank=").append(ranking)
                .append(" top1=").append(top1.label())
                .append(" top2=").append(top2.label());
        if (paired != null) {
            summary.append(" paired=")
                    .append(String.format(java.util.Locale.ROOT,
                            "%s<->%s inc=%.3fms chal=%.3fms wins=%d/%d ratio=%.4f mad=%.2f%% confirm=%s selected=%s reason=%s",
                            paired.incumbentName(), paired.challengerName(),
                            paired.incumbentMedianMs(), paired.challengerMedianMs(),
                            paired.challengerWins(), paired.totalPairs(),
                            paired.medianRatio(), paired.madPercent(),
                            paired.confirmationRan(), paired.selectedName(), paired.reason()));
        }

        // Optional V6.32.0 regression probe. It is deliberately measured only
        // when explicitly requested and its result can never affect AUTO selection.
        String repackProbe = "DISABLED";
        if (REAL_MODEL_REPACK_PROBE
                && KAIQ6KVectorQ8OneReduceKernel.available()
                && KAIQ4K8x8RepackedMatrix.globallyEligible()) {
            DecodeKernelConfig repack = new DecodeKernelConfig(
                    "R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED",
                    KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG,
                    KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED);
            DecodeKernelConfig autoWinner = selected;
            KAICpuKernelPairedStability.Result diagnostic =
                    KAICpuKernelPairedStability.compare(
                            autoWinner.label(), repack.label(),
                            autoWinner::select, repack::select,
                            () -> plan.measure(router),
                            NEAR_TIE_FRACTION);
            repackProbe = String.format(java.util.Locale.ROOT,
                    "PROBE_ONLY inc=%s %.3fms repack=%.3fms wins=%d/%d ratio=%.4f selectedIgnored=%s",
                    autoWinner.label(), diagnostic.incumbentMedianMs(),
                    diagnostic.challengerMedianMs(), diagnostic.challengerWins(),
                    diagnostic.totalPairs(), diagnostic.medianRatio(), diagnostic.selectedName());
            selected.select();
        }
        summary.append(" repack=").append(repackProbe)
                .append(" q6B8873=").append(q6B8873Probe)
                .append(" llamaX8=").append(llamaX8Probe)
                .append(" q4F32Row=").append(q4F32RowProbe)
                .append(" q6F32Row=").append(q6F32RowProbe)
                .append(" q4Llama3V2=").append(q4Llama3V2Probe)
                .append(" q4Llama3V3=").append(q4Llama3V3Probe)
                .append(" q4Llama3V4=").append(q4Llama3V4Probe)
                .append(" q6V6213Recovery=").append(q6V6213RecoveryProbe).append('}');

        LinkedHashMap<String, Map<Integer, Double>> q4Medians = new LinkedHashMap<>();
        LinkedHashMap<String, Map<Integer, List<Double>>> q4Samples = new LinkedHashMap<>();
        for (DecodeKernelConfig config : configs) {
            // Raw Q4 comparison requires fixed Q6=FMA4 (D/A/B).
            if (config.q6() == KAIQ6_KCodec.DecodeMode.FMA4) {
                String name = KAIQ4_KCodec.modeName(config.q4());
                q4Medians.put(name, Map.of(representativeThreads, medians.get(config)));
                q4Samples.put(name, Map.of(representativeThreads,
                        List.copyOf(rankSamples.get(config))));
            }
        }

        LinkedHashMap<String, Map<Integer, Double>> q6Medians = new LinkedHashMap<>();
        DecodeKernelConfig pMemory = findConfig(configs, "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4");
        DecodeKernelConfig mMemory = findConfig(configs, "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
        DecodeKernelConfig b = findConfig(configs, "B_Q4_Q8_1RED_FMA4");
        DecodeKernelConfig c = findConfig(configs, "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
        KAIQ6_KCodec.DecodeMode rawQ6Fastest = selected.q6();
        if (pMemory != null && mMemory != null) {
            q6Medians.put(KAIQ6_KCodec.modeName(pMemory.q6()),
                    Map.of(representativeThreads, medians.get(pMemory)));
            q6Medians.put(KAIQ6_KCodec.modeName(mMemory.q6()),
                    Map.of(representativeThreads, medians.get(mMemory)));
            rawQ6Fastest = medians.get(mMemory) < medians.get(pMemory)
                    ? mMemory.q6() : pMemory.q6();
        } else if (b != null && c != null) {
            q6Medians.put(KAIQ6_KCodec.modeName(b.q6()),
                    Map.of(representativeThreads, medians.get(b)));
            q6Medians.put(KAIQ6_KCodec.modeName(c.q6()),
                    Map.of(representativeThreads, medians.get(c)));
            rawQ6Fastest = medians.get(c) < medians.get(b) ? c.q6() : b.q6();
        }

        KAIQ4_KCodec.DecodeMode rawQ4Fastest = fastestRawQ4(
                q4Medians, representativeThreads, selected.q4());
        long nanos = System.nanoTime() - start;
        return new JointConfigTournament(
                selected, rawQ4Fastest, rawQ6Fastest,
                immutableVariantMedians(q4Medians), immutableVariantSamples(q4Samples),
                immutableVariantMedians(q6Medians),
                q6F32RowRace != null ? q6F32RowRace
                        : (q4F32RowRace != null ? q4F32RowRace
                        : (x8Race != null ? x8Race : (q6B8873Race != null ? q6B8873Race : paired))),
                summary.toString(), ranking, top1.label(), top2.label(), repackProbe,
                llamaX8Probe, (paired == null ? 0 : 1)
                        + (q6B8873Race == null ? 0 : 1) + (x8Race == null ? 0 : 1)
                        + (q4F32RowRace == null ? 0 : 1) + (q6F32RowRace == null ? 0 : 1)
                        + (q4Llama3V2Race == null ? 0 : 1)
                        + (q4Llama3V3Race == null ? 0 : 1)
                        + (q4Llama3V4Race == null ? 0 : 1)
                        + (q6V6213RecoveryRace == null ? 0 : 1), nanos);
    }

    private static DecodeKernelConfig findConfig(
            List<DecodeKernelConfig> configs, String label) {
        for (DecodeKernelConfig config : configs) {
            if (config.label().equals(label)) return config;
        }
        return null;
    }

    private static String rankingString(
            List<DecodeKernelConfig> ranked,
            Map<DecodeKernelConfig, Double> medians) {
        StringBuilder out = new StringBuilder("{");
        for (DecodeKernelConfig config : ranked) {
            if (out.length() > 1) out.append(", ");
            out.append(config.label()).append('=')
                    .append(String.format(java.util.Locale.ROOT, "%.3fms", medians.get(config)));
        }
        return out.append('}').toString();
    }

    static List<String> rankConfigLabelsForProbe(
            String[] labels, double[][] samples) {
        if (labels == null || samples == null || labels.length == 0
                || labels.length != samples.length) {
            throw new IllegalArgumentException("ranking probe shape mismatch");
        }
        ArrayList<Integer> order = new ArrayList<>();
        for (int i = 0; i < labels.length; i++) {
            if (samples[i] == null || samples[i].length == 0) {
                throw new IllegalArgumentException("ranking probe samples must be non-empty");
            }
            order.add(i);
        }
        order.sort((left, right) -> {
            int byTime = Double.compare(median(samples[left]), median(samples[right]));
            return byTime != 0 ? byTime : labels[left].compareTo(labels[right]);
        });
        ArrayList<String> ranked = new ArrayList<>();
        for (int index : order) ranked.add(labels[index]);
        return List.copyOf(ranked);
    }

    private static void putQ4Race(
            Map<String, Map<Integer, Double>> medians,
            Map<String, Map<Integer, List<Double>>> samples,
            int threads,
            KAIQ4_KCodec.DecodeMode mode,
            double medianMs,
            List<Double> rawSamples) {
        String name = KAIQ4_KCodec.modeName(mode);
        medians.put(name, Map.of(threads, medianMs));
        samples.put(name, Map.of(threads, List.copyOf(rawSamples)));
    }

    private static KAIQ4_KCodec.DecodeMode fastestRawQ4(
            Map<String, Map<Integer, Double>> medians,
            int threads,
            KAIQ4_KCodec.DecodeMode fallback) {
        double best = Double.POSITIVE_INFINITY;
        KAIQ4_KCodec.DecodeMode winner = fallback;
        for (KAIQ4_KCodec.DecodeMode mode : KAIQ4_KCodec.DecodeMode.values()) {
            Map<Integer, Double> byThread = medians.get(KAIQ4_KCodec.modeName(mode));
            if (byThread == null) continue;
            Double ms = byThread.get(threads);
            if (ms != null && ms < best) {
                best = ms;
                winner = mode;
            }
        }
        return winner;
    }

    private static String configLabelFromModes(
            KAIQ4_KCodec.DecodeMode q4, KAIQ6_KCodec.DecodeMode q6) {
        return configLabelFromModeNames(KAIQ4_KCodec.modeName(q4), KAIQ6_KCodec.modeName(q6));
    }

    private static String configLabelFromModeNames(String q4Mode, String q6Mode) {
        if (q4Mode == null || q6Mode == null) return "UNKNOWN_CONFIG";
        boolean q4q8 = q4Mode.contains("Q8_K_INT_DOT_AVX2_1RED");
        boolean q4Llama3V4 = q4Mode.contains("MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256");
        boolean q4Llama3V3 = q4Mode.contains("MEMORYSEGMENT_LLAMA3_F32_ROW_V3");
        boolean q4Llama3V2 = q4Mode.contains("MEMORYSEGMENT_LLAMA3_F32_ROW_V2");
        boolean q4F32Row = q4Mode.contains("MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED");
        boolean q6V6213Recovery = q6Mode.contains("MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY");
        boolean q6F32Row = q6Mode.contains("MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED") && !q6V6213Recovery;
        boolean q4MemorySegment = q4Mode.contains("MEMORYSEGMENT");
        boolean q6B8873 = q6Mode.contains("MEMORYSEGMENT_B8873_Q8_K_INT_DOT_AVX2_ZEROPOINT_SUM16");
        boolean q6q8 = q6Mode.contains("Q8_K_INT_DOT_AVX2_1RED") || q6B8873;
        boolean q4Repack = q4Mode.contains("REPACK_2X8_TILE_FUSED_DIRECTPAIR_LOWREG")
                || q4Mode.contains("REPACK_2X8_TILE_FUSED_DIRECTPAIR")
                || q4Mode.contains("REPACK_2X8_TILE_FUSED_BLOCKEXP");
        if (q4Llama3V4 && q6V6213Recovery) return "L3V4_Q4_LLAMA3_F32_BYTE256_Q6_V6213_RECOVERY";
        if (q4Llama3V4 && q6F32Row) return "L3V4_Q4_LLAMA3_F32_BYTE256_Q6_F32_ROW";
        if (q4Llama3V4) return "L3V4_Q4_LLAMA3_F32_BYTE256_Q6_CURRENT";
        if (q4Llama3V3 && q6F32Row) return "L3V3_Q4_LLAMA3_F32_ROW_Q6_F32_ROW";
        if (q4Llama3V3) return "L3V3_Q4_LLAMA3_F32_ROW_Q6_CURRENT";
        if (q4Llama3V2 && q6F32Row) return "L3V2_Q4_LLAMA3_F32_ROW_Q6_F32_ROW";
        if (q4Llama3V2) return "L3V2_Q4_LLAMA3_F32_ROW_Q6_CURRENT";
        if (q4F32Row && q6F32Row) return "J_MEMORYSEGMENT_Q4_Q6_F32_ROW";
        if (q4F32Row) return "J_Q4_MEMORYSEGMENT_F32_ROW_Q6_CURRENT";
        if (q6F32Row) return "J_Q4_CURRENT_Q6_MEMORYSEGMENT_F32_ROW";
        if (q4Mode.contains("LLAMA_CPP_STYLE_X8_Q8_K")) {
            if (q6B8873) return "XZ_LLAMA_Q4_KX8_Q6_B8873_SHARED";
            if (q6Mode.contains("MEMORYSEGMENT") && q6q8) {
                return "X_LLAMA_Q4_KX8_Q6_MEMORYSEGMENT_SHARED";
            }
            if (q6q8) return "X_LLAMA_Q4_KX8_Q6_Q8_1RED_SHARED";
            return "E_LLAMA_Q4_KX8_Q8K_FMA4";
        }
        if (q6B8873) {
            if (q4MemorySegment) return "Z_MEMORYSEGMENT_Q4_Q6_B8873_SHARED";
            if (q4q8) return "Z_Q4_Q8_1RED_Q6_B8873_SHARED";
            if (q4Mode.contains("VECTOR_API_PACKED_NATIVE_FMA")) return "Z_VECTOR_F32_Q6_B8873";
            if (q4Mode.contains("DUAL_NIBBLE_2ACC_FMA")) return "Z_FMA2_Q6_B8873";
            return "Z_Q6_B8873[Q4=" + q4Mode + "]";
        }
        if (q4Repack && q6q8) return "R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED";
        if (q4MemorySegment && q6Mode.contains("MEMORYSEGMENT") && q6q8) return "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED";
        if (q4MemorySegment && q6q8) return "P_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED";
        if (q4MemorySegment) return "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4";
        if (q4q8 && q6q8) return "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED";
        if (q4q8) return "B_Q4_Q8_1RED_FMA4";
        if (q4Mode.contains("VECTOR_API_PACKED_NATIVE_FMA")) return "A_VECTOR_F32_FMA4";
        if (q4Mode.contains("DUAL_NIBBLE_2ACC_FMA")) return "D_FMA2_FMA4";
        return "CUSTOM[Q4=" + q4Mode + ",Q6=" + q6Mode + "]";
    }

    private static boolean configUsesSharedQ8(String q4Mode, String q6Mode) {
        if (q4Mode == null || q6Mode == null) return false;
        boolean q4ConsumesQ8 = q4Mode.contains("Q8_K_INT_DOT_AVX2_1RED")
                || q4Mode.contains("LLAMA_CPP_STYLE_X8_Q8_K")
                || q4Mode.contains("REPACK_2X8_TILE_FUSED");
        return q4ConsumesQ8 && (q6Mode.contains("Q8_K_INT_DOT_AVX2_1RED")
                || q6Mode.contains("MEMORYSEGMENT_B8873_Q8_K_INT_DOT_AVX2_ZEROPOINT_SUM16"));
    }

    static List<String> jointConfigLabelsForProbe() {
        // V6.32.0 core sequence retained verbatim for backwards certification.
        return List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
    }

    static List<String> jointConfigLabelsV43ForProbe() {
        // Historical V6.32.0 capability list: R remains explicitly addressable.
        return List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                "R_Q4_REPACK8X8_LOWREG_Q6_Q8_1RED_SHARED");
    }

    static List<String> jointAutoConfigLabelsV44ForProbe() {
        return jointConfigLabelsForProbe();
    }

    static List<String> jointAutoConfigLabelsV45ForProbe() {
        ArrayList<String> labels = new ArrayList<>(jointConfigLabelsForProbe());
        labels.add("E_LLAMA_Q4_KX8_Q8K_FMA4");
        return List.copyOf(labels);
    }

    static List<String> jointAutoConfigLabelsV46ForProbe() {
        return jointConfigLabelsForProbe();
    }

    static List<String> jointAutoConfigLabelsV47ForProbe() {
        return List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
    }

    static List<String> jointAutoConfigLabelsV48ForProbe() {
        return List.of(
                "D_FMA2_FMA4",
                "A_VECTOR_F32_FMA4",
                "B_Q4_Q8_1RED_FMA4",
                "P_MEMORYSEGMENT_Q4_Q8_1RED_FMA4",
                "M_MEMORYSEGMENT_Q4_Q8_1RED_Q6_Q8_1RED_SHARED",
                "C_Q4_Q8_1RED_Q6_Q8_1RED_SHARED");
    }

    public static boolean llamaX8ProbeEnabled() {
        return LLAMA_X8_PROBE;
    }

    public static boolean llamaX8AutoChallengerEnabled() {
        return LLAMA_X8_AUTO_CHALLENGER;
    }

    public static boolean q6B8873AutoChallengerEnabled() {
        return Q6_B8873_AUTO_CHALLENGER;
    }
    public static boolean q4F32RowAutoChallengerEnabled() {
        return Q4_F32_ROW_AUTO_CHALLENGER;
    }
    public static boolean q4Llama3V2AutoChallengerEnabled() {
        return Q4_LLAMA3_V2_AUTO_CHALLENGER;
    }
    public static boolean q4Llama3V3AutoChallengerEnabled() {
        return Q4_LLAMA3_V3_AUTO_CHALLENGER;
    }
    public static boolean q4Llama3V4WideByteAutoChallengerEnabled() {
        return Q4_LLAMA3_V4_WIDEBYTE_AUTO_CHALLENGER;
    }
    public static boolean q4Llama3V4ProvenBaselineEnabled() {
        return Q4_LLAMA3_V4_PROVEN_BASELINE;
    }
    public static boolean q6F32RowAutoChallengerEnabled() {
        return Q6_F32_ROW_AUTO_CHALLENGER;
    }
    public static boolean q6V6213RecoveryAutoChallengerEnabled() {
        return Q6_V6213_RECOVERY_AUTO_CHALLENGER;
    }
    public static int q6V6213RecoveryWarmupPasses() { return Q6_V6213_RECOVERY_WARMUP_PASSES; }
    public static int q6V6213RecoveryWarmupRows() { return Q6_V6213_RECOVERY_WARMUP_ROWS; }

    static boolean llamaX8ProbeDefaultEnabled() {
        return false;
    }

    public static boolean realModelRepackCandidateEnabled() {
        return false;
    }

    public static boolean realModelRepackProbeEnabled() {
        return REAL_MODEL_REPACK_PROBE;
    }

    static String jointConfigLabelForProbe(
            KAIQ4_KCodec.DecodeMode q4, KAIQ6_KCodec.DecodeMode q6) {
        return configLabelFromModeNames(
                KAIQ4_KCodec.modeName(q4), KAIQ6_KCodec.modeName(q6));
    }

    static boolean jointConfigSharedForProbe(
            KAIQ4_KCodec.DecodeMode q4, KAIQ6_KCodec.DecodeMode q6) {
        return configUsesSharedQ8(
                KAIQ4_KCodec.modeName(q4), KAIQ6_KCodec.modeName(q6));
    }

    private static List<KAIQ4_KCodec.DecodeMode> q4Modes(DecodeBenchmarkPlan plan) {
        if (!plan.hasQ4K() || !KAIQ4_KCodec.autoDecodeMode()) {
            return List.of(KAIQ4_KCodec.activeDecodeMode());
        }
        // V6.32.0: default AUTO keeps the proven Q4 1RED path and drops superseded Q4 Q8. This
        // removes repack build/copy noise from normal tuning while preserving
        // every older mode for explicit diagnostics.
        if (KAIQ4KVectorApiKernel.available()) {
            ArrayList<KAIQ4_KCodec.DecodeMode> modes = new ArrayList<>();
            modes.add(KAIQ4_KCodec.DecodeMode.FMA2);
            modes.add(KAIQ4_KCodec.DecodeMode.VECTOR);
            // V6.32.0: LLAMA_Q4_KX8 is explicit/probe-only and therefore
            // deliberately absent from normal q4Modes AUTO enumeration.
            // V6.32.0: the old Q8 kernel remains explicitly selectable but is
            // no longer part of normal AUTO after 1RED won the real-model A/B.
            if (KAIQ4KVectorQ8OneReduceKernel.available()) {
                modes.add(KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED);
                if (KAIQ4KMemorySegmentQ8OneReduceKernel.available()) {
                    modes.add(KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED);
                }
            }
            if (INCLUDE_LEGACY_REPACK_CANDIDATES
                    && KAIQ4K8x8RepackedMatrix.globallyEligible()) {
                modes.add(KAIQ4_KCodec.DecodeMode.REPACK8);
                modes.add(KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT);
                modes.add(KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG);
            }
            return List.copyOf(modes);
        }
        return List.of(KAIQ4_KCodec.DecodeMode.FMA2);
    }

    /**
     * V6.32.0 Q4-kernel stability policy. Single-row FMA2 is the incumbent.
     * With multiple experimental candidates, the fastest fused variant may
     * displace it only when its median advantage is outside the near-tie
     * window. When FMA2 itself is fastest, delta describes the gap to the
     * closest alternative for diagnostics.
     */
    private static Q4Selection selectQ4Kernel(
            List<KAIQ4_KCodec.DecodeMode> modes,
            Map<String, Map<Integer, Double>> medians,
            int threads,
            double tieFraction) {
        if (modes == null || modes.isEmpty()) {
            KAIQ4_KCodec.DecodeMode active = KAIQ4_KCodec.activeDecodeMode();
            return new Q4Selection(active, active, false, 0.0, "SINGLE_MODE");
        }

        KAIQ4_KCodec.DecodeMode fastest = modes.get(0);
        double fastestMs = q4Median(medians, fastest, threads);
        for (KAIQ4_KCodec.DecodeMode mode : modes) {
            double ms = q4Median(medians, mode, threads);
            if (ms < fastestMs) { fastestMs = ms; fastest = mode; }
        }

        if (!modes.contains(KAIQ4_KCodec.DecodeMode.FMA2) || modes.size() == 1) {
            String reason = modes.size() == 1
                    && modes.get(0) == KAIQ4_KCodec.DecodeMode.FMA2
                    && KAIQ4_KCodec.autoDecodeMode()
                    && !KAIQ4KVectorApiKernel.available()
                    ? "VECTOR_API_UNAVAILABLE_FMA2_ONLY"
                    : "FASTEST_MEDIAN";
            return new Q4Selection(fastest, fastest, false, 0.0, reason);
        }

        double fma2Ms = q4Median(medians, KAIQ4_KCodec.DecodeMode.FMA2, threads);
        KAIQ4_KCodec.DecodeMode bestAlternative = null;
        double altMs = Double.POSITIVE_INFINITY;
        for (KAIQ4_KCodec.DecodeMode mode : modes) {
            if (mode == KAIQ4_KCodec.DecodeMode.FMA2) continue;
            double ms = q4Median(medians, mode, threads);
            if (ms < altMs) { altMs = ms; bestAlternative = mode; }
        }
        double delta = relativeGapFraction(fma2Ms, altMs);
        boolean nearTie = Double.isFinite(delta)
                && delta < Math.max(0.0, tieFraction);

        if (fastest != KAIQ4_KCodec.DecodeMode.FMA2 && nearTie) {
            return new Q4Selection(
                    KAIQ4_KCodec.DecodeMode.FMA2, fastest, true, delta,
                    "Q4_NEAR_TIE_PREFER_STABLE_FMA2");
        }
        if (fastest == KAIQ4_KCodec.DecodeMode.FMA2) {
            return new Q4Selection(fastest, fastest, nearTie, delta, "FASTEST_MEDIAN");
        }
        return new Q4Selection(fastest, fastest, false, delta, "FASTEST_MEDIAN");
    }

    private static KAIQ4_KCodec.DecodeMode fastestAlternative(
            List<KAIQ4_KCodec.DecodeMode> modes,
            Map<String, Map<Integer, Double>> medians,
            int threads,
            KAIQ4_KCodec.DecodeMode incumbent) {
        KAIQ4_KCodec.DecodeMode best = null;
        double bestMs = Double.POSITIVE_INFINITY;
        for (KAIQ4_KCodec.DecodeMode mode : modes) {
            if (mode == incumbent) continue;
            double ms = q4Median(medians, mode, threads);
            if (ms < bestMs) { bestMs = ms; best = mode; }
        }
        return best == null ? incumbent : best;
    }

    private static double q4Median(
            Map<String, Map<Integer, Double>> medians,
            KAIQ4_KCodec.DecodeMode mode,
            int threads) {
        Map<Integer, Double> byThreads = medians.get(KAIQ4_KCodec.modeName(mode));
        if (byThreads == null) return Double.POSITIVE_INFINITY;
        return byThreads.getOrDefault(threads, Double.POSITIVE_INFINITY);
    }

    private static double relativeGapFraction(double a, double b) {
        double fastest = Math.min(a, b);
        double slowest = Math.max(a, b);
        if (!Double.isFinite(fastest) || !Double.isFinite(slowest) || fastest <= 0.0) {
            return Double.NaN;
        }
        return (slowest - fastest) / fastest;
    }

    static String q4TieCandidateForProbe(double fma2Ms, double fma4Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2),
                Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA4),
                Map.of(threads, fma4Ms));
        return KAIQ4_KCodec.modeName(selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.FMA4),
                medians, threads, tieFraction).selected());
    }

    static String q4Q8TieCandidateForProbe(double fma2Ms, double q8Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2),
                Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.Q8),
                Map.of(threads, q8Ms));
        return KAIQ4_KCodec.modeName(selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.Q8),
                medians, threads, tieFraction).selected());
    }

    static boolean q4Q8NearTieForProbe(double fma2Ms, double q8Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2),
                Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.Q8),
                Map.of(threads, q8Ms));
        return selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.Q8),
                medians, threads, tieFraction).nearTie();
    }

    static String q4FusedCandidateForProbe(
            double fma2Ms, double fused2Ms, double fused4Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED2), Map.of(threads, fused2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED4), Map.of(threads, fused4Ms));
        return KAIQ4_KCodec.modeName(selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.FUSED2,
                        KAIQ4_KCodec.DecodeMode.FUSED4),
                medians, threads, tieFraction).selected());
    }

    static boolean q4FusedNearTieForProbe(
            double fma2Ms, double fused2Ms, double fused4Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED2), Map.of(threads, fused2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED4), Map.of(threads, fused4Ms));
        return selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.FUSED2,
                        KAIQ4_KCodec.DecodeMode.FUSED4),
                medians, threads, tieFraction).nearTie();
    }

    static boolean q4NearTieForProbe(double fma2Ms, double fma4Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2),
                Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA4),
                Map.of(threads, fma4Ms));
        return selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.FMA4),
                medians, threads, tieFraction).nearTie();
    }

    static double q4DeltaPercentForProbe(double fma2Ms, double fma4Ms) {
        return relativeGapFraction(fma2Ms, fma4Ms) * 100.0;
    }


    static boolean q4ConfirmationNeededForProbe(double fma2Ms, double vectorMs) {
        double gap = relativeGapFraction(fma2Ms, vectorMs);
        return Double.isFinite(gap) && gap < Q4_CONFIRM_FRACTION;
    }

    static String q4VectorWinnerForProbe(double fma2Ms, double vectorMs, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR), Map.of(threads, vectorMs));
        return KAIQ4_KCodec.modeName(selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.VECTOR),
                medians, threads, tieFraction).selected());
    }

    static boolean q4VectorNearTieForProbe(double fma2Ms, double vectorMs, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.VECTOR), Map.of(threads, vectorMs));
        return selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.VECTOR),
                medians, threads, tieFraction).nearTie();
    }

    static String q4Wide64WinnerForProbe(double fma2Ms, double wide64Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2),
                Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.WIDE64),
                Map.of(threads, wide64Ms));
        return KAIQ4_KCodec.modeName(selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.WIDE64),
                medians, threads, tieFraction).selected());
    }

    static boolean q4Wide64NearTieForProbe(double fma2Ms, double wide64Ms, double tieFraction) {
        int threads = 16;
        LinkedHashMap<String, Map<Integer, Double>> medians = new LinkedHashMap<>();
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2), Map.of(threads, fma2Ms));
        medians.put(KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.WIDE64), Map.of(threads, wide64Ms));
        return selectQ4Kernel(
                List.of(KAIQ4_KCodec.DecodeMode.FMA2, KAIQ4_KCodec.DecodeMode.WIDE64),
                medians, threads, tieFraction).nearTie();
    }

    private record Q4Selection(
            KAIQ4_KCodec.DecodeMode selected,
            KAIQ4_KCodec.DecodeMode fastest,
            boolean nearTie,
            double deltaFraction,
            String reason) { }

    private static void applyQ4ModeName(String name) {
        if (name == null || name.isBlank()) return;
        KAIQ4_KCodec.selectAutotunedDecodeMode(decodeQ4ModeName(name));
    }

    private static KAIQ4_KCodec.DecodeMode decodeQ4ModeName(String name) {
        if (name != null && name.contains("Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256")) {
            return KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE;
        }
        if (name != null && name.contains("Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V3")) {
            return KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3;
        }
        if (name != null && name.contains("Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V2")) {
            return KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2;
        }
        if (name != null && name.contains("Q4_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED")) {
            return KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW;
        }
        if (name != null && name.contains("MEMORYSEGMENT")
                && name.contains("Q8_K_INT_DOT_AVX2_1RED")) {
            return KAIQ4_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED;
        }
        if (name != null && name.contains("PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")) {
            return KAIQ4_KCodec.DecodeMode.VECTOR_Q8_1RED;
        }
        if (name != null && name.contains("PACKED_NATIVE_Q8_K_INT_DOT_AVX2")) {
            return KAIQ4_KCodec.DecodeMode.VECTOR_Q8;
        }
        if (name != null && name.contains("LLAMA_CPP_STYLE_X8_Q8_K")) {
            return KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8;
        }
        if (name != null && name.contains("DIRECTPAIR_LOWREG")) {
            return KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG;
        }
        if (name != null && name.contains("DIRECTPAIR")) {
            return KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT;
        }
        if (name != null && (name.contains("BLOCKEXP") || name.contains("REPACK_2X8") || name.contains("REPACK_8X8"))) {
            return KAIQ4_KCodec.DecodeMode.REPACK8;
        }
        if (name != null && name.contains("VECTOR_API")) {
            return KAIQ4_KCodec.DecodeMode.VECTOR;
        }
        if (name != null && name.contains("WIDE64")) {
            return KAIQ4_KCodec.DecodeMode.WIDE64;
        }
        if (name != null && name.contains("FUSED_4ROW")) {
            return KAIQ4_KCodec.DecodeMode.FUSED4;
        }
        if (name != null && name.contains("FUSED_2ROW")) {
            return KAIQ4_KCodec.DecodeMode.FUSED2;
        }
        if (name != null && (name.contains("X_Q8_K") || name.contains("Q8_K_PACKED"))) {
            return KAIQ4_KCodec.DecodeMode.Q8;
        }
        if (name != null && (name.contains("DUAL_BYTE") || name.contains("4ACC"))) {
            return KAIQ4_KCodec.DecodeMode.FMA4;
        }
        if (name != null && name.contains("FMA")) {
            return KAIQ4_KCodec.DecodeMode.FMA2;
        }
        return KAIQ4_KCodec.DecodeMode.SCALAR;
    }

    static String q4ModeNameRoundTripForProbe(String name) {
        return KAIQ4_KCodec.modeName(decodeQ4ModeName(name));
    }

    private static void applyQ6ModeName(String name) {
        if (name == null || name.isBlank()) return;
        KAIQ6_KCodec.selectAutotunedDecodeMode(decodeQ6ModeName(name));
    }

    private static KAIQ6_KCodec.DecodeMode decodeQ6ModeName(String name) {
        if (name != null && name.contains("Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY")) {
            return KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY;
        }
        if (name != null && name.contains("Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED")) {
            return KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_F32_ROW;
        }
        if (name != null && name.contains("Q6_K_MEMORYSEGMENT_B8873_Q8_K_INT_DOT_AVX2_ZEROPOINT_SUM16")) {
            return KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_B8873;
        }
        if (name != null && name.contains("Q6_K_MEMORYSEGMENT_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")) {
            return KAIQ6_KCodec.DecodeMode.MEMORYSEGMENT_Q8_1RED;
        }
        if (name != null && name.contains("Q6_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")) {
            return KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED;
        }
        if (name != null && name.contains("X_Q8_K")) return KAIQ6_KCodec.DecodeMode.Q8;
        if (name != null && name.contains("4WAY")) return KAIQ6_KCodec.DecodeMode.F32;
        return KAIQ6_KCodec.DecodeMode.FMA4;
    }

    static String q6ModeNameRoundTripForProbe(String name) {
        return KAIQ6_KCodec.modeName(decodeQ6ModeName(name));
    }

    static String q6SelectionForProbe(double fma4Ms, double vectorMs, double tieFraction) {
        boolean vectorFastest = vectorMs < fma4Ms;
        double delta = relativeGapFraction(fma4Ms, vectorMs);
        boolean nearTie = Double.isFinite(delta) && delta < Math.max(0.0, tieFraction);
        KAIQ6_KCodec.DecodeMode selected = vectorFastest && !nearTie
                ? KAIQ6_KCodec.DecodeMode.VECTOR_Q8_1RED
                : KAIQ6_KCodec.DecodeMode.FMA4;
        return KAIQ6_KCodec.modeName(selected);
    }

    private static void prepareSelectedQ4Layout(
            KAILlamaForwardWeights weights, KAIQ4_KCodec.DecodeMode mode) {
        if (weights == null) return;
        if (mode == KAIQ4_KCodec.DecodeMode.LLAMA_Q4_KX8) {
            for (KAILlamaTransformerBlockWeights layer : weights.decoder().layers()) {
                for (KAILlamaWeightMatrix matrix : layerMatrices(layer)) {
                    if (matrix.type() == KAITensorType.Q4_K) matrix.ensureQ4KLlamaX8Repack();
                }
            }
            if (weights.output().type() == KAITensorType.Q4_K) {
                weights.output().ensureQ4KLlamaX8Repack();
            }
        } else if (mode == KAIQ4_KCodec.DecodeMode.REPACK8
                || mode == KAIQ4_KCodec.DecodeMode.REPACK16_DIRECT
                || mode == KAIQ4_KCodec.DecodeMode.REPACK16_LOWREG) {
            for (KAILlamaTransformerBlockWeights layer : weights.decoder().layers()) {
                for (KAILlamaWeightMatrix matrix : layerMatrices(layer)) {
                    if (matrix.type() == KAITensorType.Q4_K) matrix.ensureQ4KRepack8x8();
                }
            }
            if (weights.output().type() == KAITensorType.Q4_K) {
                weights.output().ensureQ4KRepack8x8();
            }
            // A legacy repack selection does not retain the V6.32.0 layout.
            for (KAILlamaWeightMatrix matrix : layerMatrices(weights.decoder().layer(0))) {
                matrix.discardQ4KLlamaX8Repack();
            }
            if (weights.output().type() == KAITensorType.Q4_K) weights.output().discardQ4KLlamaX8Repack();
        } else {
            // Candidate warmup may have built layer-0 repacks. Drop references
            // when it loses so ordinary packed-native execution keeps its
            // V6.32.0 memory footprint.
            KAILlamaTransformerBlockWeights layer0 = weights.decoder().layer(0);
            for (KAILlamaWeightMatrix matrix : layerMatrices(layer0)) {
                matrix.discardQ4KRepack8x8();
                matrix.discardQ4KLlamaX8Repack();
            }
            if (weights.output().type() == KAITensorType.Q4_K) {
                weights.output().discardQ4KRepack8x8();
                weights.output().discardQ4KLlamaX8Repack();
            }
        }
    }

    private static int[] physicalLayerSampleIndices(int layerCount) {
        if (layerCount <= 0) return new int[0];
        int sampleCount = Math.min(layerCount, PHYSICAL_BENCHMARK_LAYERS);
        if (sampleCount >= layerCount) {
            int[] all = new int[layerCount];
            for (int i = 0; i < layerCount; i++) all[i] = i;
            return all;
        }
        if (sampleCount == 1) return new int[] { 0 };

        int[] out = new int[sampleCount];
        int previous = -1;
        for (int i = 0; i < sampleCount; i++) {
            int index = (int) Math.round(i * (layerCount - 1.0) / (sampleCount - 1.0));
            if (index <= previous) index = previous + 1;
            int maxAllowed = layerCount - (sampleCount - i);
            if (index > maxAllowed) index = maxAllowed;
            out[i] = index;
            previous = index;
        }
        out[0] = 0;
        out[out.length - 1] = layerCount - 1;
        return out;
    }

    static int[] physicalLayerSampleIndicesForProbe(int layerCount) {
        return physicalLayerSampleIndices(layerCount);
    }

    private static long scalePhysicalLayerNanos(long measuredNanos, int layerCount, int sampleCount) {
        if (sampleCount <= 0 || layerCount <= 0) return measuredNanos;
        if (sampleCount == layerCount) return measuredNanos;
        double scaled = measuredNanos * ((double) layerCount / (double) sampleCount);
        if (scaled >= Long.MAX_VALUE) return Long.MAX_VALUE;
        return Math.round(scaled);
    }

    static long scalePhysicalLayerNanosForProbe(long measuredNanos, int layerCount, int sampleCount) {
        return scalePhysicalLayerNanos(measuredNanos, layerCount, sampleCount);
    }

    private static int representativeThreads(List<Integer> candidates, int available) {
        int configured = Integer.getInteger("kai.cpu.autotune.q4Threads", available);
        int best = candidates.get(candidates.size() - 1);
        int distance = Math.abs(best - configured);
        for (int candidate : candidates) {
            int d = Math.abs(candidate - configured);
            if (d < distance || (d == distance && candidate > best)) {
                best = candidate;
                distance = d;
            }
        }
        return best;
    }

    private static List<Integer> candidates(int available) {
        String configured = System.getProperty(
                "kai.cpu.autotune.candidates", "4,6,8");
        ArrayList<Integer> out = new ArrayList<>();
        for (String token : configured.split(",")) {
            try {
                int value = Integer.parseInt(token.trim());
                if (value >= 2 && value <= available && !out.contains(value)) out.add(value);
            } catch (NumberFormatException ignored) { }
        }
        if (out.isEmpty() && available >= 2) {
            int start = Math.max(2, available - 2);
            for (int value = start; value <= available; value++) out.add(value);
        }
        Collections.sort(out);
        return List.copyOf(out);
    }

    /** V6.32.0: smallest candidate no slower than the near-tie ceiling. */
    private static int lowestNearBestCandidate(
            Map<Integer, Double> millis, double tieFraction) {
        if (millis == null || millis.isEmpty()) return KAICpuParallelExecutor.threads();
        int fastest = fastestCandidate(millis);
        double bestMs = millis.getOrDefault(fastest, Double.POSITIVE_INFINITY);
        if (!Double.isFinite(bestMs)) return fastest;
        double limit = bestMs * (1.0 + Math.max(0.0, tieFraction));
        int selected = fastest;
        for (Map.Entry<Integer, Double> e : millis.entrySet()) {
            if (Double.isFinite(e.getValue()) && e.getValue() <= limit
                    && e.getKey() < selected) {
                selected = e.getKey();
            }
        }
        return selected;
    }

    static int conservativeCandidateForProbe(
            int[] candidates, double[][] samples, double tieFraction) {
        return lowestNearBestCandidate(sampleMedians(candidates, samples), tieFraction);
    }

    private static int fastestCandidate(Map<Integer, Double> millis) {
        if (millis == null || millis.isEmpty()) return KAICpuParallelExecutor.threads();
        int best = millis.keySet().iterator().next();
        double bestMs = Double.POSITIVE_INFINITY;
        for (Map.Entry<Integer, Double> e : millis.entrySet()) {
            if (e.getValue() < bestMs) {
                bestMs = e.getValue();
                best = e.getKey();
            }
        }
        return best;
    }

    private static boolean hasNearTie(Map<Integer, Double> millis, double tieFraction) {
        if (millis == null || millis.size() < 2) return false;
        double best = Double.POSITIVE_INFINITY;
        for (double v : millis.values()) best = Math.min(best, v);
        int within = 0;
        double limit = best * (1.0 + Math.max(0.0, tieFraction));
        for (double v : millis.values()) {
            if (v <= limit) within++;
        }
        return within > 1;
    }

    private static int selectDecodeCandidate(
            Map<Integer, Double> millis, int available, double tieFraction) {
        int fastest = fastestCandidate(millis);
        double bestMs = millis.getOrDefault(fastest, Double.POSITIVE_INFINITY);
        int nMinusOne = Math.max(2, available - 1);
        Double nMinusOneMs = millis.get(nMinusOne);
        if (nMinusOneMs != null
                && nMinusOneMs <= bestMs * (1.0 + Math.max(0.0, tieFraction))) {
            return nMinusOne;
        }
        return fastest;
    }

    private static int decodeIncumbentThreads(
            int available, Map<Integer, Double> millis) {
        if (millis == null || millis.isEmpty()) {
            return Math.max(2, Math.min(available, configuredDecodeIncumbentThreads()));
        }
        int configured = Integer.getInteger(
                "kai.cpu.autotune.decodeIncumbentThreads", Math.max(2, available - 1));
        int desired = Math.max(2, Math.min(available, configured));
        if (millis.containsKey(desired)) return desired;

        int best = millis.keySet().iterator().next();
        int distance = Math.abs(best - desired);
        for (int candidate : millis.keySet()) {
            int d = Math.abs(candidate - desired);
            if (d < distance || (d == distance && candidate > best)) {
                best = candidate;
                distance = d;
            }
        }
        return best;
    }

    private static double challengerAdvantageFraction(
            Map<Integer, Double> millis, int incumbent, int challenger) {
        if (millis == null || incumbent == challenger) return 0.0;
        double incumbentMs = millis.getOrDefault(incumbent, Double.POSITIVE_INFINITY);
        double challengerMs = millis.getOrDefault(challenger, Double.POSITIVE_INFINITY);
        if (!Double.isFinite(incumbentMs) || !Double.isFinite(challengerMs)
                || challengerMs <= 0.0 || challengerMs >= incumbentMs) {
            return 0.0;
        }
        return (incumbentMs - challengerMs) / challengerMs;
    }

    static DecodePolicyProbeResult decodeIncumbentPolicyForProbe(
            int available,
            Map<Integer, Double> initial,
            Map<Integer, Double> confirmation,
            double replacementFraction) {
        return decodeIncumbentPolicyForProbe(available, initial, confirmation,
                Math.min(0.02, replacementFraction), replacementFraction);
    }

    static DecodePolicyProbeResult decodeIncumbentPolicyForProbe(
            int available,
            Map<Integer, Double> initial,
            Map<Integer, Double> confirmation,
            double confirmTriggerFraction,
            double strongReplacementFraction) {
        int incumbent = decodeIncumbentThreads(available, initial);
        int challenger = fastestCandidate(initial);
        double initialDelta = challengerAdvantageFraction(initial, incumbent, challenger);
        if (challenger == incumbent) {
            return new DecodePolicyProbeResult(
                    incumbent, challenger, incumbent, initialDelta,
                    false, 0.0, "INCUMBENT_FASTEST");
        }
        if (!(initialDelta >= confirmTriggerFraction)) {
            return new DecodePolicyProbeResult(
                    incumbent, challenger, incumbent, initialDelta,
                    false, 0.0, "CHALLENGER_BELOW_CONFIRM_TRIGGER");
        }
        double confirmDelta = challengerAdvantageFraction(
                confirmation, incumbent, challenger);
        int confirmedFastest = fastestCandidate(confirmation);
        if (confirmedFastest == challenger && confirmDelta >= confirmTriggerFraction) {
            return new DecodePolicyProbeResult(
                    incumbent, challenger, challenger, initialDelta,
                    true, confirmDelta, initialDelta >= strongReplacementFraction
                            ? "CHALLENGER_CONFIRMED_REPLACEMENT"
                            : "MARGINAL_CHALLENGER_CONFIRMED_REPLACEMENT");
        }
        return new DecodePolicyProbeResult(
                incumbent, challenger, incumbent, initialDelta,
                true, confirmDelta, "CHALLENGER_NOT_CONFIRMED");
    }

    record DecodePolicyProbeResult(
            int incumbent,
            int challenger,
            int selected,
            double initialDeltaFraction,
            boolean confirmationRan,
            double confirmationDeltaFraction,
            String reason) { }

    private static int selectPrefillCandidate(
            Map<Integer, Double> millis, int available, double tieFraction) {
        int fastest = fastestCandidate(millis);
        double bestMs = millis.getOrDefault(fastest, Double.POSITIVE_INFINITY);
        Double fullMs = millis.get(available);
        if (fullMs != null
                && fullMs <= bestMs * (1.0 + Math.max(0.0, tieFraction))) {
            return available;
        }
        return fastest;
    }

    private static double clampTieFraction(String raw) {
        try {
            double value = Double.parseDouble(raw);
            if (Double.isNaN(value) || Double.isInfinite(value)) return 0.03;
            return Math.max(0.0, Math.min(0.20, value));
        } catch (RuntimeException ignored) {
            return 0.03;
        }
    }

    /**
     * V6.32.0 physical multi-layer interactive-decode benchmark.
     *
     * V6.20.x timed decoder.layer(0) and multiplied by layerCount. That can keep
     * one layer's weights artificially hot in cache and badly overestimate a
     * 4+ GiB model. V6.32.0 executes evenly distributed physical decoder layers
     * and only scales the measured physical sample by layerCount/sampleCount.
     */
    private static final class DecodeBenchmarkPlan {
        private final int[] sampledLayerIndices;
        private final KAILlamaWeightMatrix[][] sampledLayerMatrices;
        private final float[][][] sampledLayerInputs;
        private final float[][][] sampledLayerOutputs;
        private final KAILlamaWeightMatrix outputMatrix;
        private final float[] outputInput;
        private final float[] outputOutput;
        private final int layerCount;
        private final boolean hasQ4K;
        private final boolean hasQ6K;

        private DecodeBenchmarkPlan(
                int[] sampledLayerIndices,
                KAILlamaWeightMatrix[][] sampledLayerMatrices,
                float[][][] sampledLayerInputs,
                float[][][] sampledLayerOutputs,
                KAILlamaWeightMatrix outputMatrix,
                float[] outputInput,
                float[] outputOutput,
                int layerCount,
                boolean hasQ4K,
                boolean hasQ6K) {
            this.sampledLayerIndices = sampledLayerIndices;
            this.sampledLayerMatrices = sampledLayerMatrices;
            this.sampledLayerInputs = sampledLayerInputs;
            this.sampledLayerOutputs = sampledLayerOutputs;
            this.outputMatrix = outputMatrix;
            this.outputInput = outputInput;
            this.outputOutput = outputOutput;
            this.layerCount = layerCount;
            this.hasQ4K = hasQ4K;
            this.hasQ6K = hasQ6K;
        }

        static DecodeBenchmarkPlan create(KAILlamaForwardWeights weights) {
            int layerCount = weights.decoder().layerCount();
            return createWithLayerIndices(weights, physicalLayerSampleIndices(layerCount));
        }

        static DecodeBenchmarkPlan createFullTopology(KAILlamaForwardWeights weights) {
            int layerCount = weights.decoder().layerCount();
            int[] allLayers = new int[layerCount];
            for (int i = 0; i < layerCount; i++) allLayers[i] = i;
            return createWithLayerIndices(weights, allLayers);
        }

        private static DecodeBenchmarkPlan createWithLayerIndices(
                KAILlamaForwardWeights weights, int[] sampled) {
            int layerCount = weights.decoder().layerCount();
            KAILlamaWeightMatrix[][] matricesByLayer = new KAILlamaWeightMatrix[sampled.length][];
            float[][][] inputsByLayer = new float[sampled.length][][];
            float[][][] outputsByLayer = new float[sampled.length][][];

            boolean hasQ4 = false;
            boolean hasQ6 = false;
            for (int s = 0; s < sampled.length; s++) {
                int layerIndex = sampled[s];
                KAILlamaWeightMatrix[] matrices = layerMatrices(weights.decoder().layer(layerIndex));
                matricesByLayer[s] = matrices;
                float[][] inputs = new float[matrices.length][];
                float[][] outputs = new float[matrices.length][];

                long layerSeed = 0x51f15eL + layerIndex * 0x10001L;
                float[] qkv = deterministicVector(matrices[0].cols(), layerSeed);
                float[] attn = deterministicVector(matrices[3].cols(), layerSeed + 0x100000L);
                float[] gateUp = deterministicVector(matrices[4].cols(), layerSeed + 0x200000L);
                float[] down = deterministicVector(matrices[6].cols(), layerSeed + 0x300000L);
                inputs[0] = qkv;
                inputs[1] = qkv;
                inputs[2] = qkv;
                inputs[3] = attn;
                inputs[4] = gateUp;
                inputs[5] = gateUp;
                inputs[6] = down;

                for (int i = 0; i < matrices.length; i++) {
                    outputs[i] = new float[matrices[i].rows()];
                    hasQ4 |= matrices[i].type() == KAITensorType.Q4_K;
                    hasQ6 |= matrices[i].type() == KAITensorType.Q6_K;
                }
                inputsByLayer[s] = inputs;
                outputsByLayer[s] = outputs;
            }

            KAILlamaWeightMatrix output = weights.output();
            hasQ4 |= output.type() == KAITensorType.Q4_K;
            hasQ6 |= output.type() == KAITensorType.Q6_K;
            return new DecodeBenchmarkPlan(
                    sampled, matricesByLayer, inputsByLayer, outputsByLayer, output,
                    deterministicVector(output.cols(), 0x0f17a11L),
                    new float[output.rows()], layerCount, hasQ4, hasQ6);
        }

        boolean prepareLlamaX8Repack() {
            boolean hasQ4 = false;
            boolean allPrepared = true;
            for (KAILlamaWeightMatrix[] matrices : sampledLayerMatrices) {
                for (KAILlamaWeightMatrix matrix : matrices) {
                    if (matrix.type() == KAITensorType.Q4_K) {
                        hasQ4 = true;
                        allPrepared &= matrix.ensureQ4KLlamaX8Repack() != null;
                    }
                }
            }
            if (outputMatrix.type() == KAITensorType.Q4_K) {
                hasQ4 = true;
                allPrepared &= outputMatrix.ensureQ4KLlamaX8Repack() != null;
            }
            if (!hasQ4 || !allPrepared) {
                discardLlamaX8Repack();
                return false;
            }
            return true;
        }

        void discardLlamaX8Repack() {
            for (KAILlamaWeightMatrix[] matrices : sampledLayerMatrices) {
                for (KAILlamaWeightMatrix matrix : matrices) {
                    if (matrix.type() == KAITensorType.Q4_K) matrix.discardQ4KLlamaX8Repack();
                }
            }
            if (outputMatrix.type() == KAITensorType.Q4_K) outputMatrix.discardQ4KLlamaX8Repack();
        }

        long microWarmup(int maxRows) {
            long start = System.nanoTime();
            boolean q4Done = false;
            boolean q6Done = false;
            for (int s = 0; s < sampledLayerMatrices.length && (!q4Done || !q6Done); s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                for (int i = 0; i < matrices.length && (!q4Done || !q6Done); i++) {
                    KAITensorType type = matrices[i].type();
                    if (type == KAITensorType.Q4_K && !q4Done) {
                        matrices[i].jitWarmupMatVecSubset(inputs[i], maxRows);
                        q4Done = true;
                    } else if (type == KAITensorType.Q6_K && !q6Done) {
                        matrices[i].jitWarmupMatVecSubset(inputs[i], maxRows);
                        q6Done = true;
                    }
                }
            }
            if (!q4Done && outputMatrix.type() == KAITensorType.Q4_K) {
                outputMatrix.jitWarmupMatVecSubset(outputInput, maxRows);
            }
            if (!q6Done && outputMatrix.type() == KAITensorType.Q6_K) {
                outputMatrix.jitWarmupMatVecSubset(outputInput, maxRows);
            }
            return System.nanoTime() - start;
        }

        long microWarmupQ4(int maxRows) {
            long start = System.nanoTime();
            boolean q4Done = false;
            for (int s = 0; s < sampledLayerMatrices.length && !q4Done; s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                for (int i = 0; i < matrices.length && !q4Done; i++) {
                    if (matrices[i].type() == KAITensorType.Q4_K) {
                        matrices[i].jitWarmupMatVecSubset(inputs[i], maxRows);
                        q4Done = true;
                    }
                }
            }
            if (!q4Done && outputMatrix.type() == KAITensorType.Q4_K) {
                outputMatrix.jitWarmupMatVecSubset(outputInput, maxRows);
            }
            return System.nanoTime() - start;
        }

        long microWarmupQ6(int maxRows) {
            long start = System.nanoTime();
            boolean q6Done = false;
            for (int s = 0; s < sampledLayerMatrices.length && !q6Done; s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                for (int i = 0; i < matrices.length && !q6Done; i++) {
                    if (matrices[i].type() == KAITensorType.Q6_K) {
                        matrices[i].jitWarmupMatVecSubset(inputs[i], maxRows);
                        q6Done = true;
                    }
                }
            }
            if (!q6Done && outputMatrix.type() == KAITensorType.Q6_K) {
                outputMatrix.jitWarmupMatVecSubset(outputInput, maxRows);
            }
            return System.nanoTime() - start;
        }

        long measure(KAITensorExecutionRouter router) {
            long physicalLayerNanos = 0L;
            for (int s = 0; s < sampledLayerMatrices.length; s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                float[][] outputs = sampledLayerOutputs[s];
                long layerStart = System.nanoTime();
                KAILlamaWeightMatrix.matVecIntoGroup3(
                        router, inputs[0],
                        matrices[0], outputs[0],
                        matrices[1], outputs[1],
                        matrices[2], outputs[2], null);
                matrices[3].matVecInto(router, inputs[3], outputs[3], null);
                KAILlamaWeightMatrix.matVecIntoGroup2(
                        router, inputs[4],
                        matrices[4], outputs[4],
                        matrices[5], outputs[5], null);
                matrices[6].matVecInto(router, inputs[6], outputs[6], null);
                physicalLayerNanos += System.nanoTime() - layerStart;
            }

            long outputStart = System.nanoTime();
            outputMatrix.matVecInto(router, outputInput, outputOutput, null);
            long outputNanos = System.nanoTime() - outputStart;
            long scaledLayers = scalePhysicalLayerNanos(
                    physicalLayerNanos, layerCount, sampledLayerMatrices.length);
            return Math.addExact(scaledLayers, outputNanos);
        }

        long measureQ4(KAITensorExecutionRouter router) {
            long physicalQ4Nanos = 0L;
            for (int s = 0; s < sampledLayerMatrices.length; s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                float[][] outputs = sampledLayerOutputs[s];
                for (int i = 0; i < matrices.length; i++) {
                    if (matrices[i].type() != KAITensorType.Q4_K) continue;
                    long start = System.nanoTime();
                    matrices[i].matVecInto(router, inputs[i], outputs[i], null);
                    physicalQ4Nanos += System.nanoTime() - start;
                }
            }
            long outputNanos = 0L;
            if (outputMatrix.type() == KAITensorType.Q4_K) {
                long start = System.nanoTime();
                outputMatrix.matVecInto(router, outputInput, outputOutput, null);
                outputNanos = System.nanoTime() - start;
            }
            long scaledLayers = scalePhysicalLayerNanos(
                    physicalQ4Nanos, layerCount, sampledLayerMatrices.length);
            return Math.addExact(scaledLayers, outputNanos);
        }

        long measureQ6(KAITensorExecutionRouter router) {
            long physicalQ6Nanos = 0L;
            for (int s = 0; s < sampledLayerMatrices.length; s++) {
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][] inputs = sampledLayerInputs[s];
                float[][] outputs = sampledLayerOutputs[s];
                for (int i = 0; i < matrices.length; i++) {
                    if (matrices[i].type() != KAITensorType.Q6_K) continue;
                    long start = System.nanoTime();
                    matrices[i].matVecInto(router, inputs[i], outputs[i], null);
                    physicalQ6Nanos += System.nanoTime() - start;
                }
            }
            long outputNanos = 0L;
            if (outputMatrix.type() == KAITensorType.Q6_K) {
                long start = System.nanoTime();
                outputMatrix.matVecInto(router, outputInput, outputOutput, null);
                outputNanos = System.nanoTime() - start;
            }
            long scaledLayers = scalePhysicalLayerNanos(
                    physicalQ6Nanos, layerCount, sampledLayerMatrices.length);
            return Math.addExact(scaledLayers, outputNanos);
        }

        boolean hasQ4K() { return hasQ4K; }
        boolean hasQ6K() { return hasQ6K; }
        int layerCount() { return layerCount; }
        int physicalLayerCount() { return sampledLayerMatrices.length; }
        int projectionsPerToken() { return layerCount * 7 + 1; }
        String label() {
            return "decode:physicalLayers" + Arrays.toString(sampledLayerIndices)
                    + "/" + layerCount + "[Q,K,V,O,GATE,UP,DOWN]+output";
        }
    }

    /**
     * V6.32.0 physical multi-layer prompt benchmark with the real batched kernels.
     *
     * Each sample executes distinct decoder weight matrices. This prevents the
     * repeated-layer cache-hot artifact of V6.20.x while retaining Q/K/V and
     * Gate/Up activation sharing inside each physical layer.
     */
    private static final class PrefillBenchmarkPlan {
        private final int[] sampledLayerIndices;
        private final KAILlamaWeightMatrix[][] sampledLayerMatrices;
        private final float[][][][] sampledLayerInputs;
        private final KAILlamaWeightMatrix outputMatrix;
        private final float[] outputInput;
        private final float[] outputOutput;
        private final int layerCount;
        private final int batchTokens;
        private final KAIPrefillWorkspace workspace = new KAIPrefillWorkspace();

        private PrefillBenchmarkPlan(
                int[] sampledLayerIndices,
                KAILlamaWeightMatrix[][] sampledLayerMatrices,
                float[][][][] sampledLayerInputs,
                KAILlamaWeightMatrix outputMatrix,
                float[] outputInput,
                float[] outputOutput,
                int layerCount,
                int batchTokens) {
            this.sampledLayerIndices = sampledLayerIndices;
            this.sampledLayerMatrices = sampledLayerMatrices;
            this.sampledLayerInputs = sampledLayerInputs;
            this.outputMatrix = outputMatrix;
            this.outputInput = outputInput;
            this.outputOutput = outputOutput;
            this.layerCount = layerCount;
            this.batchTokens = batchTokens;
        }

        static PrefillBenchmarkPlan create(KAILlamaForwardWeights weights, int batchTokens) {
            int layerCount = weights.decoder().layerCount();
            int[] sampled = physicalLayerSampleIndices(layerCount);
            KAILlamaWeightMatrix[][] matricesByLayer = new KAILlamaWeightMatrix[sampled.length][];
            float[][][][] inputsByLayer = new float[sampled.length][][][];

            for (int s = 0; s < sampled.length; s++) {
                int layerIndex = sampled[s];
                KAILlamaWeightMatrix[] matrices = layerMatrices(weights.decoder().layer(layerIndex));
                matricesByLayer[s] = matrices;

                long layerSeed = 0x11001L + layerIndex * 0x10001L;
                float[][] qkv = deterministicBatch(batchTokens, matrices[0].cols(), layerSeed);
                float[][] attn = deterministicBatch(batchTokens, matrices[3].cols(), layerSeed + 0x100000L);
                float[][] gateUp = deterministicBatch(batchTokens, matrices[4].cols(), layerSeed + 0x200000L);
                float[][] down = deterministicBatch(batchTokens, matrices[6].cols(), layerSeed + 0x300000L);
                inputsByLayer[s] = new float[][][] { qkv, qkv, qkv, attn, gateUp, gateUp, down };
            }

            KAILlamaWeightMatrix output = weights.output();
            return new PrefillBenchmarkPlan(
                    sampled, matricesByLayer, inputsByLayer, output,
                    deterministicVector(output.cols(), 0x55005L),
                    new float[output.rows()], layerCount, batchTokens);
        }

        long microWarmup(int maxRows, int repetitions) {
            KAIPrefillWorkspace microWorkspace = new KAIPrefillWorkspace();
            long start = System.nanoTime();
            for (int repeat = 0; repeat < repetitions; repeat++) {
                boolean q4Done = false;
                boolean q6Done = false;
                int firstSample = repeat % Math.max(1, sampledLayerMatrices.length);
                for (int offset = 0; offset < sampledLayerMatrices.length && (!q4Done || !q6Done); offset++) {
                    int s = (firstSample + offset) % sampledLayerMatrices.length;
                    KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                    float[][][] inputs = sampledLayerInputs[s];
                    for (int i = 0; i < matrices.length && (!q4Done || !q6Done); i++) {
                        KAITensorType type = matrices[i].type();
                        if (type == KAITensorType.Q4_K && !q4Done) {
                            microWorkspace.clearTransientReferences();
                            matrices[i].jitWarmupBatchSubset(inputs[i], maxRows, microWorkspace);
                            q4Done = true;
                        } else if (type == KAITensorType.Q6_K && !q6Done) {
                            microWorkspace.clearTransientReferences();
                            matrices[i].jitWarmupBatchSubset(inputs[i], maxRows, microWorkspace);
                            q6Done = true;
                        }
                    }
                }
            }
            microWorkspace.clearTransientReferences();
            return System.nanoTime() - start;
        }

        long measure(KAITensorExecutionRouter router) {
            long physicalLayerNanos = 0L;
            for (int s = 0; s < sampledLayerMatrices.length; s++) {
                workspace.clearTransientReferences();
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][][] inputs = sampledLayerInputs[s];
                long layerStart = System.nanoTime();
                for (int i = 0; i < matrices.length; i++) {
                    try (KAILlamaWeightMatrix.BatchProjectionResult ignored =
                                 matrices[i].matBatchMeasured(router, inputs[i], workspace)) {
                        // Measurement spans the physical layer below.
                    }
                }
                physicalLayerNanos += System.nanoTime() - layerStart;
            }
            workspace.clearTransientReferences();

            long outputStart = System.nanoTime();
            outputMatrix.matVecInto(router, outputInput, outputOutput, null);
            long outputNanos = System.nanoTime() - outputStart;
            long scaledLayers = scalePhysicalLayerNanos(
                    physicalLayerNanos, layerCount, sampledLayerMatrices.length);
            return Math.addExact(scaledLayers, outputNanos);
        }

        boolean hasQ6() {
            for (KAILlamaWeightMatrix[] matrices : sampledLayerMatrices) {
                for (KAILlamaWeightMatrix matrix : matrices) {
                    if (matrix.type() == KAITensorType.Q6_K) return true;
                }
            }
            return false;
        }

        long measureQ6Only(KAITensorExecutionRouter router) {
            long physicalQ6Nanos = 0L;
            int q6Count = 0;
            for (int s = 0; s < sampledLayerMatrices.length; s++) {
                workspace.clearTransientReferences();
                KAILlamaWeightMatrix[] matrices = sampledLayerMatrices[s];
                float[][][] inputs = sampledLayerInputs[s];
                for (int i = 0; i < matrices.length; i++) {
                    if (matrices[i].type() != KAITensorType.Q6_K) continue;
                    long start = System.nanoTime();
                    try (KAILlamaWeightMatrix.BatchProjectionResult ignored =
                                 matrices[i].matBatchMeasured(router, inputs[i], workspace)) {
                        physicalQ6Nanos += System.nanoTime() - start;
                        q6Count++;
                    }
                }
            }
            workspace.clearTransientReferences();
            return q6Count == 0 ? 0L : scalePhysicalLayerNanos(
                    physicalQ6Nanos, layerCount, sampledLayerMatrices.length);
        }

        int physicalLayerCount() { return sampledLayerMatrices.length; }

        String label() {
            return "prefill" + batchTokens + ":physicalLayers"
                    + Arrays.toString(sampledLayerIndices) + "/" + layerCount
                    + "-batch[Q,K,V,O,GATE,UP,DOWN]+output1";
        }
    }

    private static KAILlamaWeightMatrix[] layerMatrices(KAILlamaTransformerBlockWeights layer) {
        return new KAILlamaWeightMatrix[] {
                layer.query(), layer.key(), layer.value(), layer.attentionOutput(),
                layer.ffnGate(), layer.ffnUp(), layer.ffnDown()
        };
    }

    private static float[] deterministicVector(int size, long seed) {
        float[] out = new float[size];
        double phase = (seed & 0xffff) * 0.000017d;
        for (int i = 0; i < size; i++) {
            out[i] = (float) (Math.sin(i * 0.0017d + phase) * 0.5d
                    + Math.cos(i * 0.00031d - phase) * 0.25d);
        }
        return out;
    }

    private static float[][] deterministicBatch(int batch, int cols, long seed) {
        float[][] out = new float[batch][];
        for (int b = 0; b < batch; b++) {
            out[b] = deterministicVector(cols, seed + b * 104729L);
        }
        return out;
    }


    public record Result(
            boolean ran,
            int selectedThreads,
            int fastestThreads,
            int preferredMaxThreads,
            String mode,
            String matrix,
            KAITensorType tensorType,
            int rows,
            int cols,
            Map<Integer, Double> candidateMillis,
            String q4RequestedMode,
            String q4SelectedMode,
            Map<String, Map<Integer, Double>> q4VariantMillis,
            String reason,
            String source,
            int prefillThreads,
            int decodeThreads,
            Map<Integer, Double> prefillCandidateMillis,
            Map<Integer, List<Double>> prefillSamples,
            Map<Integer, List<Double>> decodeSamples,
            Map<String, Map<Integer, List<Double>>> q4VariantSamples,
            int samplesPerCandidate,
            int warmupsPerCandidate,
            int prefillBatchTokens,
            long tuningNanos,
            int q4RepresentativeThreads,
            boolean prefillNearTie,
            boolean decodeNearTie,
            double nearTieFraction,
            long q4TuningNanos,
            long decodeTuningNanos,
            long prefillTuningNanos,
            int fastestPrefillThreads,
            String q4FastestMode,
            boolean q4NearTie,
            double q4DeltaFraction,
            String q4SelectionReason,
            String q6RequestedMode,
            String q6SelectedMode,
            Map<String, Map<Integer, Double>> q6VariantMillis,
            long q6TuningNanos,
            String q6FastestMode,
            boolean q6NearTie,
            double q6DeltaFraction,
            String q6SelectionReason,
            int decodeIncumbentThreads,
            int decodeChallengerThreads,
            double decodeInitialDeltaFraction,
            boolean decodeConfirmationRan,
            Map<Integer, Double> decodeConfirmationMillis,
            Map<Integer, List<Double>> decodeConfirmationSamples,
            double decodeConfirmationDeltaFraction,
            double decodeReplacementFraction,
            String decodeSelectionReason) {

        static Result fromPersistentProfile(KAICpuAutotuneProfileStore.Snapshot p) {
            String q4 = p.q4Mode();
            return new Result(true, p.decodeThreads(), p.fastestDecodeThreads(),
                    Runtime.getRuntime().availableProcessors(), MODE,
                    "persistent-profile", null, 0, 0, Map.of(),
                    KAIQ4_KCodec.requestedDecodeMode(), q4, Map.of(),
                    "PERSISTENT_PROFILE_MATCH", "PERSISTENT_PROFILE",
                    p.prefillThreads(), p.decodeThreads(), Map.of(),
                    Map.of(), Map.of(), Map.of(), SAMPLES, WARMUPS,
                    p.prefillBatchTokens(), 0L, p.q4Threads(),
                    p.prefillNearTie(), p.decodeNearTie(), p.nearTieFraction(),
                    0L, 0L, 0L, p.fastestPrefillThreads(),
                    p.q4FastestMode(), p.q4NearTie(), p.q4DeltaFraction(),
                    p.q4SelectionReason(),
                    KAIQ6_KCodec.requestedDecodeMode(), p.q6Mode(), Map.of(), 0L,
                    p.q6FastestMode(), p.q6NearTie(), p.q6DeltaFraction(), p.q6SelectionReason(),
                    p.decodeIncumbentThreads(), p.decodeChallengerThreads(),
                    p.decodeInitialDeltaFraction(), p.decodeConfirmationRan(),
                    Map.of(), Map.of(), p.decodeConfirmationDeltaFraction(),
                    p.decodeReplacementFraction(), p.decodeSelectionReason());
        }

        static Result notRun(String reason, int selected) {
            String q4 = KAIQ4_KCodec.modeName(KAIQ4_KCodec.activeDecodeMode());
            return new Result(false, selected, selected, selected, MODE, "", null,
                    0, 0, Map.of(), KAIQ4_KCodec.requestedDecodeMode(), q4,
                    Map.of(), reason, "DIRECT", selected, selected, Map.of(),
                    Map.of(), Map.of(), Map.of(), SAMPLES, WARMUPS,
                    PREFILL_BATCH_TOKENS, 0L, selected, false, false,
                    NEAR_TIE_FRACTION, 0L, 0L, 0L, selected,
                    q4, false, 0.0, "NOT_RUN",
                    KAIQ6_KCodec.requestedDecodeMode(),
                    KAIQ6_KCodec.modeName(KAIQ6_KCodec.activeDecodeMode()),
                    Map.of(), 0L, KAIQ6_KCodec.modeName(KAIQ6_KCodec.activeDecodeMode()),
                    false, 0.0, "NOT_RUN",
                    selected, selected, 0.0, false, Map.of(), Map.of(),
                    0.0, DECODE_REPLACEMENT_FRACTION, "NOT_RUN");
        }

        Result withSource(String newSource) {
            return new Result(ran, selectedThreads, fastestThreads, preferredMaxThreads,
                    mode, matrix, tensorType, rows, cols, candidateMillis,
                    q4RequestedMode, q4SelectedMode, q4VariantMillis, reason, newSource,
                    prefillThreads, decodeThreads, prefillCandidateMillis,
                    prefillSamples, decodeSamples, q4VariantSamples,
                    samplesPerCandidate, warmupsPerCandidate, prefillBatchTokens, tuningNanos,
                    q4RepresentativeThreads, prefillNearTie, decodeNearTie, nearTieFraction,
                    q4TuningNanos, decodeTuningNanos, prefillTuningNanos,
                    fastestPrefillThreads, q4FastestMode, q4NearTie, q4DeltaFraction,
                    q4SelectionReason, q6RequestedMode, q6SelectedMode, q6VariantMillis,
                    q6TuningNanos, q6FastestMode, q6NearTie, q6DeltaFraction, q6SelectionReason,
                    decodeIncumbentThreads, decodeChallengerThreads,
                    decodeInitialDeltaFraction, decodeConfirmationRan,
                    decodeConfirmationMillis, decodeConfirmationSamples,
                    decodeConfirmationDeltaFraction, decodeReplacementFraction,
                    decodeSelectionReason);
        }

        public double tuningMillis() { return tuningNanos / 1_000_000.0; }
        public double q4TuningMillis() { return q4TuningNanos / 1_000_000.0; }
        public double q6TuningMillis() { return q6TuningNanos / 1_000_000.0; }
        public double decodeTuningMillis() { return decodeTuningNanos / 1_000_000.0; }
        public double prefillTuningMillis() { return prefillTuningNanos / 1_000_000.0; }
        public double nearTiePercent() { return nearTieFraction * 100.0; }
        public double q4DeltaPercent() { return q4DeltaFraction * 100.0; }
        public double q6DeltaPercent() { return q6DeltaFraction * 100.0; }
        public double decodeInitialDeltaPercent() {
            return decodeInitialDeltaFraction * 100.0;
        }
        public double decodeConfirmationDeltaPercent() {
            return decodeConfirmationDeltaFraction * 100.0;
        }
        public double decodeReplacementPercent() {
            return decodeReplacementFraction * 100.0;
        }

        public String candidateSummary() { return candidateSummary(candidateMillis); }
        public String decodeCandidateSummary() { return candidateSummary(candidateMillis); }
        public String prefillCandidateSummary() { return candidateSummary(prefillCandidateMillis); }
        public String prefillSelectedSamplesSummary() {
            return sampleSummary(prefillSamples.get(prefillThreads));
        }
        public String decodeSelectedSamplesSummary() {
            return sampleSummary(decodeSamples.get(decodeThreads));
        }
        public String decodeConfirmationSummary() {
            return candidateSummary(decodeConfirmationMillis);
        }
        public String decodeConfirmationSamplesSummary() {
            if (decodeConfirmationSamples == null || decodeConfirmationSamples.isEmpty()) {
                return "{}";
            }
            StringBuilder b = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<Integer, List<Double>> e : decodeConfirmationSamples.entrySet()) {
                if (!first) b.append(", ");
                first = false;
                b.append(e.getKey()).append('=').append(sampleSummary(e.getValue()));
            }
            return b.append('}').toString();
        }

        public String q4VariantSummary() {
            if (q4VariantMillis.isEmpty()) return "{}";
            StringBuilder b = new StringBuilder("{");
            boolean firstMode = true;
            for (Map.Entry<String, Map<Integer, Double>> mode : q4VariantMillis.entrySet()) {
                if (!firstMode) b.append("; ");
                firstMode = false;
                b.append(shortMode(mode.getKey())).append(':')
                        .append(candidateSummary(mode.getValue()));
            }
            return b.append('}').toString();
        }

        public String q6VariantSummary() {
            if (q6VariantMillis.isEmpty()) return "{}";
            StringBuilder b = new StringBuilder("{");
            boolean firstMode = true;
            for (Map.Entry<String, Map<Integer, Double>> mode : q6VariantMillis.entrySet()) {
                if (!firstMode) b.append("; ");
                firstMode = false;
                String label = mode.getKey().contains("MEMORYSEGMENT_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")
                        ? "MEMORYSEGMENT_Q8_AVX2_1RED"
                        : (mode.getKey().contains("VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")
                            ? "VECTOR_Q8_AVX2_1RED"
                            : (mode.getKey().contains("4ACC_FMA") ? "FMA4" : mode.getKey()));
                b.append(label).append(':').append(candidateSummary(mode.getValue()));
            }
            return b.append('}').toString();
        }

        private static String shortMode(String mode) {
            if (mode == null) return "UNKNOWN";
            if (mode.contains("MEMORYSEGMENT") && mode.contains("Q8_K_INT_DOT_AVX2_1RED")) return "MEMORYSEGMENT_Q8_AVX2_1RED";
            if (mode.contains("PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED")) return "VECTOR_Q8_AVX2_1RED";
            if (mode.contains("PACKED_NATIVE_Q8_K_INT_DOT_AVX2")) return "VECTOR_Q8_AVX2";
            if (mode.contains("DIRECTPAIR_LOWREG")) return "REPACK16_DIRECTPAIR_LOWREG";
            if (mode.contains("DIRECTPAIR")) return "REPACK16_DIRECTPAIR";
            if (mode.contains("BLOCKEXP")) return "REPACK16_BLOCKEXP";
            if (mode.contains("REPACK_2X8")) return "REPACK16_Q8C_STRIPE256";
            if (mode.contains("REPACK_8X8")) return "REPACK8_Q8C_STRIPE256";
            if (mode.contains("VECTOR_API_PACKED_NATIVE_FMA")) return "VECTOR_F32";
            if (mode.contains("VECTOR_API")) return "VECTOR_F32";
            if (mode.contains("WIDE64")) return "WIDE64";
            if (mode.contains("FUSED_4ROW")) return "FUSED4";
            if (mode.contains("FUSED_2ROW")) return "FUSED2";
            if (mode.contains("X_Q8_K") || mode.contains("Q8_K_PACKED")) return "Q8K";
            if (mode.contains("DUAL_BYTE") || mode.contains("4ACC")) return "FMA4";
            if (mode.contains("FMA")) return "FMA2";
            return "SCALAR";
        }

        private static String candidateSummary(Map<Integer, Double> millis) {
            if (millis == null || millis.isEmpty()) return "{}";
            StringBuilder b = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<Integer, Double> e : millis.entrySet()) {
                if (!first) b.append(", ");
                first = false;
                b.append(e.getKey()).append('=')
                        .append(String.format(java.util.Locale.ROOT, "%.3fms", e.getValue()));
            }
            return b.append('}').toString();
        }

        private static String sampleSummary(List<Double> values) {
            if (values == null || values.isEmpty()) return "[]";
            StringBuilder b = new StringBuilder("[");
            for (int i = 0; i < values.size(); i++) {
                if (i > 0) b.append(", ");
                b.append(String.format(java.util.Locale.ROOT, "%.3f", values.get(i)));
            }
            return b.append("]ms").toString();
        }
    }
}
