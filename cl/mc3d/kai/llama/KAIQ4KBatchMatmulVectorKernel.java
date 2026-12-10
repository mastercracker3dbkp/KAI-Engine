package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;

/**
 * V6.32.0 prompt MATMUL selector/baseline for Q4_K weights.
 *
 * The prompt workspace is already column-major: all token values for one input
 * column are contiguous.  On AVX2, eight prompt tokens therefore map naturally
 * to the eight lanes of FloatVector.SPECIES_256.  A decoded Q4_K weight is
 * broadcast once and FMA'd into 8 independent token accumulators with no
 * horizontal reduction.  Token dimension is blocked in groups of 16 (two YMM
 * accumulators) so the design respects Haswell's 16-YMM register budget while
 * reusing each decoded weight across many tokens.
 *
 * For N16 batches larger than 16, the same row is revisited in 16-token panels;
 * correctness is unchanged and each panel still receives GEMM-style weight
 * reuse.  No model repack or native dependency is introduced.
 */
final class KAIQ4KBatchMatmulVectorKernel {
    static final int TOKEN_VECTOR = 8;
    static final int TOKEN_PANEL = 16;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    /**
     * V6.32.0: one per-worker scratch object. Q4 packed bytes and the 12-byte
     * scale/min header are bulk-loaded from the GGUF MemorySegment with Vector
     * API before the scalar weight-broadcast loop. This removes per-quant
     * MemorySegment.get(BYTE) calls from the N16 hot loop while preserving the
     * token-lane SIMD layout that matched the existing transposed workspace.
     */
    private static final class Scratch {
        final float[] lanes = new float[TOKEN_PANEL];
        final byte[] q4 = new byte[ByteVector.SPECIES_256.length()];
        final byte[] meta = new byte[ByteVector.SPECIES_128.length()];
    }
    private static final ThreadLocal<Scratch> SCRATCH =
            ThreadLocal.withInitial(Scratch::new);

    private static final LongAdder INVOCATIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder TOKEN_PANELS = new LongAdder();
    private static final LongAdder WEIGHT_DECODES = new LongAdder();
    private static final LongAdder VECTOR_FMAS = new LongAdder();
    private static final LongAdder Q4_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder META_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();
    private static final String REQUESTED = System.getProperty(
            "kai.cpu.prefill.q4.matmul", "auto").trim().toLowerCase(java.util.Locale.ROOT);
    enum PrefillMode { SCALAR, N16, N16_VECTOR_UNPACK, FEATURE_K8, HYBRID_K9, Q8_K9_PACKED_1RED }

    private static volatile PrefillMode BENCHMARK_OVERRIDE = null;
    private static volatile PrefillMode AUTOTUNED_AUTO = null;

    private KAIQ4KBatchMatmulVectorKernel() { }

    static boolean available() {
        return KAIQ4KVectorQ8NativeKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= 256;
    }

    static boolean autoRequested() { return "auto".equals(REQUESTED); }

    static PrefillMode selectedPrefillMode() {
        PrefillMode override = BENCHMARK_OVERRIDE;
        if (override != null) return availableMode(override);
        return switch (REQUESTED) {
            case "false", "off", "scalar", "legacy" -> PrefillMode.SCALAR;
            case "feature", "feature_k8", "k8", "feature-lanes" ->
                    availableMode(PrefillMode.FEATURE_K8);
            case "q8", "q8_k", "q8k", "q8_k9", "q8-batch9", "q8_packed", "packed_q8", "v58" ->
                    availableMode(PrefillMode.Q8_K9_PACKED_1RED);
            case "hybrid", "hybrid_k9", "k9", "feature_k9", "vector_weight_reuse", "v56" ->
                    availableMode(PrefillMode.HYBRID_K9);
            case "vector_unpack", "n16_vector_unpack", "n16-vunpack", "vunpack", "reuse", "v52" ->
                    availableMode(PrefillMode.N16_VECTOR_UNPACK);
            case "true", "on", "vector", "matmul", "n16" ->
                    availableMode(PrefillMode.N16);
            case "auto" -> availableMode(AUTOTUNED_AUTO == null ? PrefillMode.N16 : AUTOTUNED_AUTO);
            default -> availableMode(PrefillMode.N16);
        };
    }

    private static PrefillMode availableMode(PrefillMode mode) {
        if (mode == PrefillMode.Q8_K9_PACKED_1RED) {
            return KAIQ4KBatchQ8K9OneReduceKernel.available() ? mode
                    : (KAIQ4KBatchFeatureK9ReuseKernel.available() ? PrefillMode.HYBRID_K9
                            : (KAIQ4KBatchVectorUnpackReuseKernel.available()
                                    ? PrefillMode.N16_VECTOR_UNPACK
                                    : (available() ? PrefillMode.N16 : PrefillMode.SCALAR)));
        }
        if (mode == PrefillMode.HYBRID_K9) {
            return KAIQ4KBatchFeatureK9ReuseKernel.available() ? mode
                    : (KAIQ4KBatchVectorUnpackReuseKernel.available()
                            ? PrefillMode.N16_VECTOR_UNPACK
                            : (available() ? PrefillMode.N16 : PrefillMode.SCALAR));
        }
        if (mode == PrefillMode.FEATURE_K8) {
            return KAIQ4KBatchFeatureVectorKernel.available() ? mode
                    : (available() ? PrefillMode.N16 : PrefillMode.SCALAR);
        }
        if (mode == PrefillMode.N16_VECTOR_UNPACK) {
            return KAIQ4KBatchVectorUnpackReuseKernel.available() ? mode
                    : (available() ? PrefillMode.N16 : PrefillMode.SCALAR);
        }
        if (mode == PrefillMode.N16) return available() ? mode : PrefillMode.SCALAR;
        return PrefillMode.SCALAR;
    }

    static boolean enabled() { return selectedPrefillMode() != PrefillMode.SCALAR; }
    static boolean n16Enabled() { return selectedPrefillMode() == PrefillMode.N16; }
    static boolean vectorUnpackEnabled() { return selectedPrefillMode() == PrefillMode.N16_VECTOR_UNPACK; }
    static boolean featureK8Enabled() { return selectedPrefillMode() == PrefillMode.FEATURE_K8; }
    static boolean hybridK9Enabled() { return selectedPrefillMode() == PrefillMode.HYBRID_K9; }
    static boolean q8K9PackedEnabled() { return selectedPrefillMode() == PrefillMode.Q8_K9_PACKED_1RED; }

    static void setBenchmarkMode(PrefillMode mode) { BENCHMARK_OVERRIDE = mode; }
    static void setBenchmarkEnabled(Boolean enabled) {
        BENCHMARK_OVERRIDE = enabled == null ? null : (enabled ? PrefillMode.N16 : PrefillMode.SCALAR);
    }

    static void selectAutotunedMode(PrefillMode mode) {
        if (autoRequested()) AUTOTUNED_AUTO = availableMode(mode == null ? PrefillMode.SCALAR : mode);
        BENCHMARK_OVERRIDE = null;
    }

    static void selectAutotuned(boolean useMatmul) {
        selectAutotunedMode(useMatmul ? PrefillMode.N16 : PrefillMode.SCALAR);
    }

    static void applyPersistentMode(String mode) {
        if (!autoRequested()) return;
        if (mode != null && mode.contains("Q8_K_BATCH9_PACKED_1RED")) {
            AUTOTUNED_AUTO = availableMode(PrefillMode.Q8_K9_PACKED_1RED);
        } else if (mode != null && mode.contains("FEATURE_K9_WEIGHT_VECTOR_REUSE")) {
            AUTOTUNED_AUTO = availableMode(PrefillMode.HYBRID_K9);
        } else if (mode != null && mode.contains("N16_VECTOR_UNPACK")) {
            AUTOTUNED_AUTO = availableMode(PrefillMode.N16_VECTOR_UNPACK);
        } else if (mode != null && mode.contains("FEATURE_K8")) {
            AUTOTUNED_AUTO = availableMode(PrefillMode.FEATURE_K8);
        } else if (mode != null && mode.contains("MATMUL_N16")) {
            AUTOTUNED_AUTO = availableMode(PrefillMode.N16);
        } else {
            AUTOTUNED_AUTO = PrefillMode.SCALAR;
        }
        BENCHMARK_OVERRIDE = null;
    }

    static String selectedMode() {
        return switch (selectedPrefillMode()) {
            case Q8_K9_PACKED_1RED -> "Q4_K_PREFILL_AVX2_Q8_K_BATCH9_PACKED_1RED";
            case HYBRID_K9 -> "Q4_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE";
            case FEATURE_K8 -> "Q4_K_PREFILL_AVX2_FEATURE_K8";
            case N16_VECTOR_UNPACK -> "Q4_K_PREFILL_AVX2_N16_VECTOR_UNPACK_REUSE";
            case N16 -> "Q4_K_PREFILL_AVX2_MATMUL_N16";
            default -> "Q4_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
        };
    }

    static String requestedMode() { return REQUESTED.toUpperCase(java.util.Locale.ROOT); }
    static String modeName() { return selectedMode(); }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        float[] vectorsByColumn, int batch, float[][] outputs) {
        dotRows(MemorySegment.ofBuffer(source.asReadOnlyBuffer()).asReadOnly(),
                fromRow, toRow, cols, vectorsByColumn, batch, outputs);
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vectorsByColumn, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectorsByColumn, batch, outputs, true);
    }

    /** Test-only execution hook used by the V6.32.0 structural probe on the
     * build host. Production always enters through dotRows() and keeps the
     * Java-25/AVX2 eligibility gate. */
    static void dotRowsForProbe(MemorySegment source, int fromRow, int toRow, int cols,
                                float[] vectorsByColumn, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectorsByColumn, batch, outputs, false);
    }

    private static void dotRowsInternal(MemorySegment source, int fromRow, int toRow, int cols,
                                        float[] vectorsByColumn, int batch, float[][] outputs,
                                        boolean requireProductionAvailability) {
        if (requireProductionAvailability && !available()) {
            throw new IllegalStateException("Q4_K AVX2 batch MATMUL unavailable");
        }
        if (batch <= 0 || vectorsByColumn == null
                || vectorsByColumn.length < Math.multiplyExact(cols, batch)
                || outputs == null || outputs.length < batch
                || fromRow < 0 || toRow < fromRow) {
            throw new IllegalArgumentException("invalid Q4_K batch MATMUL shape/range");
        }
        for (int b = 0; b < batch; b++) {
            if (outputs[b] == null || outputs[b].length < toRow) {
                throw new IllegalArgumentException("invalid Q4_K batch MATMUL output row");
            }
        }

        long workerStart = System.nanoTime();
        long rb = KAIQ4_KCodec.rowBytes(cols);
        Scratch scratch = SCRATCH.get();
        float[] laneScratch = scratch.lanes;
        byte[] q4Scratch = scratch.q4;
        byte[] metaScratch = scratch.meta;
        long localPanels = 0L;
        long localWeightDecodes = 0L;
        long localFmas = 0L;
        long localQ4VectorLoads = 0L;
        long localMetaVectorLoads = 0L;

        for (int row = fromRow; row < toRow; row++) {
            long rowBase = Math.multiplyExact((long) row, rb);
            for (int panel = 0; panel < batch; panel += TOKEN_PANEL) {
                int remaining = Math.min(TOKEN_PANEL, batch - panel);
                int n0 = Math.min(TOKEN_VECTOR, remaining);
                int n1 = Math.max(0, remaining - TOKEN_VECTOR);
                VectorMask<Float> m0 = FloatVector.SPECIES_256.indexInRange(0, n0);
                VectorMask<Float> m1 = FloatVector.SPECIES_256.indexInRange(0, n1);
                FloatVector acc0 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector acc1 = FloatVector.zero(FloatVector.SPECIES_256);

                for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                    long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
                    int voff = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;
                    float d = Float.float16ToFloat(source.get(LE_SHORT, off));
                    float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
                    long scales = off + 4L;
                    long qs = off + 16L;

                    // V6.32.0: bulk-load the Q4_K metadata once per block.
                    // SPECIES_128 reads 16 bytes; only the first 12 are metadata,
                    // the final four are the beginning of qs and are ignored.
                    ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_128, source, scales, ByteOrder.LITTLE_ENDIAN)
                            .intoArray(metaScratch, 0);
                    localMetaVectorLoads++;

                    for (int group = 0; group < 4; group++) {
                        int sub0 = group << 1;
                        int sub1 = sub0 + 1;
                        int sc0 = scale(metaScratch, sub0);
                        int mn0 = min(metaScratch, sub0);
                        int sc1 = scale(metaScratch, sub1);
                        int mn1 = min(metaScratch, sub1);
                        float ds0 = d * sc0;
                        float dm0 = dmin * mn0;
                        float ds1 = d * sc1;
                        float dm1 = dmin * mn1;
                        int col0 = voff + sub0 * 32;
                        int col1 = voff + sub1 * 32;
                        long qbase = qs + (long) group * 32L;
                        // One 32-byte vector load replaces 32 foreign-memory
                        // scalar byte accesses in the innermost loop. The store
                        // into thread-local heap scratch is intentionally cheap
                        // and gives HotSpot an ordinary array for scalar lane
                        // extraction/broadcast.
                        ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qbase, ByteOrder.LITTLE_ENDIAN)
                                .intoArray(q4Scratch, 0);
                        localQ4VectorLoads++;
                        for (int i = 0; i < 32; i++) {
                            int packed = q4Scratch[i] & 0xff;
                            float weight0 = ds0 * (packed & 0x0f) - dm0;
                            float weight1 = ds1 * (packed >>> 4) - dm1;

                            int xBase0 = (col0 + i) * batch + panel;
                            FloatVector w0 = FloatVector.broadcast(FloatVector.SPECIES_256, weight0);
                            FloatVector x00 = FloatVector.fromArray(
                                    FloatVector.SPECIES_256, vectorsByColumn, xBase0, m0);
                            acc0 = x00.fma(w0, acc0);
                            localFmas++;
                            if (n1 > 0) {
                                FloatVector x01 = FloatVector.fromArray(
                                        FloatVector.SPECIES_256, vectorsByColumn,
                                        xBase0 + TOKEN_VECTOR, m1);
                                acc1 = x01.fma(w0, acc1);
                                localFmas++;
                            }

                            int xBase1 = (col1 + i) * batch + panel;
                            FloatVector w1 = FloatVector.broadcast(FloatVector.SPECIES_256, weight1);
                            FloatVector x10 = FloatVector.fromArray(
                                    FloatVector.SPECIES_256, vectorsByColumn, xBase1, m0);
                            acc0 = x10.fma(w1, acc0);
                            localFmas++;
                            if (n1 > 0) {
                                FloatVector x11 = FloatVector.fromArray(
                                        FloatVector.SPECIES_256, vectorsByColumn,
                                        xBase1 + TOKEN_VECTOR, m1);
                                acc1 = x11.fma(w1, acc1);
                                localFmas++;
                            }
                            localWeightDecodes += 2;
                        }
                    }
                }

                acc0.intoArray(laneScratch, 0);
                for (int lane = 0; lane < n0; lane++) {
                    outputs[panel + lane][row] = laneScratch[lane];
                }
                if (n1 > 0) {
                    acc1.intoArray(laneScratch, TOKEN_VECTOR);
                    for (int lane = 0; lane < n1; lane++) {
                        outputs[panel + TOKEN_VECTOR + lane][row] = laneScratch[TOKEN_VECTOR + lane];
                    }
                }
                localPanels++;
            }
        }

        INVOCATIONS.increment();
        ROWS.add(toRow - fromRow);
        TOKEN_PANELS.add(localPanels);
        WEIGHT_DECODES.add(localWeightDecodes);
        VECTOR_FMAS.add(localFmas);
        Q4_SEGMENT_VECTOR_LOADS.add(localQ4VectorLoads);
        META_SEGMENT_VECTOR_LOADS.add(localMetaVectorLoads);
        WORKER_NANOS.add(System.nanoTime() - workerStart);
    }

    private static int scale(byte[] meta, int sub) {
        if (sub < 4) return (meta[sub] & 0xff) & 0x3f;
        int j = sub - 4;
        int md = meta[8 + j] & 0xff;
        int lo = meta[j] & 0xff;
        return (md & 0x0f) | ((lo >> 2) & 0x30);
    }

    private static int min(byte[] meta, int sub) {
        if (sub < 4) return (meta[4 + sub] & 0xff) & 0x3f;
        int j = sub - 4;
        int md = meta[8 + j] & 0xff;
        int m = meta[4 + j] & 0xff;
        return ((md >> 4) & 0x0f) | ((m >> 2) & 0x30);
    }

    static void resetStats() {
        INVOCATIONS.reset();
        ROWS.reset();
        TOKEN_PANELS.reset();
        WEIGHT_DECODES.reset();
        VECTOR_FMAS.reset();
        Q4_SEGMENT_VECTOR_LOADS.reset();
        META_SEGMENT_VECTOR_LOADS.reset();
        WORKER_NANOS.reset();
    }
    static long invocations() { return INVOCATIONS.sum(); }
    static long rows() { return ROWS.sum(); }
    static long tokenPanels() { return TOKEN_PANELS.sum(); }
    static long weightDecodes() { return WEIGHT_DECODES.sum(); }
    static long vectorFmas() { return VECTOR_FMAS.sum(); }
    static long q4SegmentVectorLoads() { return Q4_SEGMENT_VECTOR_LOADS.sum(); }
    static long metaSegmentVectorLoads() { return META_SEGMENT_VECTOR_LOADS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
}
