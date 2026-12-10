package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q6_K prompt kernel with feature-lane SIMD and batch-9 weight-vector reuse.
 *
 * The original GGUF block_q6_K packing is consumed directly from MemorySegment.
 * For each 256-element block, four 32-byte ql vectors and two 32-byte qh vectors
 * reconstruct the eight 32-value Q6 groups. Each eight-value slice is widened to
 * IntVector/FloatVector once, scaled, and kept as a FloatVector while it is reused
 * across up to nine prompt tokens. No scalar Q6 weight materialization or
 * re-broadcast occurs in the hot path.
 */
final class KAIQ6KBatchFeatureK9ReuseKernel {
    static final int TOKEN_PANEL = 9;
    private static final int PARTS_PER_GROUP = 4;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    enum PrefillMode { SCALAR, HYBRID_K9 }

    private static final String REQUESTED = System.getProperty(
            "kai.cpu.prefill.q6.matmul", "auto").trim().toLowerCase(Locale.ROOT);
    private static volatile PrefillMode BENCHMARK_OVERRIDE = null;
    private static volatile PrefillMode AUTOTUNED_AUTO = null;

    private static final class Scratch {
        final byte[] scales = new byte[ByteVector.SPECIES_128.length()];
    }
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private static final LongAdder INVOCATIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder TOKEN_PANELS = new LongAdder();
    private static final LongAdder QL_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder QH_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder SCALE_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder WEIGHT_VECTOR_DECODES = new LongAdder();
    private static final LongAdder WEIGHT_VECTOR_TOKEN_REUSES = new LongAdder();
    private static final LongAdder INPUT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder VECTOR_FMAS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();

    private KAIQ6KBatchFeatureK9ReuseKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= 256;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() < 256) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_Q6K_PREFILL_FEATURE_K9_WEIGHT_VECTOR_REUSE";
    }

    static boolean autoRequested() { return "auto".equals(REQUESTED); }

    static PrefillMode selectedPrefillMode() {
        PrefillMode override = BENCHMARK_OVERRIDE;
        if (override != null) return availableMode(override);
        return switch (REQUESTED) {
            case "false", "off", "scalar", "legacy" -> PrefillMode.SCALAR;
            case "true", "on", "vector", "hybrid", "hybrid_k9", "k9", "feature_k9", "v57" ->
                    availableMode(PrefillMode.HYBRID_K9);
            case "auto" -> availableMode(AUTOTUNED_AUTO == null ? PrefillMode.SCALAR : AUTOTUNED_AUTO);
            default -> availableMode(PrefillMode.SCALAR);
        };
    }

    private static PrefillMode availableMode(PrefillMode mode) {
        return mode == PrefillMode.HYBRID_K9 && available() ? PrefillMode.HYBRID_K9 : PrefillMode.SCALAR;
    }

    static boolean enabled() { return selectedPrefillMode() == PrefillMode.HYBRID_K9; }
    static void setBenchmarkMode(PrefillMode mode) { BENCHMARK_OVERRIDE = mode; }
    static void setBenchmarkEnabled(Boolean enabled) {
        BENCHMARK_OVERRIDE = enabled == null ? null : (enabled ? PrefillMode.HYBRID_K9 : PrefillMode.SCALAR);
    }
    static void selectAutotunedMode(PrefillMode mode) {
        if (autoRequested()) AUTOTUNED_AUTO = availableMode(mode == null ? PrefillMode.SCALAR : mode);
        BENCHMARK_OVERRIDE = null;
    }
    static void applyPersistentMode(String mode) {
        if (!autoRequested()) return;
        AUTOTUNED_AUTO = mode != null && mode.contains("Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE")
                ? availableMode(PrefillMode.HYBRID_K9) : PrefillMode.SCALAR;
        BENCHMARK_OVERRIDE = null;
    }
    static String selectedMode() {
        return enabled() ? "Q6_K_PREFILL_AVX2_FEATURE_K9_WEIGHT_VECTOR_REUSE"
                : "Q6_K_PREFILL_BATCH_TRANSPOSED_SCALAR";
    }
    static String requestedMode() { return REQUESTED.toUpperCase(Locale.ROOT); }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[][] vectors, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectors, batch, outputs, true);
    }

    static void dotRowsForProbe(MemorySegment source, int fromRow, int toRow, int cols,
                                float[][] vectors, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectors, batch, outputs, false);
    }

    private static void dotRowsInternal(MemorySegment source, int fromRow, int toRow, int cols,
                                        float[][] vectors, int batch, float[][] outputs,
                                        boolean requireProductionAvailability) {
        if (requireProductionAvailability && !available()) {
            throw new IllegalStateException("Q6_K feature-K9 prompt kernel unavailable: " + status());
        }
        if (source == null || batch <= 0 || vectors == null || vectors.length < batch
                || outputs == null || outputs.length < batch || fromRow < 0 || toRow < fromRow
                || (cols % KAIQ6_KCodec.BLOCK_ELEMENTS) != 0) {
            throw new IllegalArgumentException("invalid Q6_K feature-K9 batch shape/range");
        }
        for (int b = 0; b < batch; b++) {
            if (vectors[b] == null || vectors[b].length < cols
                    || outputs[b] == null || outputs[b].length < toRow) {
                throw new IllegalArgumentException("invalid Q6_K feature-K9 vector/output");
            }
        }

        final long workerStart = System.nanoTime();
        final long rb = KAIQ6_KCodec.rowBytes(cols);
        final byte[] scaleScratch = SCRATCH.get().scales;
        long localPanels = 0L;
        long localQlLoads = 0L;
        long localQhLoads = 0L;
        long localScaleLoads = 0L;
        long localWeightVectors = 0L;
        long localWeightTokenReuses = 0L;
        long localInputLoads = 0L;
        long localFmas = 0L;
        long localReductions = 0L;

        for (int row = fromRow; row < toRow; row++) {
            final long rowBase = Math.multiplyExact((long) row, rb);
            for (int panel = 0; panel < batch; panel += TOKEN_PANEL) {
                final int n = Math.min(TOKEN_PANEL, batch - panel);
                FloatVector a0 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a1 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a2 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a3 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a4 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a5 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a6 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a7 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector a8 = FloatVector.zero(FloatVector.SPECIES_256);

                for (int blk = 0; blk < cols / KAIQ6_KCodec.BLOCK_ELEMENTS; blk++) {
                    final long off = rowBase + (long) blk * KAIQ6_KCodec.BLOCK_BYTES;
                    final int voff = blk * KAIQ6_KCodec.BLOCK_ELEMENTS;
                    final float d = Float.float16ToFloat(source.get(LE_SHORT, off + 208L));

                    ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_128, source, off + 192L, ByteOrder.LITTLE_ENDIAN)
                            .intoArray(scaleScratch, 0);
                    localScaleLoads++;

                    for (int half = 0; half < 2; half++) {
                        final long qlBase = off + (long) half * 64L;
                        final long qhBase = off + 128L + (long) half * 32L;
                        final ByteVector ql0 = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qlBase, ByteOrder.LITTLE_ENDIAN);
                        final ByteVector ql1 = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qlBase + 32L, ByteOrder.LITTLE_ENDIAN);
                        final ByteVector qh = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qhBase, ByteOrder.LITTLE_ENDIAN);
                        localQlLoads += 2L;
                        localQhLoads++;

                        for (int sub = 0; sub < 4; sub++) {
                            final int g = (half << 2) + sub;
                            final ByteVector qlPacked = (sub & 1) == 0 ? ql0 : ql1;
                            final ByteVector low = (sub >= 2
                                    ? qlPacked.lanewise(VectorOperators.LSHR, 4)
                                    : qlPacked).and((byte) 0x0f);
                            final ByteVector high = qh.lanewise(VectorOperators.LSHR, sub << 1)
                                    .and((byte) 0x03);
                            final ByteVector q6 = low.or(high.lanewise(VectorOperators.LSHL, 4))
                                    .sub((byte) 32);
                            final int groupBase = voff + (g << 5);
                            final float ds0 = d * scaleScratch[g << 1];
                            final float ds1 = d * scaleScratch[(g << 1) + 1];

                            for (int part = 0; part < PARTS_PER_GROUP; part++) {
                                IntVector qInts = (IntVector) q6.convertShape(
                                        VectorOperators.B2I, IntVector.SPECIES_256, part);
                                final float ds = part < 2 ? ds0 : ds1;
                                FloatVector weights = ((FloatVector) qInts.convertShape(
                                        VectorOperators.I2F, FloatVector.SPECIES_256, 0)).mul(ds);
                                localWeightVectors++;
                                final int xoff = groupBase + part * FloatVector.SPECIES_256.length();

                                if (n > 0) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel], xoff); a0 = weights.fma(x, a0); localInputLoads++; localFmas++; }
                                if (n > 1) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 1], xoff); a1 = weights.fma(x, a1); localInputLoads++; localFmas++; }
                                if (n > 2) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 2], xoff); a2 = weights.fma(x, a2); localInputLoads++; localFmas++; }
                                if (n > 3) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 3], xoff); a3 = weights.fma(x, a3); localInputLoads++; localFmas++; }
                                if (n > 4) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 4], xoff); a4 = weights.fma(x, a4); localInputLoads++; localFmas++; }
                                if (n > 5) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 5], xoff); a5 = weights.fma(x, a5); localInputLoads++; localFmas++; }
                                if (n > 6) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 6], xoff); a6 = weights.fma(x, a6); localInputLoads++; localFmas++; }
                                if (n > 7) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 7], xoff); a7 = weights.fma(x, a7); localInputLoads++; localFmas++; }
                                if (n > 8) { FloatVector x = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 8], xoff); a8 = weights.fma(x, a8); localInputLoads++; localFmas++; }
                                localWeightTokenReuses += n;
                            }
                        }
                    }
                }

                if (n > 0) outputs[panel][row] = a0.reduceLanes(VectorOperators.ADD);
                if (n > 1) outputs[panel + 1][row] = a1.reduceLanes(VectorOperators.ADD);
                if (n > 2) outputs[panel + 2][row] = a2.reduceLanes(VectorOperators.ADD);
                if (n > 3) outputs[panel + 3][row] = a3.reduceLanes(VectorOperators.ADD);
                if (n > 4) outputs[panel + 4][row] = a4.reduceLanes(VectorOperators.ADD);
                if (n > 5) outputs[panel + 5][row] = a5.reduceLanes(VectorOperators.ADD);
                if (n > 6) outputs[panel + 6][row] = a6.reduceLanes(VectorOperators.ADD);
                if (n > 7) outputs[panel + 7][row] = a7.reduceLanes(VectorOperators.ADD);
                if (n > 8) outputs[panel + 8][row] = a8.reduceLanes(VectorOperators.ADD);
                localReductions += n;
                localPanels++;
            }
        }

        INVOCATIONS.increment();
        ROWS.add(toRow - fromRow);
        TOKEN_PANELS.add(localPanels);
        QL_SEGMENT_VECTOR_LOADS.add(localQlLoads);
        QH_SEGMENT_VECTOR_LOADS.add(localQhLoads);
        SCALE_SEGMENT_VECTOR_LOADS.add(localScaleLoads);
        WEIGHT_VECTOR_DECODES.add(localWeightVectors);
        WEIGHT_VECTOR_TOKEN_REUSES.add(localWeightTokenReuses);
        INPUT_VECTOR_LOADS.add(localInputLoads);
        VECTOR_FMAS.add(localFmas);
        HORIZONTAL_REDUCTIONS.add(localReductions);
        WORKER_NANOS.add(System.nanoTime() - workerStart);
    }

    static void resetStats() {
        INVOCATIONS.reset(); ROWS.reset(); TOKEN_PANELS.reset();
        QL_SEGMENT_VECTOR_LOADS.reset(); QH_SEGMENT_VECTOR_LOADS.reset();
        SCALE_SEGMENT_VECTOR_LOADS.reset(); WEIGHT_VECTOR_DECODES.reset();
        WEIGHT_VECTOR_TOKEN_REUSES.reset(); INPUT_VECTOR_LOADS.reset();
        VECTOR_FMAS.reset(); HORIZONTAL_REDUCTIONS.reset(); WORKER_NANOS.reset();
    }

    static long invocations() { return INVOCATIONS.sum(); }
    static long rows() { return ROWS.sum(); }
    static long tokenPanels() { return TOKEN_PANELS.sum(); }
    static long qlSegmentVectorLoads() { return QL_SEGMENT_VECTOR_LOADS.sum(); }
    static long qhSegmentVectorLoads() { return QH_SEGMENT_VECTOR_LOADS.sum(); }
    static long scaleSegmentVectorLoads() { return SCALE_SEGMENT_VECTOR_LOADS.sum(); }
    static long weightVectorDecodes() { return WEIGHT_VECTOR_DECODES.sum(); }
    static long weightVectorTokenReuses() { return WEIGHT_VECTOR_TOKEN_REUSES.sum(); }
    static long weightScalarReuses() { return 0L; }
    static long inputVectorLoads() { return INPUT_VECTOR_LOADS.sum(); }
    static long vectorFmas() { return VECTOR_FMAS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
}
