package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K hybrid prompt kernel with the SIMD lanes mapped to the K/feature
 * dimension instead of to prompt tokens.
 *
 * A 32-byte Q4_K group is loaded directly from the GGUF MemorySegment, split
 * into low/high nibbles inside ByteVector, widened to IntVector/FloatVector and
 * scaled without spilling the quant payload to heap scratch. The resulting
 * eight-weight vectors stay in vector form and are reused across a panel of up to nine prompt tokens.
 * Each token keeps one FloatVector accumulator and performs a single horizontal
 * reduction at the end of the row panel.
 *
 * This is the V6.32.0 hybrid candidate: feature lanes for the arithmetic,
 * a single weight pass for the common batch-9 prompt, and no scalar weight
 * re-broadcast after SIMD dequantization.
 */
final class KAIQ4KBatchFeatureK9ReuseKernel {
    static final int TOKEN_PANEL = 9;
    private static final int PARTS_PER_GROUP = 4;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final class Scratch {
        final byte[] meta = new byte[ByteVector.SPECIES_128.length()];
    }
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private static final LongAdder INVOCATIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder TOKEN_PANELS = new LongAdder();
    private static final LongAdder Q4_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder META_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder WEIGHT_VECTOR_DECODES = new LongAdder();
    private static final LongAdder INPUT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder WEIGHT_VECTOR_TOKEN_REUSES = new LongAdder();
    private static final LongAdder VECTOR_FMAS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();

    private KAIQ4KBatchFeatureK9ReuseKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= 256;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) return "VECTOR_Q4_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        if (KAIQ4KVectorApiKernel.vectorBits() < 256) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_Q4K_PREFILL_FEATURE_K9_WEIGHT_VECTOR_REUSE";
    }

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
            throw new IllegalStateException("Q4_K feature-K9 hybrid prompt kernel unavailable: " + status());
        }
        if (source == null || batch <= 0 || vectors == null || vectors.length < batch
                || outputs == null || outputs.length < batch || fromRow < 0 || toRow < fromRow
                || (cols % KAIQ4_KCodec.BLOCK_ELEMENTS) != 0) {
            throw new IllegalArgumentException("invalid Q4_K feature-K9 hybrid batch shape/range");
        }
        for (int b = 0; b < batch; b++) {
            if (vectors[b] == null || vectors[b].length < cols
                    || outputs[b] == null || outputs[b].length < toRow) {
                throw new IllegalArgumentException("invalid Q4_K feature-K9 hybrid vector/output");
            }
        }

        final long workerStart = System.nanoTime();
        final long rb = KAIQ4_KCodec.rowBytes(cols);
        final byte[] meta = SCRATCH.get().meta;
        long localPanels = 0L;
        long localQ4Loads = 0L;
        long localMetaLoads = 0L;
        long localWeightVectorDecodes = 0L;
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

                for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                    final long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
                    final int voff = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;
                    final float d = Float.float16ToFloat(source.get(LE_SHORT, off));
                    final float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
                    final long scales = off + 4L;
                    final long qs = off + 16L;

                    ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_128, source, scales, ByteOrder.LITTLE_ENDIAN)
                            .intoArray(meta, 0);
                    localMetaLoads++;

                    for (int group = 0; group < 4; group++) {
                        final int sub0 = group << 1;
                        final int sub1 = sub0 + 1;
                        final float ds0 = d * scale(meta, sub0);
                        final float dm0 = dmin * min(meta, sub0);
                        final float ds1 = d * scale(meta, sub1);
                        final float dm1 = dmin * min(meta, sub1);
                        final int v0 = voff + sub0 * 32;
                        final int v1 = voff + sub1 * 32;

                        ByteVector packed = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qs + (long) group * 32L,
                                ByteOrder.LITTLE_ENDIAN);
                        localQ4Loads++;
                        ByteVector lowBytes = packed.and((byte) 0x0f);
                        ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4)
                                .and((byte) 0x0f);

                        for (int part = 0; part < PARTS_PER_GROUP; part++) {
                            IntVector lowInts = (IntVector) lowBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2I, IntVector.SPECIES_256, part);
                            IntVector highInts = (IntVector) highBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2I, IntVector.SPECIES_256, part);
                            FloatVector lowWeights = ((FloatVector) lowInts.convertShape(
                                    VectorOperators.I2F, FloatVector.SPECIES_256, 0))
                                    .mul(ds0).sub(dm0);
                            FloatVector highWeights = ((FloatVector) highInts.convertShape(
                                    VectorOperators.I2F, FloatVector.SPECIES_256, 0))
                                    .mul(ds1).sub(dm1);
                            localWeightVectorDecodes += 2L;
                            int laneOffset = part * FloatVector.SPECIES_256.length();

                            if (n > 0) {
                                FloatVector x0 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel], v0 + laneOffset);
                                a0 = lowWeights.fma(x0, a0);
                                x0 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel], v1 + laneOffset);
                                a0 = highWeights.fma(x0, a0);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 1) {
                                FloatVector x1 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 1], v0 + laneOffset);
                                a1 = lowWeights.fma(x1, a1);
                                x1 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 1], v1 + laneOffset);
                                a1 = highWeights.fma(x1, a1);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 2) {
                                FloatVector x2 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 2], v0 + laneOffset);
                                a2 = lowWeights.fma(x2, a2);
                                x2 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 2], v1 + laneOffset);
                                a2 = highWeights.fma(x2, a2);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 3) {
                                FloatVector x3 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 3], v0 + laneOffset);
                                a3 = lowWeights.fma(x3, a3);
                                x3 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 3], v1 + laneOffset);
                                a3 = highWeights.fma(x3, a3);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 4) {
                                FloatVector x4 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 4], v0 + laneOffset);
                                a4 = lowWeights.fma(x4, a4);
                                x4 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 4], v1 + laneOffset);
                                a4 = highWeights.fma(x4, a4);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 5) {
                                FloatVector x5 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 5], v0 + laneOffset);
                                a5 = lowWeights.fma(x5, a5);
                                x5 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 5], v1 + laneOffset);
                                a5 = highWeights.fma(x5, a5);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 6) {
                                FloatVector x6 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 6], v0 + laneOffset);
                                a6 = lowWeights.fma(x6, a6);
                                x6 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 6], v1 + laneOffset);
                                a6 = highWeights.fma(x6, a6);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 7) {
                                FloatVector x7 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 7], v0 + laneOffset);
                                a7 = lowWeights.fma(x7, a7);
                                x7 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 7], v1 + laneOffset);
                                a7 = highWeights.fma(x7, a7);
                                localInputLoads += 2; localFmas += 2;
                            }
                            if (n > 8) {
                                FloatVector x8 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 8], v0 + laneOffset);
                                a8 = lowWeights.fma(x8, a8);
                                x8 = FloatVector.fromArray(FloatVector.SPECIES_256, vectors[panel + 8], v1 + laneOffset);
                                a8 = highWeights.fma(x8, a8);
                                localInputLoads += 2; localFmas += 2;
                            }
                        }
                    }
                }

                if (n > 0) { outputs[panel][row] = a0.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 1) { outputs[panel + 1][row] = a1.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 2) { outputs[panel + 2][row] = a2.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 3) { outputs[panel + 3][row] = a3.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 4) { outputs[panel + 4][row] = a4.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 5) { outputs[panel + 5][row] = a5.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 6) { outputs[panel + 6][row] = a6.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 7) { outputs[panel + 7][row] = a7.reduceLanes(VectorOperators.ADD); localReductions++; }
                if (n > 8) { outputs[panel + 8][row] = a8.reduceLanes(VectorOperators.ADD); localReductions++; }
                localPanels++;
            }
        }

        INVOCATIONS.increment();
        ROWS.add(toRow - fromRow);
        TOKEN_PANELS.add(localPanels);
        Q4_SEGMENT_VECTOR_LOADS.add(localQ4Loads);
        META_SEGMENT_VECTOR_LOADS.add(localMetaLoads);
        WEIGHT_VECTOR_DECODES.add(localWeightVectorDecodes);
        INPUT_VECTOR_LOADS.add(localInputLoads);
        WEIGHT_VECTOR_TOKEN_REUSES.add(localFmas);
        VECTOR_FMAS.add(localFmas);
        HORIZONTAL_REDUCTIONS.add(localReductions);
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
        INVOCATIONS.reset(); ROWS.reset(); TOKEN_PANELS.reset();
        Q4_SEGMENT_VECTOR_LOADS.reset(); META_SEGMENT_VECTOR_LOADS.reset();
        WEIGHT_VECTOR_DECODES.reset(); INPUT_VECTOR_LOADS.reset(); WEIGHT_VECTOR_TOKEN_REUSES.reset(); VECTOR_FMAS.reset();
        HORIZONTAL_REDUCTIONS.reset(); WORKER_NANOS.reset();
    }
    static long invocations() { return INVOCATIONS.sum(); }
    static long rows() { return ROWS.sum(); }
    static long tokenPanels() { return TOKEN_PANELS.sum(); }
    static long q4SegmentVectorLoads() { return Q4_SEGMENT_VECTOR_LOADS.sum(); }
    static long metaSegmentVectorLoads() { return META_SEGMENT_VECTOR_LOADS.sum(); }
    static long weightVectorDecodes() { return WEIGHT_VECTOR_DECODES.sum(); }
    static long inputVectorLoads() { return INPUT_VECTOR_LOADS.sum(); }
    static long weightVectorTokenReuses() { return WEIGHT_VECTOR_TOKEN_REUSES.sum(); }
    static long weightScalarReuses() { return 0L; }
    static long vectorFmas() { return VECTOR_FMAS.sum(); }
    static long horizontalReductions() { return HORIZONTAL_REDUCTIONS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
}
