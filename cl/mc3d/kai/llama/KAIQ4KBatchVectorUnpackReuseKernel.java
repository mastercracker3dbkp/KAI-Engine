package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K prompt kernel: vector-unpack the packed Q4 payload once and
 * reuse the resulting scalar weights across an N16 token panel.
 *
 * This preserves the productive token-lane layout of the V6.32.0 N16 kernel
 * (eight prompt tokens per YMM accumulator, up to sixteen tokens per panel),
 * but removes scalar nibble decoding from the hot loop. Each 32-byte Q4 group
 * is loaded from the GGUF MemorySegment as ByteVector, split low/high, widened
 * B->I->F in four AVX2 chunks, scaled, and written to thread-local float
 * scratch. The 64 decoded weights are then broadcast across prompt-token lanes.
 *
 * Unlike V6.32.0 FEATURE_K8, a batch of 9 does not revisit the model tensor:
 * all 9 tokens fit the same N16 panel and every packed weight is decoded once.
 */
final class KAIQ4KBatchVectorUnpackReuseKernel {
    static final int TOKEN_VECTOR = 8;
    static final int TOKEN_PANEL = 16;
    private static final int PARTS_PER_GROUP = 4;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private static final class Scratch {
        final float[] lanes = new float[TOKEN_PANEL];
        final float[] lowWeights = new float[32];
        final float[] highWeights = new float[32];
        final byte[] meta = new byte[ByteVector.SPECIES_128.length()];
    }
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private static final LongAdder INVOCATIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder TOKEN_PANELS = new LongAdder();
    private static final LongAdder Q4_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder META_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder WEIGHT_VECTOR_DECODES = new LongAdder();
    private static final LongAdder WEIGHT_SCALAR_REUSES = new LongAdder();
    private static final LongAdder VECTOR_FMAS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();

    private KAIQ4KBatchVectorUnpackReuseKernel() { }

    static boolean available() {
        return KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= 256;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KVectorApiKernel.available()) {
            return "VECTOR_Q4_BASE_UNAVAILABLE:" + KAIQ4KVectorApiKernel.status();
        }
        if (KAIQ4KVectorApiKernel.vectorBits() < 256) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_Q4K_PREFILL_N16_VECTOR_UNPACK_REUSE";
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        float[] vectorsByColumn, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectorsByColumn, batch, outputs, true);
    }

    static void dotRowsForProbe(MemorySegment source, int fromRow, int toRow, int cols,
                                float[] vectorsByColumn, int batch, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, vectorsByColumn, batch, outputs, false);
    }

    private static void dotRowsInternal(MemorySegment source, int fromRow, int toRow, int cols,
                                        float[] vectorsByColumn, int batch, float[][] outputs,
                                        boolean requireProductionAvailability) {
        if (requireProductionAvailability && !available()) {
            throw new IllegalStateException("Q4_K N16 vector-unpack prompt kernel unavailable: " + status());
        }
        if (source == null || batch <= 0 || vectorsByColumn == null
                || vectorsByColumn.length < Math.multiplyExact(cols, batch)
                || outputs == null || outputs.length < batch
                || fromRow < 0 || toRow < fromRow
                || (cols % KAIQ4_KCodec.BLOCK_ELEMENTS) != 0) {
            throw new IllegalArgumentException("invalid Q4_K N16 vector-unpack batch shape/range");
        }
        for (int b = 0; b < batch; b++) {
            if (outputs[b] == null || outputs[b].length < toRow) {
                throw new IllegalArgumentException("invalid Q4_K N16 vector-unpack output row");
            }
        }

        final long workerStart = System.nanoTime();
        final long rb = KAIQ4_KCodec.rowBytes(cols);
        final Scratch scratch = SCRATCH.get();
        final float[] laneScratch = scratch.lanes;
        final float[] lowWeightScratch = scratch.lowWeights;
        final float[] highWeightScratch = scratch.highWeights;
        final byte[] meta = scratch.meta;

        long localPanels = 0L;
        long localQ4Loads = 0L;
        long localMetaLoads = 0L;
        long localWeightVectorDecodes = 0L;
        long localWeightScalarReuses = 0L;
        long localFmas = 0L;

        for (int row = fromRow; row < toRow; row++) {
            final long rowBase = Math.multiplyExact((long) row, rb);
            for (int panel = 0; panel < batch; panel += TOKEN_PANEL) {
                final int remaining = Math.min(TOKEN_PANEL, batch - panel);
                final int n0 = Math.min(TOKEN_VECTOR, remaining);
                final int n1 = Math.max(0, remaining - TOKEN_VECTOR);
                final VectorMask<Float> m0 = FloatVector.SPECIES_256.indexInRange(0, n0);
                final VectorMask<Float> m1 = FloatVector.SPECIES_256.indexInRange(0, n1);
                FloatVector acc0 = FloatVector.zero(FloatVector.SPECIES_256);
                FloatVector acc1 = FloatVector.zero(FloatVector.SPECIES_256);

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
                        final int col0 = voff + sub0 * 32;
                        final int col1 = voff + sub1 * 32;

                        ByteVector packed = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qs + (long) group * 32L,
                                ByteOrder.LITTLE_ENDIAN);
                        localQ4Loads++;
                        ByteVector lowBytes = packed.and((byte) 0x0f);
                        ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4)
                                .and((byte) 0x0f);

                        // Vector-dequantize 64 weights once. The following token-lane
                        // loop only loads already-decoded float weights and broadcasts
                        // them across the N16 token panel.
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
                            int scratchOffset = part * FloatVector.SPECIES_256.length();
                            lowWeights.intoArray(lowWeightScratch, scratchOffset);
                            highWeights.intoArray(highWeightScratch, scratchOffset);
                            localWeightVectorDecodes += 2L;
                        }

                        for (int i = 0; i < 32; i++) {
                            final float weight0 = lowWeightScratch[i];
                            final float weight1 = highWeightScratch[i];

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
                            localWeightScalarReuses += 2L;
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
        Q4_SEGMENT_VECTOR_LOADS.add(localQ4Loads);
        META_SEGMENT_VECTOR_LOADS.add(localMetaLoads);
        WEIGHT_VECTOR_DECODES.add(localWeightVectorDecodes);
        WEIGHT_SCALAR_REUSES.add(localWeightScalarReuses);
        VECTOR_FMAS.add(localFmas);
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
        WEIGHT_VECTOR_DECODES.reset(); WEIGHT_SCALAR_REUSES.reset();
        VECTOR_FMAS.reset(); WORKER_NANOS.reset();
    }
    static long invocations() { return INVOCATIONS.sum(); }
    static long rows() { return ROWS.sum(); }
    static long tokenPanels() { return TOKEN_PANELS.sum(); }
    static long q4SegmentVectorLoads() { return Q4_SEGMENT_VECTOR_LOADS.sum(); }
    static long metaSegmentVectorLoads() { return META_SEGMENT_VECTOR_LOADS.sum(); }
    static long weightVectorDecodes() { return WEIGHT_VECTOR_DECODES.sum(); }
    static long weightScalarReuses() { return WEIGHT_SCALAR_REUSES.sum(); }
    static long vectorFmas() { return VECTOR_FMAS.sum(); }
    static long workerNanos() { return WORKER_NANOS.sum(); }
}
