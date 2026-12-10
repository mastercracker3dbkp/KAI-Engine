package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.LongAdder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;

/**
 * V6.32.0 Q4_K prompt kernel using one Q8_K quantization per token/projection,
 * a single Q4 weight pass per batch-9 panel, packed AVX2 integer products and
 * one horizontal reduction per Q4_K block/token.
 *
 * Model weights remain in their original GGUF MemorySegment. No repack, JNI,
 * JNA, FFM Linker, native BLAS or GPU path is introduced.
 */
final class KAIQ4KBatchQ8K9OneReduceKernel {
    static final int TOKEN_PANEL = 9;
    private static final int BITS = 256;
    private static final int SHORT_PARTS = 2;
    private static final ValueLayout.OfShort LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;

    /** Caller-thread activation pool. Prepared batches are consumed completely
     * before the next projection reuses this pool. Worker threads only read it. */
    private static final class PrepareScratch {
        KAIQ8_KActivation[] activations = new KAIQ8_KActivation[TOKEN_PANEL];
        PrepareScratch() {
            for (int i = 0; i < activations.length; i++) activations[i] = new KAIQ8_KActivation();
        }
        void ensure(int batch) {
            if (activations.length >= batch) return;
            int old = activations.length;
            KAIQ8_KActivation[] grown = new KAIQ8_KActivation[Math.max(batch, old * 2)];
            System.arraycopy(activations, 0, grown, 0, old);
            for (int i = old; i < grown.length; i++) grown[i] = new KAIQ8_KActivation();
            activations = grown;
        }
    }
    private static final ThreadLocal<PrepareScratch> PREPARE_SCRATCH =
            ThreadLocal.withInitial(PrepareScratch::new);

    static final class PreparedBatch {
        private final KAIQ8_KActivation[] activations;
        private final int batch;
        private final int cols;
        PreparedBatch(KAIQ8_KActivation[] activations, int batch, int cols) {
            this.activations = activations;
            this.batch = batch;
            this.cols = cols;
        }
        KAIQ8_KActivation activation(int token) { return activations[token]; }
        int batch() { return batch; }
        int cols() { return cols; }
    }

    private static final LongAdder PREPARE_CALLS = new LongAdder();
    private static final LongAdder ACTIVATION_QUANTIZATIONS = new LongAdder();
    private static final LongAdder QUANTIZE_NANOS = new LongAdder();
    private static final LongAdder INVOCATIONS = new LongAdder();
    private static final LongAdder ROWS = new LongAdder();
    private static final LongAdder TOKEN_PANELS = new LongAdder();
    private static final LongAdder Q4_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder Q8_SEGMENT_VECTOR_LOADS = new LongAdder();
    private static final LongAdder INTEGER_PRODUCTS = new LongAdder();
    private static final LongAdder SCALED_VECTOR_ACCUMULATIONS = new LongAdder();
    private static final LongAdder HORIZONTAL_REDUCTIONS = new LongAdder();
    private static final LongAdder WORKER_NANOS = new LongAdder();

    private KAIQ4KBatchQ8K9OneReduceKernel() { }

    static boolean available() {
        return KAIQ4KMemorySegmentQ8OneReduceKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() >= BITS;
    }

    static String status() {
        if (!KAIQ4KVectorApiKernel.moduleResolved()) return "VECTOR_MODULE_UNRESOLVED";
        if (!KAIQ4KMemorySegmentQ8OneReduceKernel.available()) {
            return "BASE_MEMORYSEGMENT_Q4_Q8_1RED_UNAVAILABLE:"
                    + KAIQ4KMemorySegmentQ8OneReduceKernel.status();
        }
        if (KAIQ4KVectorApiKernel.vectorBits() < BITS) return "VECTOR_WIDTH_BELOW_256";
        return "READY_JAVA25_Q4K_PREFILL_Q8_K_BATCH9_PACKED_AVX2_1RED";
    }

    static PreparedBatch prepare(float[][] vectors, int batch, int cols) {
        return prepareInternal(vectors, batch, cols, true);
    }

    static PreparedBatch prepareForProbe(float[][] vectors, int batch, int cols) {
        return prepareInternal(vectors, batch, cols, false);
    }

    private static PreparedBatch prepareInternal(float[][] vectors, int batch, int cols,
                                                 boolean requireProductionAvailability) {
        if (requireProductionAvailability && !available()) {
            throw new IllegalStateException("Q4_K prefill Q8_K batch9 unavailable: " + status());
        }
        if (!KAIQ4KVectorApiKernel.moduleResolved()) {
            throw new IllegalStateException("Q4_K prefill Q8_K batch9 Vector API module unresolved");
        }
        if (vectors == null || batch <= 0 || vectors.length < batch
                || cols <= 0 || (cols % KAIQ4_KCodec.BLOCK_ELEMENTS) != 0) {
            throw new IllegalArgumentException("invalid Q4_K Q8_K prefill batch shape");
        }
        PrepareScratch scratch = PREPARE_SCRATCH.get();
        scratch.ensure(batch);
        long start = System.nanoTime();
        for (int b = 0; b < batch; b++) {
            if (vectors[b] == null || vectors[b].length < cols) {
                throw new IllegalArgumentException("invalid Q4_K Q8_K prefill token vector");
            }
            scratch.activations[b].quantize(vectors[b]);
        }
        QUANTIZE_NANOS.add(System.nanoTime() - start);
        PREPARE_CALLS.increment();
        ACTIVATION_QUANTIZATIONS.add(batch);
        return new PreparedBatch(scratch.activations, batch, cols);
    }

    static void dotRows(MemorySegment source, int fromRow, int toRow, int cols,
                        PreparedBatch prepared, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, prepared, outputs, true);
    }

    static void dotRowsForProbe(MemorySegment source, int fromRow, int toRow, int cols,
                                PreparedBatch prepared, float[][] outputs) {
        dotRowsInternal(source, fromRow, toRow, cols, prepared, outputs, false);
    }

    private static void dotRowsInternal(MemorySegment source, int fromRow, int toRow, int cols,
                                        PreparedBatch prepared, float[][] outputs,
                                        boolean requireProductionAvailability) {
        if (requireProductionAvailability && !available()) {
            throw new IllegalStateException("Q4_K prefill Q8_K batch9 unavailable: " + status());
        }
        if (!KAIQ4KVectorApiKernel.moduleResolved()) {
            throw new IllegalStateException("Q4_K prefill Q8_K batch9 Vector API module unresolved");
        }
        if (source == null || prepared == null || prepared.cols() != cols
                || outputs == null || outputs.length < prepared.batch()
                || fromRow < 0 || toRow < fromRow) {
            throw new IllegalArgumentException("invalid Q4_K Q8_K prefill row range/shape");
        }
        for (int b = 0; b < prepared.batch(); b++) {
            if (outputs[b] == null || outputs[b].length < toRow) {
                throw new IllegalArgumentException("invalid Q4_K Q8_K prefill output");
            }
        }

        final long workerStart = System.nanoTime();
        final int batch = prepared.batch();
        final long rb = KAIQ4_KCodec.rowBytes(cols);
        long localPanels = 0L;
        long localQ4Loads = 0L;
        long localQ8Loads = 0L;
        long localProducts = 0L;
        long localScaledAccums = 0L;
        long localReductions = 0L;

        for (int row = fromRow; row < toRow; row++) {
            final long rowBase = Math.multiplyExact((long) row, rb);
            for (int panel = 0; panel < batch; panel += TOKEN_PANEL) {
                final int n = Math.min(TOKEN_PANEL, batch - panel);
                float t0=0f,t1=0f,t2=0f,t3=0f,t4=0f,t5=0f,t6=0f,t7=0f,t8=0f;

                for (int blk = 0; blk < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; blk++) {
                    final long off = rowBase + (long) blk * KAIQ4_KCodec.BLOCK_BYTES;
                    final float d = Float.float16ToFloat(source.get(LE_SHORT, off));
                    final float dmin = Float.float16ToFloat(source.get(LE_SHORT, off + 2L));
                    final long scales = off + 4L;
                    final long qs = off + 16L;
                    final int actBase = blk * KAIQ4_KCodec.BLOCK_ELEMENTS;
                    final int sumBase = blk * 8;

                    IntVector a0=IntVector.zero(IntVector.SPECIES_256), a1=IntVector.zero(IntVector.SPECIES_256),
                            a2=IntVector.zero(IntVector.SPECIES_256), a3=IntVector.zero(IntVector.SPECIES_256),
                            a4=IntVector.zero(IntVector.SPECIES_256), a5=IntVector.zero(IntVector.SPECIES_256),
                            a6=IntVector.zero(IntVector.SPECIES_256), a7=IntVector.zero(IntVector.SPECIES_256),
                            a8=IntVector.zero(IntVector.SPECIES_256);
                    int m0=0,m1=0,m2=0,m3=0,m4=0,m5=0,m6=0,m7=0,m8=0;

                    for (int group = 0; group < 4; group++) {
                        final int sub0 = group << 1;
                        final int sub1 = sub0 + 1;
                        final int sc0 = scale(source, scales, sub0);
                        final int mn0 = min(source, scales, sub0);
                        final int sc1 = scale(source, scales, sub1);
                        final int mn1 = min(source, scales, sub1);
                        final long qbase = qs + (long) group * 32L;
                        final long qa0 = actBase + (long) sub0 * 32L;
                        final long qa1 = actBase + (long) sub1 * 32L;

                        ByteVector packed = ByteVector.fromMemorySegment(
                                ByteVector.SPECIES_256, source, qbase, ByteOrder.LITTLE_ENDIAN);
                        ByteVector lowBytes = packed.and((byte) 0x0f);
                        ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0f);
                        localQ4Loads++;

                        for (int part = 0; part < SHORT_PARTS; part++) {
                            ShortVector lowQ = (ShortVector) lowBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            ShortVector highQ = (ShortVector) highBytes.convertShape(
                                    VectorOperators.ZERO_EXTEND_B2S, ShortVector.SPECIES_256, part);
                            if (n>0) a0=a0.add(scaledPair(lowQ,highQ,prepared.activation(panel).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>1) a1=a1.add(scaledPair(lowQ,highQ,prepared.activation(panel+1).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>2) a2=a2.add(scaledPair(lowQ,highQ,prepared.activation(panel+2).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>3) a3=a3.add(scaledPair(lowQ,highQ,prepared.activation(panel+3).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>4) a4=a4.add(scaledPair(lowQ,highQ,prepared.activation(panel+4).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>5) a5=a5.add(scaledPair(lowQ,highQ,prepared.activation(panel+5).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>6) a6=a6.add(scaledPair(lowQ,highQ,prepared.activation(panel+6).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>7) a7=a7.add(scaledPair(lowQ,highQ,prepared.activation(panel+7).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            if (n>8) a8=a8.add(scaledPair(lowQ,highQ,prepared.activation(panel+8).quantsSegment(),qa0,qa1,part,sc0,sc1));
                            localQ8Loads += 2L * n;
                            localProducts += 2L * n;
                            localScaledAccums += 2L * n;
                        }

                        if (n>0) m0 += minCorrection(prepared.activation(panel),sumBase,sub0,sub1,mn0,mn1);
                        if (n>1) m1 += minCorrection(prepared.activation(panel+1),sumBase,sub0,sub1,mn0,mn1);
                        if (n>2) m2 += minCorrection(prepared.activation(panel+2),sumBase,sub0,sub1,mn0,mn1);
                        if (n>3) m3 += minCorrection(prepared.activation(panel+3),sumBase,sub0,sub1,mn0,mn1);
                        if (n>4) m4 += minCorrection(prepared.activation(panel+4),sumBase,sub0,sub1,mn0,mn1);
                        if (n>5) m5 += minCorrection(prepared.activation(panel+5),sumBase,sub0,sub1,mn0,mn1);
                        if (n>6) m6 += minCorrection(prepared.activation(panel+6),sumBase,sub0,sub1,mn0,mn1);
                        if (n>7) m7 += minCorrection(prepared.activation(panel+7),sumBase,sub0,sub1,mn0,mn1);
                        if (n>8) m8 += minCorrection(prepared.activation(panel+8),sumBase,sub0,sub1,mn0,mn1);
                    }

                    if(n>0){KAIQ8_KActivation q=prepared.activation(panel);t0+=q.scale(blk)*(d*a0.reduceLanes(VectorOperators.ADD)-dmin*m0);localReductions++;}
                    if(n>1){KAIQ8_KActivation q=prepared.activation(panel+1);t1+=q.scale(blk)*(d*a1.reduceLanes(VectorOperators.ADD)-dmin*m1);localReductions++;}
                    if(n>2){KAIQ8_KActivation q=prepared.activation(panel+2);t2+=q.scale(blk)*(d*a2.reduceLanes(VectorOperators.ADD)-dmin*m2);localReductions++;}
                    if(n>3){KAIQ8_KActivation q=prepared.activation(panel+3);t3+=q.scale(blk)*(d*a3.reduceLanes(VectorOperators.ADD)-dmin*m3);localReductions++;}
                    if(n>4){KAIQ8_KActivation q=prepared.activation(panel+4);t4+=q.scale(blk)*(d*a4.reduceLanes(VectorOperators.ADD)-dmin*m4);localReductions++;}
                    if(n>5){KAIQ8_KActivation q=prepared.activation(panel+5);t5+=q.scale(blk)*(d*a5.reduceLanes(VectorOperators.ADD)-dmin*m5);localReductions++;}
                    if(n>6){KAIQ8_KActivation q=prepared.activation(panel+6);t6+=q.scale(blk)*(d*a6.reduceLanes(VectorOperators.ADD)-dmin*m6);localReductions++;}
                    if(n>7){KAIQ8_KActivation q=prepared.activation(panel+7);t7+=q.scale(blk)*(d*a7.reduceLanes(VectorOperators.ADD)-dmin*m7);localReductions++;}
                    if(n>8){KAIQ8_KActivation q=prepared.activation(panel+8);t8+=q.scale(blk)*(d*a8.reduceLanes(VectorOperators.ADD)-dmin*m8);localReductions++;}
                }

                if(n>0) outputs[panel][row]=t0;
                if(n>1) outputs[panel+1][row]=t1;
                if(n>2) outputs[panel+2][row]=t2;
                if(n>3) outputs[panel+3][row]=t3;
                if(n>4) outputs[panel+4][row]=t4;
                if(n>5) outputs[panel+5][row]=t5;
                if(n>6) outputs[panel+6][row]=t6;
                if(n>7) outputs[panel+7][row]=t7;
                if(n>8) outputs[panel+8][row]=t8;
                localPanels++;
            }
        }

        INVOCATIONS.increment();
        ROWS.add(toRow-fromRow);
        TOKEN_PANELS.add(localPanels);
        Q4_SEGMENT_VECTOR_LOADS.add(localQ4Loads);
        Q8_SEGMENT_VECTOR_LOADS.add(localQ8Loads);
        INTEGER_PRODUCTS.add(localProducts);
        SCALED_VECTOR_ACCUMULATIONS.add(localScaledAccums);
        HORIZONTAL_REDUCTIONS.add(localReductions);
        WORKER_NANOS.add(System.nanoTime()-workerStart);
    }

    private static IntVector scaledPair(ShortVector lowQ, ShortVector highQ,
                                        MemorySegment q8, long a0, long a1, int part,
                                        int sc0, int sc1) {
        ByteVector lowActBytes = ByteVector.fromMemorySegment(
                ByteVector.SPECIES_256, q8, a0, ByteOrder.LITTLE_ENDIAN);
        ByteVector highActBytes = ByteVector.fromMemorySegment(
                ByteVector.SPECIES_256, q8, a1, ByteOrder.LITTLE_ENDIAN);
        ShortVector lowAct = (ShortVector) lowActBytes.convertShape(
                VectorOperators.B2S, ShortVector.SPECIES_256, part);
        ShortVector highAct = (ShortVector) highActBytes.convertShape(
                VectorOperators.B2S, ShortVector.SPECIES_256, part);
        ShortVector lowProduct = lowQ.mul(lowAct);
        ShortVector highProduct = highQ.mul(highAct);
        IntVector lowDot = ((IntVector) lowProduct.convertShape(
                VectorOperators.S2I, IntVector.SPECIES_256, 0))
                .add((IntVector) lowProduct.convertShape(
                        VectorOperators.S2I, IntVector.SPECIES_256, 1));
        IntVector highDot = ((IntVector) highProduct.convertShape(
                VectorOperators.S2I, IntVector.SPECIES_256, 0))
                .add((IntVector) highProduct.convertShape(
                        VectorOperators.S2I, IntVector.SPECIES_256, 1));
        return lowDot.mul(sc0).add(highDot.mul(sc1));
    }

    private static int minCorrection(KAIQ8_KActivation q, int sumBase,
                                     int sub0, int sub1, int mn0, int mn1) {
        int[] sums = q.sums32();
        return mn0 * sums[sumBase + sub0] + mn1 * sums[sumBase + sub1];
    }

    private static int scale(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(BYTE, s + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(BYTE, s + 8L + j) & 0xff;
        int lo = source.get(BYTE, s + j) & 0xff;
        return (md & 0x0f) | ((lo >> 2) & 0x30);
    }

    private static int min(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(BYTE, s + 4L + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(BYTE, s + 8L + j) & 0xff;
        int m = source.get(BYTE, s + 4L + j) & 0xff;
        return ((md >> 4) & 0x0f) | ((m >> 2) & 0x30);
    }

    static void resetStats() {
        PREPARE_CALLS.reset(); ACTIVATION_QUANTIZATIONS.reset(); QUANTIZE_NANOS.reset();
        INVOCATIONS.reset(); ROWS.reset(); TOKEN_PANELS.reset();
        Q4_SEGMENT_VECTOR_LOADS.reset(); Q8_SEGMENT_VECTOR_LOADS.reset();
        INTEGER_PRODUCTS.reset(); SCALED_VECTOR_ACCUMULATIONS.reset();
        HORIZONTAL_REDUCTIONS.reset(); WORKER_NANOS.reset();
    }
    static long prepareCalls(){return PREPARE_CALLS.sum();}
    static long activationQuantizations(){return ACTIVATION_QUANTIZATIONS.sum();}
    static long quantizeNanos(){return QUANTIZE_NANOS.sum();}
    static long invocations(){return INVOCATIONS.sum();}
    static long rows(){return ROWS.sum();}
    static long tokenPanels(){return TOKEN_PANELS.sum();}
    static long q4SegmentVectorLoads(){return Q4_SEGMENT_VECTOR_LOADS.sum();}
    static long q8SegmentVectorLoads(){return Q8_SEGMENT_VECTOR_LOADS.sum();}
    static long integerProducts(){return INTEGER_PRODUCTS.sum();}
    static long scaledVectorAccumulations(){return SCALED_VECTOR_ACCUMULATIONS.sum();}
    static long horizontalReductions(){return HORIZONTAL_REDUCTIONS.sum();}
    static long workerNanos(){return WORKER_NANOS.sum();}
}
