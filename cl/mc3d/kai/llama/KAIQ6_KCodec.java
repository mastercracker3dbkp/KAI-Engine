package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.AtomicLong;

/** CPU codec compatible with ggml block_q6_K (QK_K=256, 210 bytes). */
final class KAIQ6_KCodec {
    static final int BLOCK_ELEMENTS = 256;
    static final int BLOCK_BYTES = 210;
    private static final ValueLayout.OfByte SEG_BYTE = ValueLayout.JAVA_BYTE;
    private static final ValueLayout.OfShort SEG_LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    /** V6.32.0 real-model selectable Q6_K decode kernels. */
    enum DecodeMode { F32, FMA4, MEMORYSEGMENT_F32_ROW, MEMORYSEGMENT_F32_ROW_V6213_RECOVERY, Q8, VECTOR_Q8_1RED, MEMORYSEGMENT_Q8_1RED, MEMORYSEGMENT_Q8_B8873 }

    private static final String REQUESTED_MODE = requestedModeProperty();
    private static volatile DecodeMode ACTIVE_MODE = initialMode();
    private static volatile boolean AUTOTUNED = !"AUTO".equals(REQUESTED_MODE);

    /**
     * V6.32.0: V6.32.0 proved that forcing the V6.32.0 class identity for
     * every AUTO profile hit can be substantially worse when HotSpot compiles
     * that identity into a high-allocation Vector API shape.  AUTO therefore
     * keeps the measured regular F32-row winner by default.  The recovery class
     * remains available as an independent physical failover identity and this
     * legacy property is retained as an explicit opt-in only.
     */
    private static final boolean BEST_HISTORY_V6213_PRODUCTION = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q6k.bestHistoryV6213Production", "false"));
    private static final ThreadLocal<KAIQ8_KActivation> Q8_SCRATCH =
            ThreadLocal.withInitial(KAIQ8_KActivation::new);
    private static final AtomicLong Q8_QUANTIZE_CALLS = new AtomicLong();
    private static final AtomicLong Q8_QUANTIZE_NANOS = new AtomicLong();
    // 256 signed scale-byte values x 64 unsigned Q6 codes. 32 KiB and hot.
    private static final short[] SCALE_Q6 = buildScaleQ6Table();

    private KAIQ6_KCodec() {}

    private static short[] buildScaleQ6Table() {
        short[] table = new short[256 * 64];
        for (int scaleBits = 0; scaleBits < 256; scaleBits++) {
            int scale = (byte) scaleBits;
            int base = scaleBits << 6;
            for (int code = 0; code < 64; code++) {
                table[base | code] = (short) (scale * (code - 32));
            }
        }
        return table;
    }

    private static String requestedModeProperty() {
        String explicit = System.getProperty("kai.cpu.q6k.mode");
        if (explicit != null && !explicit.isBlank()) {
            String normalized = explicit.trim().toUpperCase(java.util.Locale.ROOT);
            return switch (normalized) {
                case "AUTO" -> "AUTO";
                case "F32", "SCALAR", "PACKED", "4WAY" -> "F32";
                case "FMA", "FMA4", "4ACC", "V62011" -> "FMA4";
                case "MEMORYSEGMENT_F32_ROW", "MEMORY_SEGMENT_F32_ROW", "MS_F32_ROW", "F32_ROW", "LLAMA3_F32", "V6211" -> "MEMORYSEGMENT_F32_ROW";
                case "MEMORYSEGMENT_F32_ROW_V6213_RECOVERY", "MS_F32_ROW_V6213", "F32_ROW_V6213", "V6213_RECOVERY", "BEST_HISTORY_Q6" -> "MEMORYSEGMENT_F32_ROW_V6213_RECOVERY";
                case "Q8", "Q8K", "Q8_K", "Q6Q8", "Q6_K_X_Q8_K", "V62010" -> "Q8";
                case "VECTOR_Q8_1RED", "AVX2_Q8_1RED", "Q6_AVX2", "Q6_1RED", "1RED", "V62039" -> "VECTOR_Q8_1RED";
                case "MEMORYSEGMENT_Q8_1RED", "MEMORY_SEGMENT_Q8_1RED", "SEGMENT_Q8_1RED", "MS_Q8_1RED", "V62048" -> "MEMORYSEGMENT_Q8_1RED";
                case "MEMORYSEGMENT_Q8_B8873", "MS_Q8_B8873", "B8873", "ZEROPOINT_SUM16", "V62059" -> "MEMORYSEGMENT_Q8_B8873";
                default -> throw new IllegalArgumentException(
                        "Unsupported kai.cpu.q6k.mode=" + explicit
                        + " (expected auto|f32|fma4|memorysegment_f32_row|memorysegment_f32_row_v6213_recovery|q8|vector_q8_1red|memorysegment_q8_1red|memorysegment_q8_b8873)");
            };
        }
        if (Boolean.parseBoolean(System.getProperty("kai.cpu.q6k.q8", "false"))) return "Q8";
        String legacyFma = System.getProperty("kai.cpu.kquant.fma");
        if (legacyFma != null && !Boolean.parseBoolean(legacyFma)) return "F32";
        return "AUTO";
    }

    private static DecodeMode initialMode() {
        return switch (REQUESTED_MODE) {
            case "F32" -> DecodeMode.F32;
            case "MEMORYSEGMENT_F32_ROW" -> DecodeMode.MEMORYSEGMENT_F32_ROW;
            case "MEMORYSEGMENT_F32_ROW_V6213_RECOVERY" -> DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY;
            case "Q8" -> DecodeMode.Q8;
            case "VECTOR_Q8_1RED" -> DecodeMode.VECTOR_Q8_1RED;
            case "MEMORYSEGMENT_Q8_1RED" -> DecodeMode.MEMORYSEGMENT_Q8_1RED;
            case "MEMORYSEGMENT_Q8_B8873" -> DecodeMode.MEMORYSEGMENT_Q8_B8873;
            case "FMA4" -> DecodeMode.FMA4;
            default -> Boolean.parseBoolean(System.getProperty("kai.cpu.kquant.fma", "true"))
                    ? DecodeMode.FMA4 : DecodeMode.F32;
        };
    }

    static String requestedDecodeMode() { return REQUESTED_MODE; }
    static boolean autoDecodeMode() { return "AUTO".equals(REQUESTED_MODE); }
    static boolean bestHistoryV6213ProductionPromotionEnabled() { return BEST_HISTORY_V6213_PRODUCTION; }
    static DecodeMode activeDecodeMode() { return ACTIVE_MODE; }
    static boolean q8DecodeEnabled() { return ACTIVE_MODE == DecodeMode.Q8; }
    static boolean memorySegmentF32RowV6213RecoveryDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY
                && KAIQ6KMemorySegmentF32RowV6213Kernel.available();
    }
    static boolean memorySegmentF32RowDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW
                && KAIQ6KMemorySegmentF32RowKernel.available();
    }
    static boolean vectorQ8OneReduceDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.VECTOR_Q8_1RED
                && KAIQ6KVectorQ8OneReduceKernel.available();
    }
    static boolean memorySegmentQ8OneReduceDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_1RED
                && KAIQ6KMemorySegmentQ8OneReduceKernel.available();
    }
    static boolean memorySegmentQ8B8873DecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_B8873
                && KAIQ6KMemorySegmentQ8B8873Kernel.available();
    }
    static boolean fmaIlpDecodeEnabled() { return ACTIVE_MODE == DecodeMode.FMA4; }

    static void setBenchmarkDecodeMode(DecodeMode mode) {
        ACTIVE_MODE = java.util.Objects.requireNonNull(mode, "mode");
    }

    static void selectAutotunedDecodeMode(DecodeMode mode) {
        if (autoDecodeMode()) {
            ACTIVE_MODE = productionMode(java.util.Objects.requireNonNull(mode, "mode"));
        }
        AUTOTUNED = true;
    }

    private static DecodeMode productionMode(DecodeMode mode) {
        if (BEST_HISTORY_V6213_PRODUCTION
                && mode == DecodeMode.MEMORYSEGMENT_F32_ROW) {
            return DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY;
        }
        return mode;
    }


    static String modeName(DecodeMode mode) {
        return switch (mode) {
            case MEMORYSEGMENT_Q8_B8873 -> "Q6_K_MEMORYSEGMENT_B8873_Q8_K_INT_DOT_AVX2_ZEROPOINT_SUM16";
            case MEMORYSEGMENT_F32_ROW_V6213_RECOVERY -> "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED_V6213_RECOVERY";
            case MEMORYSEGMENT_F32_ROW -> "Q6_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
            case MEMORYSEGMENT_Q8_1RED -> "Q6_K_MEMORYSEGMENT_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED";
            case VECTOR_Q8_1RED -> "Q6_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED";
            case Q8 -> "Q6_K_X_Q8_K_LLAMA_STYLE";
            case FMA4 -> "Q6_K_PACKED_4ACC_FMA";
            case F32 -> "Q6_K_PACKED_4WAY_F32";
        };
    }

    static String decodeKernelMode() {
        if (autoDecodeMode() && !AUTOTUNED) return "Q6_K_AUTO_PENDING_FMA4";
        if (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW_V6213_RECOVERY
                && !KAIQ6KMemorySegmentF32RowV6213Kernel.available()) {
            return modeName(DecodeMode.FMA4) + "_MEMORYSEGMENT_F32_V6213_RECOVERY_UNAVAILABLE_FALLBACK";
        }
        if (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW
                && !KAIQ6KMemorySegmentF32RowKernel.available()) {
            return modeName(DecodeMode.FMA4) + "_MEMORYSEGMENT_F32_UNAVAILABLE_FALLBACK";
        }
        if (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_B8873
                && !KAIQ6KMemorySegmentQ8B8873Kernel.available()) {
            return modeName(DecodeMode.FMA4) + "_B8873_MEMORYSEGMENT_UNAVAILABLE_FALLBACK";
        }
        if (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_1RED
                && !KAIQ6KMemorySegmentQ8OneReduceKernel.available()) {
            return modeName(DecodeMode.FMA4) + "_MEMORYSEGMENT_UNAVAILABLE_FALLBACK";
        }
        if (ACTIVE_MODE == DecodeMode.VECTOR_Q8_1RED
                && !KAIQ6KVectorQ8OneReduceKernel.available()) {
            return modeName(DecodeMode.FMA4) + "_VECTOR_UNAVAILABLE_FALLBACK";
        }
        return modeName(ACTIVE_MODE);
    }

    static float dotRowDecode(ByteBuffer source, int row, int cols, float[] vector) {
        return switch (ACTIVE_MODE) {
            case MEMORYSEGMENT_F32_ROW_V6213_RECOVERY -> KAIQ6KMemorySegmentF32RowV6213Kernel.available()
                    ? KAIQ6KMemorySegmentF32RowV6213Kernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : dotRowDecodeFma4(source, row, cols, vector);
            case MEMORYSEGMENT_F32_ROW -> KAIQ6KMemorySegmentF32RowKernel.available()
                    ? KAIQ6KMemorySegmentF32RowKernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : dotRowDecodeFma4(source, row, cols, vector);
            case MEMORYSEGMENT_Q8_B8873 -> KAIQ6KMemorySegmentQ8B8873Kernel.available()
                    ? KAIQ6KMemorySegmentQ8B8873Kernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, quantizeActivation(vector))
                    : dotRowDecodeFma4(source, row, cols, vector);
            case MEMORYSEGMENT_Q8_1RED -> KAIQ6KMemorySegmentQ8OneReduceKernel.available()
                    ? KAIQ6KMemorySegmentQ8OneReduceKernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, quantizeActivation(vector))
                    : dotRowDecodeFma4(source, row, cols, vector);
            case VECTOR_Q8_1RED -> KAIQ6KVectorQ8OneReduceKernel.available()
                    ? KAIQ6KVectorQ8OneReduceKernel.dotRow(
                            source, row, cols, quantizeActivation(vector))
                    : dotRowDecodeFma4(source, row, cols, vector);
            case Q8 -> dotRowQ8(source, row, cols, quantizeActivation(vector));
            case FMA4 -> dotRowDecodeFma4(source, row, cols, vector);
            case F32 -> dotRow(source, row, cols, vector);
        };
    }

    static long rowBytes(int cols) {
        if (cols <= 0 || cols % BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q6_K cols must be aligned to 256");
        }
        return Math.multiplyExact((long) cols / BLOCK_ELEMENTS, BLOCK_BYTES);
    }

    /**
     * Primary V6.32.0 F32-activation decode path and prompt-batch primitive.
     * It walks the physical Q6_K packing four logical groups at a time,
     * hoisting scale/dequantization work and avoiding division/modulo in the
     * 256-element hot loop. The optional Q8_K activation path remains behind
     * -Dkai.cpu.q6k.q8=true for further platform-specific benchmarking.
     */
    static float dotRow(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source; // absolute reads only; safe to share across row workers
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float sum = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            sum += dotBlockFloat(b, base + blk * BLOCK_BYTES,
                    vector, blk * BLOCK_ELEMENTS);
        }
        return sum;
    }


    /** V6.32.0 decode-only FMA/ILP kernel: four independent accumulation lanes. */
    static float dotRowDecodeFma4(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float sum = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            int off = base + blk * BLOCK_BYTES;
            int scales = off + 192;
            float d = Float.float16ToFloat(b.getShort(off + 208));
            int voff = blk * BLOCK_ELEMENTS;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int half = 0; half < 2; half++) {
                int qlBase = off + half * 64;
                int qhBase = off + 128 + half * 32;
                int idxBase = voff + half * 128;
                int scaleBase = half * 8;
                for (int pair = 0; pair < 2; pair++) {
                    float ds0 = d * b.get(scales + scaleBase + pair);
                    float ds1 = d * b.get(scales + scaleBase + 2 + pair);
                    float ds2 = d * b.get(scales + scaleBase + 4 + pair);
                    float ds3 = d * b.get(scales + scaleBase + 6 + pair);
                    int first = pair << 4;
                    int limit = first + 16;
                    for (int i = first; i < limit; i++) {
                        int lo0 = b.get(qlBase + i) & 0xff;
                        int lo1 = b.get(qlBase + 32 + i) & 0xff;
                        int hi = b.get(qhBase + i) & 0xff;
                        int q0 = ((lo0 & 15) | ((hi & 3) << 4)) - 32;
                        int q1 = ((lo1 & 15) | (((hi >>> 2) & 3) << 4)) - 32;
                        int q2 = ((lo0 >>> 4) | (((hi >>> 4) & 3) << 4)) - 32;
                        int q3 = ((lo1 >>> 4) | (((hi >>> 6) & 3) << 4)) - 32;
                        s0 = Math.fma(ds0 * q0, vector[idxBase + i], s0);
                        s1 = Math.fma(ds1 * q1, vector[idxBase + 32 + i], s1);
                        s2 = Math.fma(ds2 * q2, vector[idxBase + 64 + i], s2);
                        s3 = Math.fma(ds3 * q3, vector[idxBase + 96 + i], s3);
                    }
                }
            }
            sum += (s0 + s1) + (s2 + s3);
        }
        return sum;
    }

    /**
     * llama.cpp-style decode preparation: K-quants convert the F32 activation
     * to Q8_K once, then all Q6_K rows consume that packed activation.
     */
    static KAIQ8_KActivation quantizeActivation(float[] vector) {
        long start = System.nanoTime();
        KAIQ8_KActivation activation = Q8_SCRATCH.get();
        activation.quantize(vector);
        Q8_QUANTIZE_CALLS.incrementAndGet();
        Q8_QUANTIZE_NANOS.addAndGet(System.nanoTime() - start);
        return activation;
    }

    /** Scalar Java port of the Q6_K x Q8_K dot-product contract. */
    static float dotRowQ8(
            ByteBuffer source,
            int row,
            int cols,
            KAIQ8_KActivation activation) {

        if (activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q6_K/Q8_K activation shape mismatch");
        }
        ByteBuffer b = source;
        byte[] q8 = activation.quants();
        float[] d8s = activation.scales();
        int rb = Math.toIntExact(rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        int blocks = cols / BLOCK_ELEMENTS;
        float sum = 0.0f;

        for (int blk = 0; blk < blocks; blk++) {
            int off = rowBase + blk * BLOCK_BYTES;
            int scales = off + 192;
            float d6 = Float.float16ToFloat(b.getShort(off + 208));
            float d8 = d8s[blk];
            int actBase = blk * BLOCK_ELEMENTS;
            int blockSum = 0;

            // Mirrors the physical Q6_K packing used by ggml's generic
            // kernel. One qh byte carries the high 2 bits for FOUR quants,
            // so we read 2 ql bytes + 1 qh byte for four weights instead of
            // re-reading qh once per scalar element.
            for (int half = 0; half < 2; half++) {
                int qlBase = off + half * 64;
                int qhBase = off + 128 + half * 32;
                int idxBase = actBase + half * 128;
                int scaleBase = half * 8;
                for (int pair = 0; pair < 2; pair++) {
                    int sq0 = (b.get(scales + scaleBase + pair) & 0xff) << 6;
                    int sq1 = (b.get(scales + scaleBase + 2 + pair) & 0xff) << 6;
                    int sq2 = (b.get(scales + scaleBase + 4 + pair) & 0xff) << 6;
                    int sq3 = (b.get(scales + scaleBase + 6 + pair) & 0xff) << 6;
                    int first = pair << 4;
                    int limit = first + 16;
                    for (int i = first; i < limit; i++) {
                        int lo0 = b.get(qlBase + i) & 0xff;
                        int lo1 = b.get(qlBase + 32 + i) & 0xff;
                        int hi = b.get(qhBase + i) & 0xff;
                        int c0 = (lo0 & 15) | ((hi & 3) << 4);
                        int c1 = (lo1 & 15) | (((hi >>> 2) & 3) << 4);
                        int c2 = (lo0 >>> 4) | (((hi >>> 4) & 3) << 4);
                        int c3 = (lo1 >>> 4) | (((hi >>> 6) & 3) << 4);
                        blockSum += SCALE_Q6[sq0 | c0] * q8[idxBase + i];
                        blockSum += SCALE_Q6[sq1 | c1] * q8[idxBase + 32 + i];
                        blockSum += SCALE_Q6[sq2 | c2] * q8[idxBase + 64 + i];
                        blockSum += SCALE_Q6[sq3 | c3] * q8[idxBase + 96 + i];
                    }
                }
            }
            sum += (d6 * d8) * blockSum;
        }
        return sum;
    }

    /** Literal dequantized-Q8 reference used only by the V6.32.0 probe. */
    static float dotRowQ8Reference(
            ByteBuffer source,
            int row,
            int cols,
            KAIQ8_KActivation activation) {
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        float sum = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            int off = rowBase + blk * BLOCK_BYTES;
            int ql = off;
            int qh = off + 128;
            int scales = off + 192;
            float d6 = Float.float16ToFloat(b.getShort(off + 208));
            float d8 = activation.scale(blk);
            int actBase = blk * BLOCK_ELEMENTS;
            for (int idx = 0; idx < BLOCK_ELEMENTS; idx++) {
                int g = idx >>> 5;
                int i = idx & 31;
                int qlSrc = ql + (g >>> 2) * 64 + (g & 1) * 32 + i;
                int low = ((b.get(qlSrc) & 0xff) >>> ((g & 3) >= 2 ? 4 : 0)) & 15;
                int high = ((b.get(qh + (g >>> 2) * 32 + i) & 0xff) >>> ((g & 3) << 1)) & 3;
                int q6 = (low | (high << 4)) - 32;
                int scale = b.get(scales + (idx >>> 4));
                float weight = d6 * scale * q6;
                float value = d8 * activation.quant(actBase + idx);
                sum += weight * value;
            }
        }
        return sum;
    }

    /** V6.32.0 batched Q6_K row product with one packed-weight scan. */
    static void dotRowBatch(
            ByteBuffer source,
            int row,
            int cols,
            float[][] vectors,
            float[][] outputs,
            float[] sums,
            float[] blockSums) {

        if (vectors.length == 0 || sums.length < vectors.length
                || blockSums.length < vectors.length) {
            throw new IllegalArgumentException("invalid Q6_K batch scratch");
        }
        java.util.Arrays.fill(sums, 0, vectors.length, 0.0f);
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, vectors.length, 0.0f);
            int off = base + blk * BLOCK_BYTES;
            int ql = off;
            int qh = off + 128;
            int scales = off + 192;
            float d = Float.float16ToFloat(b.getShort(off + 208));

            for (int g = 0; g < 8; g++) {
                int qlBase = ql + (g >>> 2) * 64 + (g & 1) * 32;
                int qhBase = qh + (g >>> 2) * 32;
                int lowShift = (g & 3) >= 2 ? 4 : 0;
                int highShift = (g & 3) << 1;
                int groupBase = g << 5;
                float ds0 = d * b.get(scales + (g << 1));
                float ds1 = d * b.get(scales + (g << 1) + 1);
                for (int i = 0; i < 32; i++) {
                    int low = ((b.get(qlBase + i) & 0xff) >>> lowShift) & 15;
                    int high = ((b.get(qhBase + i) & 0xff) >>> highShift) & 3;
                    int q = (low | (high << 4)) - 32;
                    float weight = (i < 16 ? ds0 : ds1) * q;
                    int col = blk * BLOCK_ELEMENTS + groupBase + i;
                    for (int v = 0; v < vectors.length; v++) {
                        blockSums[v] += weight * vectors[v][col];
                    }
                }
            }
            for (int v = 0; v < vectors.length; v++) sums[v] += blockSums[v];
        }
        for (int v = 0; v < vectors.length; v++) outputs[v][row] = sums[v];
    }

    /** V6.32.0 column-major prompt layout variant. */
    static void dotRowBatchTransposed(
            ByteBuffer source,
            int row,
            int cols,
            float[] vectorsByColumn,
            int batch,
            float[][] outputs,
            float[] sums,
            float[] blockSums) {

        if (batch <= 0 || sums.length < batch || blockSums.length < batch
                || vectorsByColumn.length < Math.multiplyExact(cols, batch)) {
            throw new IllegalArgumentException("invalid Q6_K transposed batch");
        }
        java.util.Arrays.fill(sums, 0, batch, 0.0f);
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, batch, 0.0f);
            int off = base + blk * BLOCK_BYTES;
            int ql = off;
            int qh = off + 128;
            int scales = off + 192;
            float d = Float.float16ToFloat(b.getShort(off + 208));

            for (int g = 0; g < 8; g++) {
                int qlBase = ql + (g >>> 2) * 64 + (g & 1) * 32;
                int qhBase = qh + (g >>> 2) * 32;
                int lowShift = (g & 3) >= 2 ? 4 : 0;
                int highShift = (g & 3) << 1;
                int groupBase = g << 5;
                float ds0 = d * b.get(scales + (g << 1));
                float ds1 = d * b.get(scales + (g << 1) + 1);
                for (int i = 0; i < 32; i++) {
                    int low = ((b.get(qlBase + i) & 0xff) >>> lowShift) & 15;
                    int high = ((b.get(qhBase + i) & 0xff) >>> highShift) & 3;
                    int q = (low | (high << 4)) - 32;
                    float weight = (i < 16 ? ds0 : ds1) * q;
                    int xBase = (blk * BLOCK_ELEMENTS + groupBase + i) * batch;
                    for (int v = 0; v < batch; v++) {
                        blockSums[v] += weight * vectorsByColumn[xBase + v];
                    }
                }
            }
            for (int v = 0; v < batch; v++) sums[v] += blockSums[v];
        }
        for (int v = 0; v < batch; v++) outputs[v][row] = sums[v];
    }

    /** V6.32.0 MemorySegment scalar prompt path; no ByteBuffer bridge. */
    static void dotRowBatchTransposed(
            MemorySegment source,
            int row,
            int cols,
            float[] vectorsByColumn,
            int batch,
            float[][] outputs,
            float[] sums,
            float[] blockSums) {

        if (source == null || batch <= 0 || sums.length < batch || blockSums.length < batch
                || vectorsByColumn.length < Math.multiplyExact(cols, batch)) {
            throw new IllegalArgumentException("invalid Q6_K MemorySegment transposed batch");
        }
        java.util.Arrays.fill(sums, 0, batch, 0.0f);
        long rb = rowBytes(cols);
        long base = Math.multiplyExact((long) row, rb);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, batch, 0.0f);
            long off = base + (long) blk * BLOCK_BYTES;
            long ql = off;
            long qh = off + 128L;
            long scales = off + 192L;
            float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + 208L));

            for (int g = 0; g < 8; g++) {
                long qlBase = ql + (long) (g >>> 2) * 64L + (long) (g & 1) * 32L;
                long qhBase = qh + (long) (g >>> 2) * 32L;
                int lowShift = (g & 3) >= 2 ? 4 : 0;
                int highShift = (g & 3) << 1;
                int groupBase = g << 5;
                float ds0 = d * source.get(SEG_BYTE, scales + (long) (g << 1));
                float ds1 = d * source.get(SEG_BYTE, scales + (long) (g << 1) + 1L);
                for (int i = 0; i < 32; i++) {
                    int low = ((source.get(SEG_BYTE, qlBase + i) & 0xff) >>> lowShift) & 15;
                    int high = ((source.get(SEG_BYTE, qhBase + i) & 0xff) >>> highShift) & 3;
                    int q = (low | (high << 4)) - 32;
                    float weight = (i < 16 ? ds0 : ds1) * q;
                    int xBase = (blk * BLOCK_ELEMENTS + groupBase + i) * batch;
                    for (int v = 0; v < batch; v++) {
                        blockSums[v] += weight * vectorsByColumn[xBase + v];
                    }
                }
            }
            for (int v = 0; v < batch; v++) sums[v] += blockSums[v];
        }
        for (int v = 0; v < batch; v++) outputs[v][row] = sums[v];
    }

    static void dequantizeRow(MemorySegment source, int row, int cols, float[] out, int outOffset) {
        if (source == null) throw new IllegalArgumentException("source");
        long rb = rowBytes(cols);
        long base = Math.multiplyExact((long) row, rb);
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            decodeBlock(source, base + (long) blk * BLOCK_BYTES,
                    out, outOffset + blk * BLOCK_ELEMENTS);
        }
    }

    /** V6.32.0: dequantize only a contiguous column range for matrix-wide GPU packing. */
    static void dequantizeRowRange(
            ByteBuffer source, int row, int cols, int startCol, int elements,
            float[] out, int outOffset, float[] blockScratch) {
        if (source == null) throw new IllegalArgumentException("source");
        if (startCol < 0 || elements < 0 || startCol + elements > cols) {
            throw new IllegalArgumentException("dequantize range out of bounds");
        }
        if (outOffset < 0 || outOffset + elements > out.length) {
            throw new IllegalArgumentException("output range out of bounds");
        }
        if (blockScratch == null || blockScratch.length < BLOCK_ELEMENTS) {
            throw new IllegalArgumentException("blockScratch must hold one quant block");
        }
        if (elements == 0) return;

        ByteBuffer b = source;
        int rowBytes = Math.toIntExact(rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rowBytes);
        int firstBlock = startCol / BLOCK_ELEMENTS;
        int lastBlock = (startCol + elements - 1) / BLOCK_ELEMENTS;
        int rangeEnd = startCol + elements;
        for (int blk = firstBlock; blk <= lastBlock; blk++) {
            decodeBlock(b, rowBase + blk * BLOCK_BYTES, blockScratch, 0);
            int blockStart = blk * BLOCK_ELEMENTS;
            int copyStart = Math.max(startCol, blockStart);
            int copyEnd = Math.min(rangeEnd, blockStart + BLOCK_ELEMENTS);
            int len = copyEnd - copyStart;
            System.arraycopy(
                    blockScratch, copyStart - blockStart,
                    out, outOffset + copyStart - startCol, len);
        }
    }

    static void dequantizeRow(ByteBuffer source, int row, int cols, float[] out, int outOffset) {
        ByteBuffer b = source; // absolute reads only; safe to share across row workers
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            decodeBlock(b, base + blk * BLOCK_BYTES, out,
                    outOffset + blk * BLOCK_ELEMENTS);
        }
    }

    private static float dotBlockFloat(ByteBuffer b, int off, float[] v, int voff) {
        int scales = off + 192;
        float d = Float.float16ToFloat(b.getShort(off + 208));
        float sum = 0.0f;
        for (int half = 0; half < 2; half++) {
            int qlBase = off + half * 64;
            int qhBase = off + 128 + half * 32;
            int idxBase = voff + half * 128;
            int scaleBase = half * 8;
            for (int pair = 0; pair < 2; pair++) {
                float ds0 = d * b.get(scales + scaleBase + pair);
                float ds1 = d * b.get(scales + scaleBase + 2 + pair);
                float ds2 = d * b.get(scales + scaleBase + 4 + pair);
                float ds3 = d * b.get(scales + scaleBase + 6 + pair);
                int first = pair << 4;
                int limit = first + 16;
                for (int i = first; i < limit; i++) {
                    int lo0 = b.get(qlBase + i) & 0xff;
                    int lo1 = b.get(qlBase + 32 + i) & 0xff;
                    int hi = b.get(qhBase + i) & 0xff;
                    int q0 = ((lo0 & 15) | ((hi & 3) << 4)) - 32;
                    int q1 = ((lo1 & 15) | (((hi >>> 2) & 3) << 4)) - 32;
                    int q2 = ((lo0 >>> 4) | (((hi >>> 4) & 3) << 4)) - 32;
                    int q3 = ((lo1 >>> 4) | (((hi >>> 6) & 3) << 4)) - 32;
                    sum += (ds0 * q0) * v[idxBase + i];
                    sum += (ds1 * q1) * v[idxBase + 32 + i];
                    sum += (ds2 * q2) * v[idxBase + 64 + i];
                    sum += (ds3 * q3) * v[idxBase + 96 + i];
                }
            }
        }
        return sum;
    }

    private static void decodeBlock(MemorySegment source, long off, float[] out, int dst) {
        long ql = off;
        long qh = off + 128L;
        long scales = off + 192L;
        float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + 208L));
        for (int g = 0; g < 8; g++) {
            long qlBase = ql + (long) (g >>> 2) * 64L + (long) (g & 1) * 32L;
            long qhBase = qh + (long) (g >>> 2) * 32L;
            int lowShift = (g & 3) >= 2 ? 4 : 0;
            int highShift = (g & 3) << 1;
            int groupBase = g << 5;
            float ds0 = d * source.get(SEG_BYTE, scales + (long) (g << 1));
            float ds1 = d * source.get(SEG_BYTE, scales + (long) (g << 1) + 1L);
            for (int i = 0; i < 32; i++) {
                int low = ((source.get(SEG_BYTE, qlBase + i) & 0xff) >>> lowShift) & 15;
                int high = ((source.get(SEG_BYTE, qhBase + i) & 0xff) >>> highShift) & 3;
                int q = (low | (high << 4)) - 32;
                out[dst + groupBase + i] = (i < 16 ? ds0 : ds1) * q;
            }
        }
    }

    private static void decodeBlock(ByteBuffer b, int off, float[] out, int dst) {
        int ql = off;
        int qh = off + 128;
        int scales = off + 192;
        float d = Float.float16ToFloat(b.getShort(off + 208));
        for (int g = 0; g < 8; g++) {
            int qlBase = ql + (g >>> 2) * 64 + (g & 1) * 32;
            int qhBase = qh + (g >>> 2) * 32;
            int lowShift = (g & 3) >= 2 ? 4 : 0;
            int highShift = (g & 3) << 1;
            int groupBase = g << 5;
            float ds0 = d * b.get(scales + (g << 1));
            float ds1 = d * b.get(scales + (g << 1) + 1);
            for (int i = 0; i < 32; i++) {
                int low = ((b.get(qlBase + i) & 0xff) >>> lowShift) & 15;
                int high = ((b.get(qhBase + i) & 0xff) >>> highShift) & 3;
                int q = (low | (high << 4)) - 32;
                out[dst + groupBase + i] = (i < 16 ? ds0 : ds1) * q;
            }
        }
    }

    static void resetStats() {
        Q8_QUANTIZE_CALLS.set(0L);
        Q8_QUANTIZE_NANOS.set(0L);
        if (KAIQ4KVectorApiKernel.moduleResolved()) {
            KAIQ6KVectorQ8OneReduceKernel.resetStats();
            KAIQ6KMemorySegmentQ8OneReduceKernel.resetStats();
            KAIQ6KMemorySegmentF32RowKernel.resetStats();
            KAIQ6KMemorySegmentF32RowV6213Kernel.resetStats();
            KAIQ6KMemorySegmentQ8B8873Kernel.resetStats();
        }
    }

    static Stats stats() {
        return new Stats(q8DecodeEnabled() || vectorQ8OneReduceDecodeEnabled()
                || memorySegmentQ8OneReduceDecodeEnabled() || memorySegmentQ8B8873DecodeEnabled(),
                Q8_QUANTIZE_CALLS.get(), Q8_QUANTIZE_NANOS.get());
    }

    record Stats(boolean q8Enabled, long quantizeCalls, long quantizeNanos) { }
}
