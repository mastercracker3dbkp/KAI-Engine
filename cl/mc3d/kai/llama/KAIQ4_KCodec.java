package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.AtomicLong;

/** CPU codec compatible with ggml block_q4_K (QK_K=256, 144 bytes). */
final class KAIQ4_KCodec {
    static final int BLOCK_ELEMENTS = 256;
    static final int BLOCK_BYTES = 144;
    private static final ValueLayout.OfByte SEG_BYTE = ValueLayout.JAVA_BYTE;
    private static final ValueLayout.OfShort SEG_LE_SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    /** V6.32.0 real-model selectable Q4_K decode kernels. */
    enum DecodeMode { SCALAR, FMA2, FMA4, Q8, FUSED2, FUSED4, WIDE64, VECTOR,
        MEMORYSEGMENT_F32_ROW, MEMORYSEGMENT_F32_LLAMA3_V2, MEMORYSEGMENT_F32_LLAMA3_V3, MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE,
        VECTOR_Q8, VECTOR_Q8_1RED, MEMORYSEGMENT_Q8_1RED,
        REPACK8, REPACK16_DIRECT, REPACK16_LOWREG, LLAMA_Q4_KX8 }

    private static final ThreadLocal<KAIQ8_KActivation> Q8_SCRATCH =
            ThreadLocal.withInitial(KAIQ8_KActivation::new);
    private static final AtomicLong Q8_QUANTIZE_CALLS = new AtomicLong();
    private static final AtomicLong Q8_QUANTIZE_NANOS = new AtomicLong();
    private static final AtomicLong FUSED_PROJECTIONS = new AtomicLong();
    private static final AtomicLong FUSED_ROWS = new AtomicLong();
    private static final AtomicLong WIDE_PROJECTIONS = new AtomicLong();
    private static final AtomicLong WIDE_ROWS = new AtomicLong();
    private static final AtomicLong WIDE_LOADS = new AtomicLong();
    private static final AtomicLong WIDE_PACKED_BYTES = new AtomicLong();

    private static final String REQUESTED_MODE = requestedModeProperty();
    private static volatile DecodeMode ACTIVE_MODE = initialMode();
    private static volatile boolean AUTOTUNED = !"AUTO".equals(REQUESTED_MODE);

    private KAIQ4_KCodec() {}

    private static String requestedModeProperty() {
        String explicit = System.getProperty("kai.cpu.q4k.mode");
        if (explicit != null && !explicit.isBlank()) {
            String normalized = explicit.trim().toUpperCase(java.util.Locale.ROOT);
            return switch (normalized) {
                case "AUTO" -> "AUTO";
                case "SCALAR", "LEGACY", "V62010" -> "SCALAR";
                case "FMA", "FMA2", "V62011" -> "FMA2";
                case "FMA4", "4ACC", "DUAL_BYTE", "V62017" -> "FMA4";
                case "Q8", "Q8K", "Q8_K", "Q4Q8", "Q4_K_X_Q8_K", "V62019" -> "Q8";
                case "FUSED2", "FUSE2", "2ROW", "FMA2_FUSED2", "V62020_2" -> "FUSED2";
                case "FUSED4", "FUSE4", "4ROW", "FMA2_FUSED4", "V62020", "V62020_4" -> "FUSED4";
                case "WIDE64", "WIDE", "GETLONG", "FMA2_WIDE64", "V62022" -> "WIDE64";
                case "VECTOR", "VECTOR_API", "INCUBATOR", "JDK_VECTOR", "V62024", "V62027" -> "VECTOR";
                case "MEMORYSEGMENT_F32_ROW", "MEMORY_SEGMENT_F32_ROW", "MS_F32_ROW", "F32_ROW", "LLAMA3_F32", "V6211" -> "MEMORYSEGMENT_F32_ROW";
                case "MEMORYSEGMENT_F32_LLAMA3_V2", "MS_F32_LLAMA3_V2", "LLAMA3_V2", "Q4_LLAMA3_V2", "V6216" -> "MEMORYSEGMENT_F32_LLAMA3_V2";
                case "MEMORYSEGMENT_F32_LLAMA3_V3", "MS_F32_LLAMA3_V3", "LLAMA3_V3", "Q4_LLAMA3_V3", "V6217" -> "MEMORYSEGMENT_F32_LLAMA3_V3";
                case "MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE", "MS_F32_LLAMA3_V4_WIDEBYTE", "LLAMA3_V4", "Q4_LLAMA3_V4", "V6218" -> "MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE";
                case "VECTOR_Q8", "PACKED_Q8", "PACKED_NATIVE_Q8", "AVX2_Q8", "HASWELL_Q8", "V62036", "V62037" -> "VECTOR_Q8";
                case "VECTOR_Q8_1RED", "PACKED_Q8_1RED", "AVX2_Q8_1RED", "HASWELL_Q8_1RED", "ONE_REDUCE", "1RED", "V62038" -> "VECTOR_Q8_1RED";
                case "MEMORYSEGMENT_Q8_1RED", "MEMORY_SEGMENT_Q8_1RED", "SEGMENT_Q8_1RED", "MS_Q8_1RED", "V62047" -> "MEMORYSEGMENT_Q8_1RED";
                case "REPACK8", "REPACK", "REPACK_8X8", "Q4_K_8X8", "VECTOR8X8", "BLOCKEXP", "REPACK16_BLOCKEXP", "V62028", "V62029", "V62030", "V62031", "V62032", "V62033" -> "REPACK8";
                case "REPACK16_DIRECT", "REPACK16_DIRECTPAIR", "DIRECTPAIR", "REPACK_DIRECTPAIR", "V62034" -> "REPACK16_DIRECT";
                case "REPACK16_LOWREG", "DIRECTPAIR_LOWREG", "LOWREG", "REPACK_LOWREG", "V62035" -> "REPACK16_LOWREG";
                case "LLAMA_Q4_KX8", "LLAMA_X8", "Q4_KX8", "Q4_K_X8", "GGML_Q4_KX8", "V62045" -> "LLAMA_Q4_KX8";
                default -> throw new IllegalArgumentException(
                        "Unsupported kai.cpu.q4k.mode=" + explicit
                        + " (expected auto|scalar|fma2|fma4|q8|fused2|fused4|wide64|vector|memorysegment_f32_row|memorysegment_f32_llama3_v2|memorysegment_f32_llama3_v3|memorysegment_f32_llama3_v4_widebyte|vector_q8|vector_q8_1red|memorysegment_q8_1red|repack8|repack16_directpair|repack16_lowreg|llama_q4_kx8)");
            };
        }
        String legacy = System.getProperty("kai.cpu.kquant.fma");
        if (legacy != null && !Boolean.parseBoolean(legacy)) return "SCALAR";
        return "AUTO";
    }

    private static DecodeMode initialMode() {
        return switch (REQUESTED_MODE) {
            case "FMA2" -> DecodeMode.FMA2;
            case "FMA4" -> DecodeMode.FMA4;
            case "Q8" -> DecodeMode.Q8;
            case "FUSED2" -> DecodeMode.FUSED2;
            case "FUSED4" -> DecodeMode.FUSED4;
            case "WIDE64" -> DecodeMode.WIDE64;
            case "VECTOR" -> DecodeMode.VECTOR;
            case "MEMORYSEGMENT_F32_ROW" -> DecodeMode.MEMORYSEGMENT_F32_ROW;
            case "MEMORYSEGMENT_F32_LLAMA3_V2" -> DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2;
            case "MEMORYSEGMENT_F32_LLAMA3_V3" -> DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3;
            case "MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE" -> DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE;
            case "VECTOR_Q8" -> DecodeMode.VECTOR_Q8;
            case "VECTOR_Q8_1RED" -> DecodeMode.VECTOR_Q8_1RED;
            case "MEMORYSEGMENT_Q8_1RED" -> DecodeMode.MEMORYSEGMENT_Q8_1RED;
            case "REPACK8" -> DecodeMode.REPACK8;
            case "REPACK16_DIRECT" -> DecodeMode.REPACK16_DIRECT;
            case "REPACK16_LOWREG" -> DecodeMode.REPACK16_LOWREG;
            case "LLAMA_Q4_KX8" -> DecodeMode.LLAMA_Q4_KX8;
            default -> DecodeMode.SCALAR; // safe baseline until real-model autotune
        };
    }

    static String requestedDecodeMode() { return REQUESTED_MODE; }
    static boolean autoDecodeMode() { return "AUTO".equals(REQUESTED_MODE); }
    static DecodeMode activeDecodeMode() { return ACTIVE_MODE; }
    static boolean fmaIlpDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.FMA2 || ACTIVE_MODE == DecodeMode.FMA4
                || ACTIVE_MODE == DecodeMode.FUSED2 || ACTIVE_MODE == DecodeMode.FUSED4
                || ACTIVE_MODE == DecodeMode.WIDE64;
    }
    static boolean q8DecodeEnabled() { return ACTIVE_MODE == DecodeMode.Q8; }
    static boolean wide64DecodeEnabled() { return ACTIVE_MODE == DecodeMode.WIDE64; }
    static boolean vectorApiDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.VECTOR
                && KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorApiKernel.available();
    }
    static boolean memorySegmentF32RowDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW
                && KAIQ4KMemorySegmentF32RowKernel.available();
    }
    static boolean memorySegmentF32Llama3V2DecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2
                && KAIQ4KMemorySegmentF32Llama3V2Kernel.available();
    }
    static boolean memorySegmentF32Llama3V3DecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3
                && KAIQ4KMemorySegmentF32Llama3V3Kernel.available();
    }
    static boolean memorySegmentF32Llama3V4WideByteDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                && KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available();
    }
    static boolean vectorQ8DecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.VECTOR_Q8
                && KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorQ8NativeKernel.available();
    }
    static boolean vectorQ8OneReduceDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.VECTOR_Q8_1RED
                && KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KVectorQ8OneReduceKernel.available();
    }
    static boolean memorySegmentQ8OneReduceDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_1RED
                && KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KMemorySegmentQ8OneReduceKernel.available();
    }
    static boolean anyVectorQ8DecodeEnabled() {
        return vectorQ8DecodeEnabled() || vectorQ8OneReduceDecodeEnabled()
                || memorySegmentQ8OneReduceDecodeEnabled();
    }
    static boolean llamaQ4KX8DecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.LLAMA_Q4_KX8
                && KAIQ4KVectorApiKernel.moduleResolved()
                && KAIQ4KLlamaX8VectorKernel.available();
    }
    static boolean sharedQ8DecodeEnabled() {
        return anyVectorQ8DecodeEnabled() || repack8x8DecodeEnabled()
                || llamaQ4KX8DecodeEnabled();
    }
    static boolean repack8x8DecodeEnabled() {
        return (ACTIVE_MODE == DecodeMode.REPACK8 || ACTIVE_MODE == DecodeMode.REPACK16_DIRECT || ACTIVE_MODE == DecodeMode.REPACK16_LOWREG)
                && KAIQ4K8x8RepackedMatrix.globallyEligible();
    }
    static boolean directPairRepackDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.REPACK16_DIRECT
                && KAIQ4K8x8RepackedMatrix.globallyEligible();
    }
    static boolean lowRegRepackDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.REPACK16_LOWREG
                && KAIQ4K8x8RepackedMatrix.globallyEligible();
    }
    static boolean vectorApiFallbackActive() {
        boolean vectorMode = ACTIVE_MODE == DecodeMode.VECTOR
                || ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW
                || ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2
                || ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3
                || ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE
                || ACTIVE_MODE == DecodeMode.VECTOR_Q8
                || ACTIVE_MODE == DecodeMode.VECTOR_Q8_1RED
                || ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_1RED
                || ACTIVE_MODE == DecodeMode.REPACK8
                || ACTIVE_MODE == DecodeMode.REPACK16_DIRECT
                || ACTIVE_MODE == DecodeMode.REPACK16_LOWREG
                || ACTIVE_MODE == DecodeMode.LLAMA_Q4_KX8;
        if (vectorMode && !KAIQ4KVectorApiKernel.moduleResolved()) return true;
        return (ACTIVE_MODE == DecodeMode.VECTOR && !KAIQ4KVectorApiKernel.available())
                || (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_ROW && !KAIQ4KMemorySegmentF32RowKernel.available())
                || (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V2 && !KAIQ4KMemorySegmentF32Llama3V2Kernel.available())
                || (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3 && !KAIQ4KMemorySegmentF32Llama3V3Kernel.available())
                || (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE && !KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available())
                || (ACTIVE_MODE == DecodeMode.VECTOR_Q8 && !KAIQ4KVectorQ8NativeKernel.available())
                || (ACTIVE_MODE == DecodeMode.VECTOR_Q8_1RED && !KAIQ4KVectorQ8OneReduceKernel.available())
                || (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_Q8_1RED && !KAIQ4KMemorySegmentQ8OneReduceKernel.available())
                || ((ACTIVE_MODE == DecodeMode.REPACK8 || ACTIVE_MODE == DecodeMode.REPACK16_DIRECT || ACTIVE_MODE == DecodeMode.REPACK16_LOWREG)
                && !KAIQ4K8x8RepackedMatrix.globallyEligible())
                || (ACTIVE_MODE == DecodeMode.LLAMA_Q4_KX8
                && !KAIQ4KLlamaX8VectorKernel.available());
    }
    static boolean fusedDecodeEnabled() {
        return ACTIVE_MODE == DecodeMode.FUSED2 || ACTIVE_MODE == DecodeMode.FUSED4;
    }
    static int fusedWidth() {
        return ACTIVE_MODE == DecodeMode.FUSED4 ? 4 : ACTIVE_MODE == DecodeMode.FUSED2 ? 2 : 1;
    }

    /** Package-private: used only by the synchronized CPU autotuner/probes. */
    static void setBenchmarkDecodeMode(DecodeMode mode) {
        ACTIVE_MODE = java.util.Objects.requireNonNull(mode, "mode");
    }

    static void selectAutotunedDecodeMode(DecodeMode mode) {
        if (autoDecodeMode()) ACTIVE_MODE = java.util.Objects.requireNonNull(mode, "mode");
        AUTOTUNED = true;
    }

    static String modeName(DecodeMode mode) {
        return switch (mode) {
            case LLAMA_Q4_KX8 -> "Q4_K_LLAMA_CPP_STYLE_X8_Q8_K_VECTOR_API_GEMV";
            case MEMORYSEGMENT_F32_ROW -> "Q4_K_MEMORYSEGMENT_F32_FLOATVECTOR_ROW_FMA_1RED";
            case MEMORYSEGMENT_F32_LLAMA3_V2 -> "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V2_B2F_SCALAR_FMA_1RED";
            case MEMORYSEGMENT_F32_LLAMA3_V3 -> "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V3_CASTSHAPE_BROADCAST_FMA_1RED";
            case MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE -> "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V4_BYTE256_B2F_SCALAR_FMA_1RED";
            case MEMORYSEGMENT_Q8_1RED -> "Q4_K_MEMORYSEGMENT_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED";
            case VECTOR_Q8_1RED -> "Q4_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2_1RED";
            case VECTOR_Q8 -> "Q4_K_VECTOR_API_PACKED_NATIVE_Q8_K_INT_DOT_AVX2";
            case REPACK16_LOWREG -> "Q4_K_VECTOR_API_REPACK_2X8_TILE_FUSED_DIRECTPAIR_LOWREG_STRIPE256_Q8_COMPACT_INT_ACC";
            case REPACK16_DIRECT -> "Q4_K_VECTOR_API_REPACK_2X8_TILE_FUSED_DIRECTPAIR_STRIPE256_Q8_COMPACT_PHASE_F32";
            case REPACK8 -> "Q4_K_VECTOR_API_REPACK_2X8_TILE_FUSED_BLOCKEXP_STRIPE256_Q8_COMPACT_INT_DOT";
            case VECTOR -> "Q4_K_VECTOR_API_PACKED_NATIVE_FMA";
            case WIDE64 -> "Q4_K_FMA2_WIDE64";
            case FUSED4 -> "Q4_K_FMA2_FUSED_4ROW";
            case FUSED2 -> "Q4_K_FMA2_FUSED_2ROW";
            case Q8 -> "Q4_K_X_Q8_K_PACKED_INT_DOT";
            case FMA4 -> "Q4_K_PACKED_DUAL_BYTE_4ACC_FMA";
            case FMA2 -> "Q4_K_PACKED_DUAL_NIBBLE_2ACC_FMA";
            case SCALAR -> "Q4_K_PACKED_SCALAR_V62010";
        };
    }

    static String decodeKernelMode() {
        if (ACTIVE_MODE == DecodeMode.MEMORYSEGMENT_F32_LLAMA3_V3
                && KAIQ4KMemorySegmentF32Llama3V3Kernel.recoveryActive()) {
            return "Q4_K_MEMORYSEGMENT_LLAMA3_F32_ROW_V3_RECOVERY_CASTSHAPE_BROADCAST_FMA_1RED";
        }
        if (autoDecodeMode() && !AUTOTUNED) {
            return "Q4_K_AUTO_PENDING_SCALAR_V62010";
        }
        if (vectorApiFallbackActive()) {
            return modeName(DecodeMode.FMA2) + "_VECTOR_UNAVAILABLE_FALLBACK";
        }
        return modeName(ACTIVE_MODE);
    }

    static float dotRowDecode(ByteBuffer source, int row, int cols, float[] vector) {
        return switch (ACTIVE_MODE) {
            // The x8 kernel requires matrix-level row grouping. Single-row callers
            // safely fall back to the certified direct Vector F32 path.
            case LLAMA_Q4_KX8 -> KAIQ4KVectorApiKernel.available()
                    ? dotRowDecodeVectorApi(source, row, cols, vector)
                    : dotRowDecodeFma2(source, row, cols, vector);
            case Q8 -> dotRowQ8(source, row, cols, quantizeActivation(vector));
            // MemorySegment is matrix-owned and cached by KAILlamaWeightMatrix.
            // Single-row/router callers do not create a segment per row; they
            // fall back to the certified ByteBuffer 1RED kernel instead.
            case MEMORYSEGMENT_F32_ROW -> KAIQ4KMemorySegmentF32RowKernel.available()
                    ? KAIQ4KMemorySegmentF32RowKernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            case MEMORYSEGMENT_F32_LLAMA3_V2 -> KAIQ4KMemorySegmentF32Llama3V2Kernel.available()
                    ? KAIQ4KMemorySegmentF32Llama3V2Kernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            case MEMORYSEGMENT_F32_LLAMA3_V3 -> KAIQ4KMemorySegmentF32Llama3V3Kernel.available()
                    ? KAIQ4KMemorySegmentF32Llama3V3Kernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            case MEMORYSEGMENT_F32_LLAMA3_V4_WIDEBYTE -> KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.available()
                    ? KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.dotRow(
                            MemorySegment.ofBuffer(source), row, cols, vector)
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            case MEMORYSEGMENT_Q8_1RED -> KAIQ4KVectorQ8OneReduceKernel.available()
                    ? KAIQ4KVectorQ8OneReduceKernel.dotRow(source, row, cols, quantizeActivation(vector))
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            case VECTOR_Q8_1RED -> KAIQ4KVectorQ8OneReduceKernel.available()
                    ? KAIQ4KVectorQ8OneReduceKernel.dotRow(source, row, cols, quantizeActivation(vector))
                    : (KAIQ4KVectorQ8NativeKernel.available()
                            ? KAIQ4KVectorQ8NativeKernel.dotRow(source, row, cols, quantizeActivation(vector))
                            : (KAIQ4KVectorApiKernel.available()
                                    ? dotRowDecodeVectorApi(source, row, cols, vector)
                                    : dotRowDecodeFma2(source, row, cols, vector)));
            case VECTOR_Q8 -> KAIQ4KVectorQ8NativeKernel.available()
                    ? KAIQ4KVectorQ8NativeKernel.dotRow(source, row, cols, quantizeActivation(vector))
                    : (KAIQ4KVectorApiKernel.available()
                            ? dotRowDecodeVectorApi(source, row, cols, vector)
                            : dotRowDecodeFma2(source, row, cols, vector));
            // Fused modes are dispatched matrix-wide by KAILlamaWeightMatrix.
            // A single-row fallback deliberately preserves the FMA2 baseline.
            case FUSED2, FUSED4 -> dotRowDecodeFma2(source, row, cols, vector);
            case REPACK8, REPACK16_DIRECT, REPACK16_LOWREG -> KAIQ4KVectorApiKernel.available()
                    ? dotRowDecodeVectorApi(source, row, cols, vector)
                    : dotRowDecodeFma2(source, row, cols, vector);
            case VECTOR -> KAIQ4KVectorApiKernel.available()
                    ? dotRowDecodeVectorApi(source, row, cols, vector)
                    : dotRowDecodeFma2(source, row, cols, vector);
            case WIDE64 -> dotRowDecodeWide64(source, row, cols, vector);
            case FMA4 -> dotRowDecodeFma4(source, row, cols, vector);
            case FMA2 -> dotRowDecodeFma2(source, row, cols, vector);
            case SCALAR -> dotRow(source, row, cols, vector);
        };
    }

    static float dotRowDecodeVectorApi(ByteBuffer source, int row, int cols, float[] vector) {
        return KAIQ4KVectorApiKernel.dotRow(source, row, cols, vector);
    }

    // Package-private bridge for the optional Vector API helper.
    static int scaleForVector(ByteBuffer b, int scales, int sub) { return scale(b, scales, sub); }
    static int minForVector(ByteBuffer b, int scales, int sub) { return min(b, scales, sub); }

    static long rowBytes(int cols) {
        if (cols <= 0 || cols % BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q4_K cols must be aligned to 256");
        }
        return Math.multiplyExact((long) cols / BLOCK_ELEMENTS, BLOCK_BYTES);
    }

    /** V6.32.0: dequantiza un rango corto para probes fragment-shader. */
    static float[] dequantizeRange(
            ByteBuffer source,
            int row,
            int cols,
            int startElement,
            int count) {

        if (source == null) throw new NullPointerException("source");
        if (row < 0 || startElement < 0 || count < 0
                || startElement + count > cols) {
            throw new IllegalArgumentException("Q4_K dequantize range out of bounds");
        }
        if (cols <= 0 || cols % BLOCK_ELEMENTS != 0) {
            throw new IllegalArgumentException("Q4_K cols must be aligned to 256");
        }

        ByteBuffer b = source.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        int rb = Math.toIntExact(rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        float[] out = new float[count];

        for (int n = 0; n < count; n++) {
            int element = startElement + n;
            int block = element / BLOCK_ELEMENTS;
            int withinBlock = element % BLOCK_ELEMENTS;
            int sub = withinBlock / 32;
            int i = withinBlock & 31;
            int off = rowBase + block * BLOCK_BYTES;
            int scales = off + 4;
            int qs = off + 16;
            int packed = b.get(qs + (sub >>> 1) * 32 + i) & 0xff;
            int q = (sub & 1) == 0 ? (packed & 15) : (packed >>> 4);
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            out[n] = d * scale(b, scales, sub) * q
                    - dmin * min(b, scales, sub);
        }

        return out;
    }

    static float dotRow(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source; // absolute reads only; safe to share across row workers
        int rowBytes = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rowBytes);
        float sum = 0f;
        int blocks = cols / BLOCK_ELEMENTS;
        for (int blk = 0; blk < blocks; blk++) {
            sum += dotBlock(b, base + blk * BLOCK_BYTES, vector, blk * BLOCK_ELEMENTS);
        }
        return sum;
    }



    /** V6.32.0 decode-only packed dual-nibble FMA kernel. */
    static float dotRowDecodeFma2(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float total = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            int off = base + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            int scales = off + 4;
            int qs = off + 16;
            float loSum = 0.0f, hiSum = 0.0f;
            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                float ds0 = d * scale(b, scales, sub0);
                float dm0 = dmin * min(b, scales, sub0);
                float ds1 = d * scale(b, scales, sub1);
                float dm1 = dmin * min(b, scales, sub1);
                int qbase = qs + group * 32;
                int v0 = voff + sub0 * 32;
                int v1 = voff + sub1 * 32;
                for (int i = 0; i < 32; i++) {
                    int packedQ = b.get(qbase + i) & 0xff;
                    float w0 = ds0 * (packedQ & 15) - dm0;
                    float w1 = ds1 * (packedQ >>> 4) - dm1;
                    loSum = Math.fma(w0, vector[v0 + i], loSum);
                    hiSum = Math.fma(w1, vector[v1 + i], hiSum);
                }
            }
            total += loSum + hiSum;
        }
        return total;
    }


    /**
     * V6.32.0 matrix-wide fused FMA2 dispatch. Each fused group walks the
     * activation once while evaluating 2 or 4 independent Q4_K rows. The
     * arithmetic order inside each row is intentionally identical to the
     * certified V6.32.0 FMA2 kernel, so fusion changes scheduling/cache
     * behavior rather than tensor semantics.
     */
    static void dotRowsDecodeFused(
            ByteBuffer source, int fromRow, int toRow, int cols,
            float[] vector, float[] output) {
        if (fromRow < 0 || toRow < fromRow || output.length < toRow) {
            throw new IllegalArgumentException("invalid Q4_K fused row range");
        }
        if (ACTIVE_MODE == DecodeMode.FUSED4) {
            int row = fromRow;
            for (; row + 3 < toRow; row += 4) {
                dotFourRowsDecodeFma2(source, row, cols, vector, output);
            }
            if (row + 1 < toRow) {
                dotTwoRowsDecodeFma2(source, row, cols, vector, output);
                row += 2;
            }
            for (; row < toRow; row++) {
                output[row] = dotRowDecodeFma2(source, row, cols, vector);
            }
        } else if (ACTIVE_MODE == DecodeMode.FUSED2) {
            int row = fromRow;
            for (; row + 1 < toRow; row += 2) {
                dotTwoRowsDecodeFma2(source, row, cols, vector, output);
            }
            if (row < toRow) output[row] = dotRowDecodeFma2(source, row, cols, vector);
        } else {
            for (int row = fromRow; row < toRow; row++) {
                output[row] = dotRowDecode(source, row, cols, vector);
            }
        }
    }

    /** Two-row fused form: vector values are loaded once and reused by both rows. */
    static void dotTwoRowsDecodeFma2(
            ByteBuffer b, int row, int cols, float[] vector, float[] output) {
        int rb = Math.toIntExact(rowBytes(cols));
        int base0 = Math.multiplyExact(row, rb);
        int base1 = Math.multiplyExact(row + 1, rb);
        float total0 = 0.0f, total1 = 0.0f;
        int blocks = cols / BLOCK_ELEMENTS;
        for (int blk = 0; blk < blocks; blk++) {
            int off0 = base0 + blk * BLOCK_BYTES;
            int off1 = base1 + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d0 = Float.float16ToFloat(b.getShort(off0));
            float m0 = Float.float16ToFloat(b.getShort(off0 + 2));
            float d1 = Float.float16ToFloat(b.getShort(off1));
            float m1 = Float.float16ToFloat(b.getShort(off1 + 2));
            int sc0 = off0 + 4, qs0 = off0 + 16;
            int sc1 = off1 + 4, qs1 = off1 + 16;
            float r0Lo = 0f, r0Hi = 0f, r1Lo = 0f, r1Hi = 0f;
            for (int group = 0; group < 4; group++) {
                int subLo = group << 1, subHi = subLo + 1;
                float r0DsLo = d0 * scale(b, sc0, subLo);
                float r0DmLo = m0 * min(b, sc0, subLo);
                float r0DsHi = d0 * scale(b, sc0, subHi);
                float r0DmHi = m0 * min(b, sc0, subHi);
                float r1DsLo = d1 * scale(b, sc1, subLo);
                float r1DmLo = m1 * min(b, sc1, subLo);
                float r1DsHi = d1 * scale(b, sc1, subHi);
                float r1DmHi = m1 * min(b, sc1, subHi);
                int qb0 = qs0 + group * 32, qb1 = qs1 + group * 32;
                int vxLo = voff + subLo * 32, vxHi = voff + subHi * 32;
                for (int i = 0; i < 32; i++) {
                    float xLo = vector[vxLo + i];
                    float xHi = vector[vxHi + i];
                    int p0 = b.get(qb0 + i) & 0xff;
                    int p1 = b.get(qb1 + i) & 0xff;
                    r0Lo = Math.fma(r0DsLo * (p0 & 15) - r0DmLo, xLo, r0Lo);
                    r0Hi = Math.fma(r0DsHi * (p0 >>> 4) - r0DmHi, xHi, r0Hi);
                    r1Lo = Math.fma(r1DsLo * (p1 & 15) - r1DmLo, xLo, r1Lo);
                    r1Hi = Math.fma(r1DsHi * (p1 >>> 4) - r1DmHi, xHi, r1Hi);
                }
            }
            total0 += r0Lo + r0Hi;
            total1 += r1Lo + r1Hi;
        }
        output[row] = total0;
        output[row + 1] = total1;
    }

    /** Four-row fused form: one activation stream feeds four independent rows. */
    static void dotFourRowsDecodeFma2(
            ByteBuffer b, int row, int cols, float[] vector, float[] output) {
        int rb = Math.toIntExact(rowBytes(cols));
        int base0 = Math.multiplyExact(row, rb);
        int base1 = base0 + rb, base2 = base1 + rb, base3 = base2 + rb;
        float total0 = 0f, total1 = 0f, total2 = 0f, total3 = 0f;
        int blocks = cols / BLOCK_ELEMENTS;
        for (int blk = 0; blk < blocks; blk++) {
            int off0 = base0 + blk * BLOCK_BYTES, off1 = base1 + blk * BLOCK_BYTES;
            int off2 = base2 + blk * BLOCK_BYTES, off3 = base3 + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d0 = Float.float16ToFloat(b.getShort(off0)), m0 = Float.float16ToFloat(b.getShort(off0 + 2));
            float d1 = Float.float16ToFloat(b.getShort(off1)), m1 = Float.float16ToFloat(b.getShort(off1 + 2));
            float d2 = Float.float16ToFloat(b.getShort(off2)), m2 = Float.float16ToFloat(b.getShort(off2 + 2));
            float d3 = Float.float16ToFloat(b.getShort(off3)), m3 = Float.float16ToFloat(b.getShort(off3 + 2));
            int sc0 = off0 + 4, sc1 = off1 + 4, sc2 = off2 + 4, sc3 = off3 + 4;
            int qs0 = off0 + 16, qs1 = off1 + 16, qs2 = off2 + 16, qs3 = off3 + 16;
            float a0=0f,b0=0f,a1=0f,b1=0f,a2=0f,b2=0f,a3=0f,b3=0f;
            for (int group = 0; group < 4; group++) {
                int sl = group << 1, sh = sl + 1;
                float d0l=d0*scale(b,sc0,sl), m0l=m0*min(b,sc0,sl), d0h=d0*scale(b,sc0,sh), m0h=m0*min(b,sc0,sh);
                float d1l=d1*scale(b,sc1,sl), m1l=m1*min(b,sc1,sl), d1h=d1*scale(b,sc1,sh), m1h=m1*min(b,sc1,sh);
                float d2l=d2*scale(b,sc2,sl), m2l=m2*min(b,sc2,sl), d2h=d2*scale(b,sc2,sh), m2h=m2*min(b,sc2,sh);
                float d3l=d3*scale(b,sc3,sl), m3l=m3*min(b,sc3,sl), d3h=d3*scale(b,sc3,sh), m3h=m3*min(b,sc3,sh);
                int q0=qs0+group*32, q1=qs1+group*32, q2=qs2+group*32, q3=qs3+group*32;
                int vl=voff+sl*32, vh=voff+sh*32;
                for (int i=0;i<32;i++) {
                    float xl=vector[vl+i], xh=vector[vh+i];
                    int p0=b.get(q0+i)&0xff, p1=b.get(q1+i)&0xff, p2=b.get(q2+i)&0xff, p3=b.get(q3+i)&0xff;
                    a0=Math.fma(d0l*(p0&15)-m0l,xl,a0); b0=Math.fma(d0h*(p0>>>4)-m0h,xh,b0);
                    a1=Math.fma(d1l*(p1&15)-m1l,xl,a1); b1=Math.fma(d1h*(p1>>>4)-m1h,xh,b1);
                    a2=Math.fma(d2l*(p2&15)-m2l,xl,a2); b2=Math.fma(d2h*(p2>>>4)-m2h,xh,b2);
                    a3=Math.fma(d3l*(p3&15)-m3l,xl,a3); b3=Math.fma(d3h*(p3>>>4)-m3h,xh,b3);
                }
            }
            total0 += a0+b0; total1 += a1+b1; total2 += a2+b2; total3 += a3+b3;
        }
        output[row]=total0; output[row+1]=total1; output[row+2]=total2; output[row+3]=total3;
    }

    static void recordFusedProjection(int rows) {
        if (!fusedDecodeEnabled()) return;
        FUSED_PROJECTIONS.incrementAndGet();
        FUSED_ROWS.addAndGet(rows);
    }

    /**
     * V6.32.0 decode-only packed dual-byte / four-accumulator FMA kernel.
     *
     * Two packed Q4 bytes are consumed per inner iteration. Their low/high
     * nibbles feed four independent accumulation chains (low-even, low-odd,
     * high-even, high-odd), reducing the serial dependency depth of the V6.32.0
     * two-accumulator kernel while preserving the GGUF block representation.
     * The model tensors are guaranteed little-endian by KAILlamaWeightMatrix.
     */
    static float dotRowDecodeFma4(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float total = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            int off = base + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            int scales = off + 4;
            int qs = off + 16;
            float lo0 = 0.0f, lo1 = 0.0f, hi0 = 0.0f, hi1 = 0.0f;
            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                float ds0 = d * scale(b, scales, sub0);
                float dm0 = dmin * min(b, scales, sub0);
                float ds1 = d * scale(b, scales, sub1);
                float dm1 = dmin * min(b, scales, sub1);
                int qbase = qs + group * 32;
                int v0 = voff + sub0 * 32;
                int v1 = voff + sub1 * 32;
                for (int i = 0; i < 32; i += 2) {
                    int packedPair = b.getShort(qbase + i) & 0xffff;
                    int q0 = packedPair & 0xff;
                    int q1 = packedPair >>> 8;

                    float w00 = ds0 * (q0 & 15) - dm0;
                    float w01 = ds0 * (q1 & 15) - dm0;
                    float w10 = ds1 * (q0 >>> 4) - dm1;
                    float w11 = ds1 * (q1 >>> 4) - dm1;

                    lo0 = Math.fma(w00, vector[v0 + i], lo0);
                    lo1 = Math.fma(w01, vector[v0 + i + 1], lo1);
                    hi0 = Math.fma(w10, vector[v1 + i], hi0);
                    hi1 = Math.fma(w11, vector[v1 + i + 1], hi1);
                }
            }
            total += (lo0 + lo1) + (hi0 + hi1);
        }
        return total;
    }

    /**
     * V6.32.0 decode-only wide-load FMA2 kernel.
     *
     * Each inner iteration fetches eight packed Q4 bytes with one absolute
     * ByteBuffer.getLong(). The 16 nibbles are then extracted from the local
     * long while preserving the exact FMA2 accumulation order for each low/high
     * lane. This targets ByteBuffer address/bounds overhead without changing the
     * GGUF representation or the floating-point arithmetic.
     */
    static float dotRowDecodeWide64(ByteBuffer source, int row, int cols, float[] vector) {
        ByteBuffer b = source;
        int rb = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rb);
        float total = 0.0f;
        for (int blk = 0; blk < cols / BLOCK_ELEMENTS; blk++) {
            int off = base + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            int scales = off + 4;
            int qs = off + 16;
            float loSum = 0.0f, hiSum = 0.0f;
            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                float ds0 = d * scale(b, scales, sub0);
                float dm0 = dmin * min(b, scales, sub0);
                float ds1 = d * scale(b, scales, sub1);
                float dm1 = dmin * min(b, scales, sub1);
                int qbase = qs + group * 32;
                int v0 = voff + sub0 * 32;
                int v1 = voff + sub1 * 32;
                for (int i = 0; i < 32; i += 8) {
                    long packed8 = b.getLong(qbase + i);
                    int q0 = (int) ( packed8         & 0xffL);
                    int q1 = (int) ((packed8 >>>  8) & 0xffL);
                    int q2 = (int) ((packed8 >>> 16) & 0xffL);
                    int q3 = (int) ((packed8 >>> 24) & 0xffL);
                    int q4 = (int) ((packed8 >>> 32) & 0xffL);
                    int q5 = (int) ((packed8 >>> 40) & 0xffL);
                    int q6 = (int) ((packed8 >>> 48) & 0xffL);
                    int q7 = (int) ((packed8 >>> 56) & 0xffL);

                    loSum = Math.fma(ds0 * (q0 & 15) - dm0, vector[v0 + i    ], loSum);
                    hiSum = Math.fma(ds1 * (q0 >>> 4) - dm1, vector[v1 + i    ], hiSum);
                    loSum = Math.fma(ds0 * (q1 & 15) - dm0, vector[v0 + i + 1], loSum);
                    hiSum = Math.fma(ds1 * (q1 >>> 4) - dm1, vector[v1 + i + 1], hiSum);
                    loSum = Math.fma(ds0 * (q2 & 15) - dm0, vector[v0 + i + 2], loSum);
                    hiSum = Math.fma(ds1 * (q2 >>> 4) - dm1, vector[v1 + i + 2], hiSum);
                    loSum = Math.fma(ds0 * (q3 & 15) - dm0, vector[v0 + i + 3], loSum);
                    hiSum = Math.fma(ds1 * (q3 >>> 4) - dm1, vector[v1 + i + 3], hiSum);
                    loSum = Math.fma(ds0 * (q4 & 15) - dm0, vector[v0 + i + 4], loSum);
                    hiSum = Math.fma(ds1 * (q4 >>> 4) - dm1, vector[v1 + i + 4], hiSum);
                    loSum = Math.fma(ds0 * (q5 & 15) - dm0, vector[v0 + i + 5], loSum);
                    hiSum = Math.fma(ds1 * (q5 >>> 4) - dm1, vector[v1 + i + 5], hiSum);
                    loSum = Math.fma(ds0 * (q6 & 15) - dm0, vector[v0 + i + 6], loSum);
                    hiSum = Math.fma(ds1 * (q6 >>> 4) - dm1, vector[v1 + i + 6], hiSum);
                    loSum = Math.fma(ds0 * (q7 & 15) - dm0, vector[v0 + i + 7], loSum);
                    hiSum = Math.fma(ds1 * (q7 >>> 4) - dm1, vector[v1 + i + 7], hiSum);
                }
            }
            total += loSum + hiSum;
        }
        return total;
    }

    static void recordWideProjection(int rows, int cols) {
        if (!wide64DecodeEnabled()) return;
        long blocksPerRow = cols / BLOCK_ELEMENTS;
        long loads = Math.multiplyExact(Math.multiplyExact((long) rows, blocksPerRow), 16L);
        WIDE_PROJECTIONS.incrementAndGet();
        WIDE_ROWS.addAndGet(rows);
        WIDE_LOADS.addAndGet(loads);
        WIDE_PACKED_BYTES.addAndGet(Math.multiplyExact(loads, 8L));
    }

    /**
     * V6.32.0 decode preparation: quantize one F32 activation vector to
     * Q8_K once, then reuse the packed activation across every Q4_K row of
     * the projection. This mirrors llama.cpp K-quant GEMV structure while
     * keeping GGUF model storage unchanged.
     */
    static KAIQ8_KActivation quantizeActivation(float[] vector) {
        long start = System.nanoTime();
        KAIQ8_KActivation activation = Q8_SCRATCH.get();
        activation.quantize(vector);
        Q8_QUANTIZE_CALLS.incrementAndGet();
        Q8_QUANTIZE_NANOS.addAndGet(System.nanoTime() - start);
        return activation;
    }

    /**
     * V6.32.0 packed Q4_K x Q8_K row product.
     *
     * For each 32-value Q4_K sub-block, weights are
     *   w = d * scale * q - dmin * min
     * and Q8_K activations are x = d8 * q8. Therefore the floating-point
     * work can be moved outside the hot scalar loop:
     *   dot = d8 * (d*scale*sum(q*q8) - dmin*min*sum(q8)).
     * sum(q8) is precomputed once during activation quantization. The packed
     * nibble loop performs only signed-int8/integer products and additions.
     */
    static float dotRowQ8(
            ByteBuffer source,
            int row,
            int cols,
            KAIQ8_KActivation activation) {

        if (activation == null || activation.elements() != cols) {
            throw new IllegalArgumentException("Q4_K/Q8_K activation shape mismatch");
        }
        ByteBuffer b = source;
        byte[] q8 = activation.quants();
        float[] d8s = activation.scales();
        int[] sums32 = activation.sums32();
        int rb = Math.toIntExact(rowBytes(cols));
        int rowBase = Math.multiplyExact(row, rb);
        int blocks = cols / BLOCK_ELEMENTS;
        float total = 0.0f;

        for (int blk = 0; blk < blocks; blk++) {
            int off = rowBase + blk * BLOCK_BYTES;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            float d8 = d8s[blk];
            int scales = off + 4;
            int qs = off + 16;
            int actBase = blk * BLOCK_ELEMENTS;
            int sumBase = blk * 8;
            float blockTotal = 0.0f;

            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                int qbase = qs + group * 32;
                int a0 = actBase + sub0 * 32;
                int a1 = actBase + sub1 * 32;

                int lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
                for (int i = 0; i < 32; i += 2) {
                    int p0 = b.get(qbase + i) & 0xff;
                    int p1 = b.get(qbase + i + 1) & 0xff;
                    lo0 += (p0 & 15) * q8[a0 + i];
                    lo1 += (p1 & 15) * q8[a0 + i + 1];
                    hi0 += (p0 >>> 4) * q8[a1 + i];
                    hi1 += (p1 >>> 4) * q8[a1 + i + 1];
                }

                int dot0 = lo0 + lo1;
                int dot1 = hi0 + hi1;
                int sc0 = scale(b, scales, sub0);
                int mn0 = min(b, scales, sub0);
                int sc1 = scale(b, scales, sub1);
                int mn1 = min(b, scales, sub1);
                float weighted0 = d * sc0 * dot0 - dmin * mn0 * sums32[sumBase + sub0];
                float weighted1 = d * sc1 * dot1 - dmin * mn1 * sums32[sumBase + sub1];
                blockTotal += weighted0 + weighted1;
            }
            total += d8 * blockTotal;
        }
        return total;
    }

    static void resetQ8Stats() {
        Q8_QUANTIZE_CALLS.set(0L);
        Q8_QUANTIZE_NANOS.set(0L);
        FUSED_PROJECTIONS.set(0L);
        FUSED_ROWS.set(0L);
        WIDE_PROJECTIONS.set(0L);
        WIDE_ROWS.set(0L);
        WIDE_LOADS.set(0L);
        WIDE_PACKED_BYTES.set(0L);
        // V6.32.0: do not link Vector-API implementation classes when the
        // incubator module is not resolved; preserve the Java-21 FMA fallback.
        if (KAIQ4KVectorApiKernel.moduleResolved()) {
            KAIQ4KVectorApiKernel.resetStats();
            KAIQ4KVectorQ8NativeKernel.resetStats();
            KAIQ4KVectorQ8OneReduceKernel.resetStats();
            KAIQ4KMemorySegmentQ8OneReduceKernel.resetStats();
            KAIQ4KMemorySegmentF32RowKernel.resetStats();
            KAIQ4KMemorySegmentF32Llama3V2Kernel.resetStats();
            KAIQ4KMemorySegmentF32Llama3V3Kernel.resetStats();
            KAIQ4KMemorySegmentF32Llama3V4WideByteKernel.resetStats();
            KAIQ4KLlamaX8VectorKernel.resetStats();
        }
    }

    static Stats stats() {
        return new Stats(q8DecodeEnabled(), Q8_QUANTIZE_CALLS.get(), Q8_QUANTIZE_NANOS.get(),
                fusedDecodeEnabled(), fusedWidth(), FUSED_PROJECTIONS.get(), FUSED_ROWS.get(),
                wide64DecodeEnabled(), WIDE_PROJECTIONS.get(), WIDE_ROWS.get(),
                WIDE_LOADS.get(), WIDE_PACKED_BYTES.get());
    }

    record Stats(boolean q8Enabled, long quantizeCalls, long quantizeNanos,
                 boolean fusedEnabled, int fusedWidth, long fusedProjections, long fusedRows,
                 boolean wide64Enabled, long wideProjections, long wideRows,
                 long wideLoads, long widePackedBytes) { }

    /**
     * V6.32.0 batched dot product for one physical Q4_K row. The packed
     * weights are decoded once and reused across every prompt vector while
     * preserving the original per-vector accumulation order block-by-block.
     */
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
            throw new IllegalArgumentException("invalid Q4_K batch scratch");
        }
        java.util.Arrays.fill(sums, 0, vectors.length, 0.0f);
        ByteBuffer b = source;
        int rowBytes = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rowBytes);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, vectors.length, 0.0f);
            int off = base + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            int scales = off + 4;
            int qs = off + 16;

            for (int sub = 0; sub < 8; sub++) {
                int sc = scale(b, scales, sub);
                int mn = min(b, scales, sub);
                int group = sub / 2;
                int shift = (sub & 1) * 4;
                float ds = d * sc;
                float dm = dmin * mn;
                int subBase = voff + sub * 32;

                for (int i = 0; i < 32; i++) {
                    int q = ((b.get(qs + group * 32 + i) & 0xff) >>> shift) & 0x0f;
                    float weight = ds * q - dm;
                    int col = subBase + i;
                    for (int v = 0; v < vectors.length; v++) {
                        blockSums[v] += weight * vectors[v][col];
                    }
                }
            }
            for (int v = 0; v < vectors.length; v++) {
                sums[v] += blockSums[v];
            }
        }

        for (int v = 0; v < vectors.length; v++) {
            outputs[v][row] = sums[v];
        }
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
            throw new IllegalArgumentException("invalid Q4_K transposed batch");
        }
        java.util.Arrays.fill(sums, 0, batch, 0.0f);
        ByteBuffer b = source;
        int rowBytes = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rowBytes);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, batch, 0.0f);
            int off = base + blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(b.getShort(off));
            float dmin = Float.float16ToFloat(b.getShort(off + 2));
            int scales = off + 4;
            int qs = off + 16;

            for (int sub = 0; sub < 8; sub++) {
                int sc = scale(b, scales, sub);
                int mn = min(b, scales, sub);
                int group = sub / 2;
                int shift = (sub & 1) * 4;
                float ds = d * sc;
                float dm = dmin * mn;
                int subBase = voff + sub * 32;

                for (int i = 0; i < 32; i++) {
                    int q = ((b.get(qs + group * 32 + i) & 0xff) >>> shift) & 0x0f;
                    float weight = ds * q - dm;
                    int xBase = (subBase + i) * batch;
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
            throw new IllegalArgumentException("invalid Q4_K MemorySegment transposed batch");
        }
        java.util.Arrays.fill(sums, 0, batch, 0.0f);
        long rowBytes = rowBytes(cols);
        long base = Math.multiplyExact((long) row, rowBytes);
        int blocks = cols / BLOCK_ELEMENTS;

        for (int blk = 0; blk < blocks; blk++) {
            java.util.Arrays.fill(blockSums, 0, batch, 0.0f);
            long off = base + (long) blk * BLOCK_BYTES;
            int voff = blk * BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off));
            float dmin = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + 2L));
            long scales = off + 4L;
            long qs = off + 16L;

            for (int sub = 0; sub < 8; sub++) {
                int sc = scale(source, scales, sub);
                int mn = min(source, scales, sub);
                int group = sub / 2;
                int shift = (sub & 1) * 4;
                float ds = d * sc;
                float dm = dmin * mn;
                int subBase = voff + sub * 32;

                for (int i = 0; i < 32; i++) {
                    int q = ((source.get(SEG_BYTE, qs + (long) group * 32L + i) & 0xff) >>> shift) & 0x0f;
                    float weight = ds * q - dm;
                    int xBase = (subBase + i) * batch;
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
        long rowBytes = rowBytes(cols);
        long base = Math.multiplyExact((long) row, rowBytes);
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
        int rowBytes = Math.toIntExact(rowBytes(cols));
        int base = Math.multiplyExact(row, rowBytes);
        for (int blk=0; blk<cols/BLOCK_ELEMENTS; blk++) {
            decodeBlock(b, base + blk*BLOCK_BYTES, out, outOffset + blk*BLOCK_ELEMENTS);
        }
    }

    private static float dotBlock(ByteBuffer b, int off, float[] v, int voff) {
        float d = Float.float16ToFloat(b.getShort(off));
        float dmin = Float.float16ToFloat(b.getShort(off + 2));
        float sum=0f;
        int scales=off+4, qs=off+16;
        for (int sub=0; sub<8; sub++) {
            int sc = scale(b, scales, sub);
            int mn = min(b, scales, sub);
            int group=sub/2, shift=(sub&1)*4;
            float ds=d*sc, dm=dmin*mn;
            for (int i=0;i<32;i++) {
                int q=((b.get(qs+group*32+i)&0xff) >>> shift)&0x0f;
                sum += (ds*q-dm)*v[voff+sub*32+i];
            }
        }
        return sum;
    }

    private static void decodeBlock(MemorySegment source, long off, float[] out, int dst) {
        float d = Float.float16ToFloat(source.get(SEG_LE_SHORT, off));
        float dmin = Float.float16ToFloat(source.get(SEG_LE_SHORT, off + 2L));
        long scales = off + 4L;
        long qs = off + 16L;
        for (int sub = 0; sub < 8; sub++) {
            int sc = scale(source, scales, sub);
            int mn = min(source, scales, sub);
            int group = sub / 2;
            int shift = (sub & 1) * 4;
            for (int i = 0; i < 32; i++) {
                int q = ((source.get(SEG_BYTE, qs + (long) group * 32L + i) & 0xff) >>> shift) & 15;
                out[dst + sub * 32 + i] = d * sc * q - dmin * mn;
            }
        }
    }

    private static int scale(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(SEG_BYTE, s + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(SEG_BYTE, s + 8L + j) & 0xff;
        int lo = source.get(SEG_BYTE, s + j) & 0xff;
        return (md & 0x0f) | ((lo >> 2) & 0x30);
    }

    private static int min(MemorySegment source, long s, int sub) {
        if (sub < 4) return (source.get(SEG_BYTE, s + 4L + sub) & 0xff) & 0x3f;
        int j = sub - 4;
        int md = source.get(SEG_BYTE, s + 8L + j) & 0xff;
        int m = source.get(SEG_BYTE, s + 4L + j) & 0xff;
        return ((md >> 4) & 0x0f) | ((m >> 2) & 0x30);
    }

    private static void decodeBlock(ByteBuffer b,int off,float[] out,int dst) {
        float d=Float.float16ToFloat(b.getShort(off));
        float dmin=Float.float16ToFloat(b.getShort(off+2));
        int scales=off+4, qs=off+16;
        for(int sub=0;sub<8;sub++){
            int sc=scale(b,scales,sub), mn=min(b,scales,sub);
            int group=sub/2, shift=(sub&1)*4;
            for(int i=0;i<32;i++){
                int q=((b.get(qs+group*32+i)&0xff)>>>shift)&15;
                out[dst+sub*32+i]=d*sc*q-dmin*mn;
            }
        }
    }

    private static int scale(ByteBuffer b,int s,int sub){
        if(sub<4) return (b.get(s+sub)&0xff)&0x3f;
        int j=sub-4;
        int md=b.get(s+8+j)&0xff;
        int lo=b.get(s+j)&0xff;
        return (md&0x0f)|((lo>>2)&0x30);
    }
    private static int min(ByteBuffer b,int s,int sub){
        if(sub<4) return (b.get(s+4+sub)&0xff)&0x3f;
        int j=sub-4;
        int md=b.get(s+8+j)&0xff;
        int m=b.get(s+4+j)&0xff;
        return ((md>>4)&0x0f)|((m>>2)&0x30);
    }
}
