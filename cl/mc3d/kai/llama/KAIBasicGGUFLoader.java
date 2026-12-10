package cl.mc3d.kai.llama;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Loader GGUF inicial de KAI.
 *
 * Soporta:
 *
 * - MMAP
 * - RAM
 *
 * IGNITE se implementará en un loader especializado.
 */
public final class KAIBasicGGUFLoader
        implements KAIGGUFLoader {

    private static final int MAGIC =
            0x46554747; // "GGUF" leído LITTLE_ENDIAN

    private static final int DEFAULT_ALIGNMENT =
            32;

    private static final int MAX_DIMENSIONS =
            4;

    private static final int MAX_STRING_BYTES =
            64 * 1024 * 1024;

    private static final int MAX_ARRAY_ELEMENTS =
            100_000_000;


    // =========================================================
    // GGUF VALUE TYPES
    // =========================================================

    private static final int TYPE_UINT8 =
            0;

    private static final int TYPE_INT8 =
            1;

    private static final int TYPE_UINT16 =
            2;

    private static final int TYPE_INT16 =
            3;

    private static final int TYPE_UINT32 =
            4;

    private static final int TYPE_INT32 =
            5;

    private static final int TYPE_FLOAT32 =
            6;

    private static final int TYPE_BOOL =
            7;

    private static final int TYPE_STRING =
            8;

    private static final int TYPE_ARRAY =
            9;

    private static final int TYPE_UINT64 =
            10;

    private static final int TYPE_INT64 =
            11;

    private static final int TYPE_FLOAT64 =
            12;


    // =========================================================
    // LOAD
    // =========================================================

    @Override
    public KAIGGUFModelData load(
            Path path,
            KAILlamaLoadMode loadMode) {

        Objects.requireNonNull(
                path,
                "path");

        Objects.requireNonNull(
                loadMode,
                "loadMode");

        if (!supports(loadMode)) {

            throw new UnsupportedOperationException(
                    "Unsupported GGUF load mode: "
                    + loadMode);
        }

        if (!Files.isRegularFile(path)) {

            throw new IllegalArgumentException(
                    "GGUF file not found: "
                    + path);
        }

        try {

            long fileSize =
                    Files.size(path);

            KAIGGUFStorage storage =
                    createStorage(
                            path,
                            loadMode);

            try {
                return parse(
                        path,
                        fileSize,
                        loadMode,
                        storage);
            } catch (RuntimeException ex) {
                storage.close();
                throw ex;
            }

        } catch (IOException ex) {

            throw new IllegalStateException(
                    "Unable to load GGUF: "
                    + path,
                    ex);
        }
    }


    @Override
    public boolean supports(
            KAILlamaLoadMode loadMode) {

        return loadMode
                == KAILlamaLoadMode.MMAP
                || loadMode
                == KAILlamaLoadMode.RAM;
    }


    // =========================================================
    // STORAGE
    // =========================================================

    private KAIGGUFStorage createStorage(
            Path path,
            KAILlamaLoadMode loadMode)
            throws IOException {

        if (loadMode == KAILlamaLoadMode.MMAP) {
            return new KAIFileWindowGGUFStorage(path);
        }

        return new KAISegmentedRamGGUFStorage(path);
    }


    // =========================================================
    // PARSER
    // =========================================================

    private KAIGGUFModelData parse(
            Path path,
            long fileSize,
            KAILlamaLoadMode loadMode,
            KAIGGUFStorage storage) {

        Reader reader =
                new Reader(
                        storage);

        // -----------------------------------------------------
        // MAGIC
        // -----------------------------------------------------

        int magic =
                reader.readInt32();

        if (magic != MAGIC) {

            throw new IllegalArgumentException(
                    "Invalid GGUF magic: "
                    + Integer.toHexString(magic));
        }


        // -----------------------------------------------------
        // VERSION
        // -----------------------------------------------------

        int version =
                reader.readInt32();

        if (version < 2
                || version > 3) {

            throw new IllegalArgumentException(
                    "Unsupported GGUF version: "
                    + version);
        }


        // -----------------------------------------------------
        // COUNTS
        // -----------------------------------------------------

        long tensorCountLong =
                reader.readUInt64();

        long metadataCountLong =
                reader.readUInt64();

        if (tensorCountLong
                > Integer.MAX_VALUE) {

            throw new IllegalArgumentException(
                    "Too many GGUF tensors: "
                    + tensorCountLong);
        }

        if (metadataCountLong
                > Integer.MAX_VALUE) {

            throw new IllegalArgumentException(
                    "Too many GGUF metadata entries: "
                    + metadataCountLong);
        }

        int tensorCount =
                Math.toIntExact(
                        tensorCountLong);

        int metadataCount =
                Math.toIntExact(
                        metadataCountLong);


        // -----------------------------------------------------
        // METADATA
        // -----------------------------------------------------

        Map<String, Object> metadata =
                new LinkedHashMap<>();

        for (int i = 0;
             i < metadataCount;
             i++) {

            String key =
                    reader.readString();

            int type =
                    reader.readInt32();

            Object value =
                    readValue(
                            reader,
                            type);

            if (metadata.put(
                    key,
                    value) != null) {

                throw new IllegalArgumentException(
                        "Duplicate GGUF metadata key: "
                        + key);
            }
        }


        // -----------------------------------------------------
        // ALIGNMENT
        // -----------------------------------------------------

        int alignment =
                metadataInt(
                        metadata,
                        "general.alignment",
                        DEFAULT_ALIGNMENT);

        if (alignment <= 0) {

            throw new IllegalArgumentException(
                    "Invalid GGUF alignment: "
                    + alignment);
        }


        // -----------------------------------------------------
        // TENSOR INFOS
        // -----------------------------------------------------

        List<RawTensor> rawTensors =
                new ArrayList<>(
                        tensorCount);

        for (int i = 0;
             i < tensorCount;
             i++) {

            String name =
                    reader.readString();

            long dimensionsLong =
                    Integer.toUnsignedLong(
                            reader.readInt32());

            if (dimensionsLong <= 0
                    || dimensionsLong
                    > MAX_DIMENSIONS) {

                throw new IllegalArgumentException(
                        "Invalid dimension count "
                        + dimensionsLong
                        + " for tensor "
                        + name);
            }

            int dimensions =
                    (int) dimensionsLong;

            long[] shape =
                    new long[dimensions];

            for (int d = 0;
                 d < dimensions;
                 d++) {

                long dimension =
                        reader.readInt64();

                if (dimension <= 0) {

                    throw new IllegalArgumentException(
                            "Invalid dimension "
                            + dimension
                            + " for tensor "
                            + name);
                }

                shape[d] =
                        dimension;
            }

            int ggmlTypeId =
                    reader.readInt32();

            KAITensorType tensorType =
                    KAITensorType.fromGGML(
                            ggmlTypeId);

            if (tensorType
                    == KAITensorType.UNKNOWN) {

                throw new IllegalArgumentException(
                        "Unsupported GGML tensor type "
                        + ggmlTypeId
                        + " for "
                        + name);
            }

            long offset =
                    reader.readUInt64();

            rawTensors.add(
                    new RawTensor(
                            name,
                            tensorType,
                            shape,
                            offset));
        }


        // -----------------------------------------------------
        // TENSOR DATA START
        // -----------------------------------------------------

        long tensorDataOffset =
                align(
                        reader.position(),
                        alignment);

        if (tensorDataOffset > fileSize) {

            throw new IllegalArgumentException(
                    "Invalid GGUF tensor data offset: "
                    + tensorDataOffset);
        }


        // -----------------------------------------------------
        // BUILD TENSOR DESCRIPTORS
        // -----------------------------------------------------

        List<KAIGGUFTensor> tensors =
                new ArrayList<>(
                        tensorCount);

        KAITensorLocation initialLocation =
                loadMode
                        == KAILlamaLoadMode.MMAP
                        ? KAITensorLocation.MMAP
                        : KAITensorLocation.RAM;

        for (RawTensor raw :
                rawTensors) {

            long byteSize =
                    tensorByteSize(
                            raw.type,
                            raw.shape);

            long absoluteOffset =
                    Math.addExact(
                            tensorDataOffset,
                            raw.offset);

            long end =
                    Math.addExact(
                            absoluteOffset,
                            byteSize);

            if (absoluteOffset < tensorDataOffset
                    || end > fileSize) {

                throw new IllegalArgumentException(
                        "Tensor outside GGUF data: "
                        + raw.name);
            }

            if (raw.offset % alignment != 0) {

                throw new IllegalArgumentException(
                        "Unaligned GGUF tensor: "
                        + raw.name
                        + " offset="
                        + raw.offset);
            }

            int layerIndex =
                    detectLayerIndex(
                            raw.name);

            tensors.add(
                    new KAIGGUFTensor(
                            raw.name,
                            raw.type,
                            raw.shape,
                            byteSize,
                            raw.offset,
                            layerIndex,
                            initialLocation));
        }


        // -----------------------------------------------------
        // MODEL METADATA
        // -----------------------------------------------------

        String architecture =
                metadataString(
                        metadata,
                        "general.architecture",
                        "unknown");

        String name =
                metadataString(
                        metadata,
                        "general.name",
                        architecture);

        int layerCount =
                architectureInt(
                        metadata,
                        architecture,
                        "block_count",
                        detectLayerCount(
                                tensors));

        int embeddingSize =
                architectureInt(
                        metadata,
                        architecture,
                        "embedding_length",
                        0);

        int contextTrain =
                architectureInt(
                        metadata,
                        architecture,
                        "context_length",
                        0);


        // -----------------------------------------------------
        // RESULT
        // -----------------------------------------------------

        return new KAIGGUFModelData(
                path,
                loadMode,
                version,
                tensorDataOffset,
                alignment,
                architecture,
                name,
                layerCount,
                embeddingSize,
                contextTrain,
                fileSize,
                metadata,
                tensors,
                storage);
    }


    // =========================================================
    // METADATA VALUES
    // =========================================================

    private Object readValue(
            Reader reader,
            int type) {

        return switch (type) {

            case TYPE_UINT8 ->
                    reader.readUInt8();

            case TYPE_INT8 ->
                    reader.readInt8();

            case TYPE_UINT16 ->
                    reader.readUInt16();

            case TYPE_INT16 ->
                    reader.readInt16();

            case TYPE_UINT32 ->
                    reader.readUInt32();

            case TYPE_INT32 ->
                    reader.readInt32();

            case TYPE_FLOAT32 ->
                    reader.readFloat32();

            case TYPE_BOOL ->
                    reader.readBoolean();

            case TYPE_STRING ->
                    reader.readString();

            case TYPE_ARRAY ->
                    readArray(reader);

            case TYPE_UINT64 ->
                    reader.readUInt64();

            case TYPE_INT64 ->
                    reader.readInt64();

            case TYPE_FLOAT64 ->
                    reader.readFloat64();

            default ->
                    throw new IllegalArgumentException(
                            "Unsupported GGUF value type: "
                            + type);
        };
    }


    private Object readArray(
            Reader reader) {

        int elementType =
                reader.readInt32();

        if (elementType == TYPE_ARRAY) {

            throw new IllegalArgumentException(
                    "Nested GGUF arrays are invalid");
        }

        long countLong =
                reader.readUInt64();

        if (countLong > MAX_ARRAY_ELEMENTS) {

            throw new IllegalArgumentException(
                    "GGUF array too large: "
                    + countLong);
        }

        int count =
                Math.toIntExact(
                        countLong);

        /*
         * Object[] mantiene el parser sencillo y conserva
         * el tipo individual de cada valor.
         *
         * El tokenizer podrá convertir después las arrays
         * que necesita a String[], float[], int[], etc.
         */
        Object[] result =
                new Object[count];

        for (int i = 0;
             i < count;
             i++) {

            result[i] =
                    readValue(
                            reader,
                            elementType);
        }

        return result;
    }


    // =========================================================
    // TENSOR SIZE
    // =========================================================

    /**
     * Equivalente conceptual a:
     *
     * ggml_nelements(tensor)
     *     /
     * ggml_blck_size(type)
     *     *
     * ggml_type_size(type)
     */
    private long tensorByteSize(
            KAITensorType type,
            long[] shape) {

        long elements = 1;

        for (long dimension :
                shape) {

            elements =
                    Math.multiplyExact(
                            elements,
                            dimension);
        }

        int blockElements;
        int blockBytes;

        switch (type) {

            case F32 -> {
                blockElements = 1;
                blockBytes = 4;
            }

            case F16,
                 BF16 -> {
                blockElements = 1;
                blockBytes = 2;
            }

            case I8 -> {
                blockElements = 1;
                blockBytes = 1;
            }

            case I16 -> {
                blockElements = 1;
                blockBytes = 2;
            }

            case I32 -> {
                blockElements = 1;
                blockBytes = 4;
            }

            case I64,
                 F64 -> {
                blockElements = 1;
                blockBytes = 8;
            }

            case Q4_0 -> {
                blockElements = 32;
                blockBytes = 18;
            }

            case Q4_1 -> {
                blockElements = 32;
                blockBytes = 20;
            }

            case Q5_0 -> {
                blockElements = 32;
                blockBytes = 22;
            }

            case Q5_1 -> {
                blockElements = 32;
                blockBytes = 24;
            }

            case Q8_0 -> {
                blockElements = 32;
                blockBytes = 34;
            }

            case Q8_1 -> {
                blockElements = 32;
                blockBytes = 36;
            }

            case Q2_K -> {
                blockElements = 256;
                blockBytes = 84;
            }

            case Q3_K -> {
                blockElements = 256;
                blockBytes = 110;
            }

            case Q4_K -> {
                blockElements = 256;
                blockBytes = 144;
            }

            case Q5_K -> {
                blockElements = 256;
                blockBytes = 176;
            }

            case Q6_K -> {
                blockElements = 256;
                blockBytes = 210;
            }

            case Q8_K -> {
                blockElements = 256;
                blockBytes = 292;
            }

            case IQ4_NL -> {
                blockElements = 32;
                blockBytes = 18;
            }

            case IQ4_XS -> {
                blockElements = 256;
                blockBytes = 136;
            }

            default ->
                    throw new UnsupportedOperationException(
                            "Tensor size calculation not yet "
                            + "implemented for "
                            + type);
        }

        /*
         * ggml valida además que la primera dimensión
         * sea divisible por el block size.
         */
        if (shape[0] % blockElements != 0) {

            throw new IllegalArgumentException(
                    "Tensor row size "
                    + shape[0]
                    + " is not divisible by block size "
                    + blockElements
                    + " for "
                    + type);
        }

        if (elements % blockElements != 0) {

            throw new IllegalArgumentException(
                    "Tensor element count "
                    + elements
                    + " is not divisible by block size "
                    + blockElements
                    + " for "
                    + type);
        }

        return Math.multiplyExact(
                elements / blockElements,
                blockBytes);
    }


    // =========================================================
    // ARCHITECTURE METADATA
    // =========================================================

    private int architectureInt(
            Map<String, Object> metadata,
            String architecture,
            String suffix,
            int defaultValue) {

        if (architecture == null
                || architecture.isBlank()
                || "unknown".equals(architecture)) {

            return defaultValue;
        }

        return metadataInt(
                metadata,
                architecture
                        + "."
                        + suffix,
                defaultValue);
    }


    private String metadataString(
            Map<String, Object> metadata,
            String key,
            String defaultValue) {

        Object value =
                metadata.get(key);

        if (value == null) {
            return defaultValue;
        }

        return value.toString();
    }


    private int metadataInt(
            Map<String, Object> metadata,
            String key,
            int defaultValue) {

        Object value =
                metadata.get(key);

        if (value instanceof Number number) {

            long result =
                    number.longValue();

            if (result < Integer.MIN_VALUE
                    || result > Integer.MAX_VALUE) {

                throw new IllegalArgumentException(
                        "Metadata value out of int range: "
                        + key
                        + "="
                        + result);
            }

            return (int) result;
        }

        return defaultValue;
    }


    // =========================================================
    // LAYER DETECTION
    // =========================================================

    /**
     * Nombres habituales:
     *
     * blk.0.attn_q.weight
     * blk.17.ffn_up.weight
     */
    private int detectLayerIndex(
            String name) {

        if (name == null
                || !name.startsWith("blk.")) {

            return -1;
        }

        int start =
                4;

        int end =
                name.indexOf(
                        '.',
                        start);

        if (end <= start) {

            return -1;
        }

        try {

            return Integer.parseInt(
                    name.substring(
                            start,
                            end));

        } catch (NumberFormatException ex) {

            return -1;
        }
    }


    private int detectLayerCount(
            List<KAIGGUFTensor> tensors) {

        int max =
                -1;

        for (KAIGGUFTensor tensor :
                tensors) {

            max =
                    Math.max(
                            max,
                            tensor.layerIndex());
        }

        return max + 1;
    }


    // =========================================================
    // ALIGNMENT
    // =========================================================

    private long align(
            long offset,
            int alignment) {

        long remainder =
                offset % alignment;

        if (remainder == 0) {

            return offset;
        }

        return Math.addExact(
                offset,
                alignment - remainder);
    }


    // =========================================================
    // RAW TENSOR
    // =========================================================

    private record RawTensor(
            String name,
            KAITensorType type,
            long[] shape,
            long offset) {
    }


    // =========================================================
    // READER
    // =========================================================

    private static final class Reader {

        private static final int WINDOW_BYTES = 1024 * 1024;
        private static final ValueLayout.OfByte BYTE = ValueLayout.JAVA_BYTE;
        private static final ValueLayout.OfShort LE_SHORT =
                ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
        private static final ValueLayout.OfInt LE_INT =
                ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
        private static final ValueLayout.OfLong LE_LONG =
                ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
        private static final ValueLayout.OfFloat LE_FLOAT =
                ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
        private static final ValueLayout.OfDouble LE_DOUBLE =
                ValueLayout.JAVA_DOUBLE_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

        private final KAIGGUFStorage storage;
        private long position;
        private MemorySegment window;
        private long windowStart = -1L;

        private Reader(KAIGGUFStorage storage) {
            this.storage = Objects.requireNonNull(storage, "storage");
        }

        long position() { return position; }

        byte readInt8() {
            MemorySegment b = require(1);
            byte v = b.get(BYTE, 0L);
            position += 1;
            return v;
        }

        short readUInt8() { return (short) Byte.toUnsignedInt(readInt8()); }

        short readInt16() {
            MemorySegment b = require(Short.BYTES);
            short v = b.get(LE_SHORT, 0L);
            position += Short.BYTES;
            return v;
        }

        int readUInt16() { return Short.toUnsignedInt(readInt16()); }

        int readInt32() {
            MemorySegment b = require(Integer.BYTES);
            int v = b.get(LE_INT, 0L);
            position += Integer.BYTES;
            return v;
        }

        long readUInt32() { return Integer.toUnsignedLong(readInt32()); }

        long readInt64() {
            MemorySegment b = require(Long.BYTES);
            long v = b.get(LE_LONG, 0L);
            position += Long.BYTES;
            return v;
        }

        long readUInt64() {
            long value = readInt64();
            if (value < 0) {
                throw new IllegalArgumentException("GGUF uint64 exceeds Java long");
            }
            return value;
        }

        float readFloat32() {
            MemorySegment b = require(Float.BYTES);
            float v = b.get(LE_FLOAT, 0L);
            position += Float.BYTES;
            return v;
        }

        double readFloat64() {
            MemorySegment b = require(Double.BYTES);
            double v = b.get(LE_DOUBLE, 0L);
            position += Double.BYTES;
            return v;
        }

        boolean readBoolean() { return readUInt8() != 0; }

        String readString() {
            long lengthLong = readUInt64();
            if (lengthLong > MAX_STRING_BYTES) {
                throw new IllegalArgumentException("GGUF string too large: " + lengthLong);
            }
            int length = Math.toIntExact(lengthLong);
            byte[] bytes = new byte[length];
            if (length > 0) {
                MemorySegment b = require(length);
                MemorySegment.copy(b, BYTE, 0L, bytes, 0, length);
                position += length;
            }
            return new String(bytes, java.nio.charset.StandardCharsets.UTF_8);
        }

        private MemorySegment require(int bytes) {
            if (bytes < 0 || position > storage.size() - bytes) {
                throw new IllegalArgumentException(
                        "Unexpected end of GGUF at offset " + position
                        + ", required=" + bytes
                        + ", size=" + storage.size());
            }
            long windowEnd = windowStart >= 0 && window != null
                    ? windowStart + window.byteSize()
                    : -1L;
            if (window == null || position < windowStart || position + bytes > windowEnd) {
                long length = Math.min(
                        storage.size() - position,
                        Math.max((long) WINDOW_BYTES, (long) bytes));
                window = storage.segment(position, length).asReadOnly();
                windowStart = position;
            }
            return window.asSlice(position - windowStart, bytes).asReadOnly();
        }
    }
}
