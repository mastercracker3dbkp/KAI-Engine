package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.util.Objects;

/**
 * V6.54.9: zero-copy, read-only views of the last (expert) axis in a GGUF
 * [ne0, ne1, n_expert] tensor. No Java heap copy or eager dequantization.
 * Lifetime is owned by the KAILlamaModel/GGUF storage, NOT by this view.
 */
public final class KAIExpertTensorView {
    private final String name;
    private final KAITensorType type;
    private final int columns;
    private final int rows;
    private final int expertCount;
    private final long expertBytes;
    private final MemorySegment fullSegment;

    public KAIExpertTensorView(KAITensor tensor, MemorySegment data) {
        Objects.requireNonNull(tensor, "tensor");
        Objects.requireNonNull(data, "data");
        if (tensor.dimensions() != 3) {
            throw new IllegalArgumentException("Expected GGUF tensor with 3 dimensions: " + tensor.name());
        }
        this.name = tensor.name();
        this.type = tensor.type();
        this.columns = Math.toIntExact(tensor.dimension(0));
        this.rows = Math.toIntExact(tensor.dimension(1));
        this.expertCount = Math.toIntExact(tensor.dimension(2));
        if (columns <= 0 || rows <= 0 || expertCount <= 0 || type.blockBytes() <= 0) {
            throw new IllegalArgumentException("Unsupported MoE geometry/type for " + name + ": " + type);
        }
        if (columns % type.blockSize() != 0) {
            throw new IllegalArgumentException("MoE expert rows are not block aligned: " + name);
        }
        long elements = Math.multiplyExact((long) columns, rows);
        if (elements % type.blockSize() != 0) {
            throw new IllegalArgumentException("MoE expert plane is not quant block aligned: " + name);
        }
        this.expertBytes = Math.multiplyExact(elements / type.blockSize(), type.blockBytes());
        long total = Math.multiplyExact(expertBytes, expertCount);
        if (tensor.byteSize() != total || data.byteSize() != total) {
            throw new IllegalArgumentException("MoE GGUF byte length mismatch for " + name
                    + ": expected " + total + ", tensor=" + tensor.byteSize()
                    + ", storage=" + data.byteSize());
        }
        this.fullSegment = data.asReadOnly();
    }

    public static KAIExpertTensorView fromModel(KAILlamaModel model, String name) {
        Objects.requireNonNull(model, "model");
        KAITensor tensor = model.tensorStore().tensor(name);
        return new KAIExpertTensorView(tensor, model.tensorSegment(tensor));
    }

    public MemorySegment expertSegment(int expertIndex) {
        if (expertIndex < 0 || expertIndex >= expertCount)
            throw new IndexOutOfBoundsException("expert=" + expertIndex + ", count=" + expertCount);
        return fullSegment.asSlice(Math.multiplyExact((long) expertIndex, expertBytes), expertBytes)
                .asReadOnly();
    }
    public String name() { return name; }
    public KAITensorType type() { return type; }
    public int columns() { return columns; }
    public int rows() { return rows; }
    public int expertCount() { return expertCount; }
    public long expertBytes() { return expertBytes; }
    public long totalBytes() { return fullSegment.byteSize(); }
}
