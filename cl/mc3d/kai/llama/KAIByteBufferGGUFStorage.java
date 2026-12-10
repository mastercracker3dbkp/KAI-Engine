package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/** Storage compatibility path for synthetic/in-memory GGUF data <= 2 GiB. */
final class KAIByteBufferGGUFStorage implements KAIGGUFStorage {

    private ByteBuffer buffer;
    private MemorySegment segment;

    KAIByteBufferGGUFStorage(ByteBuffer source) {
        this.buffer = Objects.requireNonNull(source, "source")
                .asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        this.segment = MemorySegment.ofBuffer(this.buffer).asReadOnly();
    }

    @Override
    public long size() {
        ensureOpen();
        return segment.byteSize();
    }

    @Override
    public MemorySegment segment(long offset, long length) {
        ensureOpen();
        checkRange(offset, length, segment.byteSize());
        return segment.asSlice(offset, length).asReadOnly();
    }

    @Override
    public ByteBuffer slice(long offset, long length) {
        return KAIGGUFStorage.byteBufferView(segment(offset, length));
    }

    @Override
    public boolean isWindowed() { return false; }

    @Override
    public String kind() { return "MEMORYSEGMENT_OF_BYTEBUFFER"; }

    @Override
    public void close() {
        segment = null;
        buffer = null;
    }

    private void ensureOpen() {
        if (segment == null) throw new IllegalStateException("GGUF storage is closed");
    }

    static void checkRange(long offset, long length, long size) {
        if (offset < 0 || length < 0 || offset > size || length > size - offset) {
            throw new IndexOutOfBoundsException(
                    "GGUF storage range outside file: offset=" + offset
                    + " length=" + length + " size=" + size);
        }
    }
}
