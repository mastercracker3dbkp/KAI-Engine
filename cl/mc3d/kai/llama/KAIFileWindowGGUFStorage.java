package cl.mc3d.kai.llama;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Objects;

/**
 * V6.32.0 Java-25 GGUF mmap storage.
 *
 * The complete file is mapped once as a long-addressable MemorySegment. Tensor
 * views are MemorySegment.asSlice() operations, so a multi-GB GGUF no longer
 * needs one OS mmap per tensor and no ByteBuffer is introduced in the primary
 * path.  The legacy class name is retained to avoid unnecessary API churn.
 */
final class KAIFileWindowGGUFStorage implements KAIGGUFStorage {

    private final Path path;
    private final long size;
    private FileChannel channel;
    private Arena arena;
    private MemorySegment mapped;

    KAIFileWindowGGUFStorage(Path path) throws IOException {
        this.path = Objects.requireNonNull(path, "path");
        this.channel = FileChannel.open(path, StandardOpenOption.READ);
        this.size = channel.size();
        this.arena = Arena.ofShared();
        try {
            this.mapped = size == 0L
                    ? MemorySegment.ofArray(new byte[0]).asReadOnly()
                    : channel.map(FileChannel.MapMode.READ_ONLY, 0L, size, arena).asReadOnly();
        } catch (Throwable ex) {
            try { arena.close(); } catch (Throwable ignored) { }
            arena = null;
            try { channel.close(); } catch (Throwable ignored) { }
            channel = null;
            if (ex instanceof IOException io) throw io;
            throw new IOException("Unable to map GGUF as MemorySegment: " + path, ex);
        }
    }

    @Override
    public long size() {
        ensureOpen();
        return size;
    }

    @Override
    public MemorySegment segment(long offset, long length) {
        ensureOpen();
        KAIByteBufferGGUFStorage.checkRange(offset, length, size);
        return mapped.asSlice(offset, length).asReadOnly();
    }

    @Override
    public ByteBuffer slice(long offset, long length) {
        return KAIGGUFStorage.byteBufferView(segment(offset, length));
    }

    @Override
    public boolean isWindowed() { return true; }

    @Override
    public String kind() { return "MMAP_MEMORYSEGMENT"; }

    @Override
    public void close() {
        MemorySegment ignored = mapped;
        mapped = null;
        Arena a = arena;
        arena = null;
        if (a != null) {
            try { a.close(); } catch (Throwable ignoredClose) { }
        }
        FileChannel c = channel;
        channel = null;
        if (c != null) {
            try { c.close(); } catch (IOException ignoredClose) { }
        }
    }

    private void ensureOpen() {
        if (channel == null || mapped == null) {
            throw new IllegalStateException("GGUF storage is closed");
        }
    }
}
