package cl.mc3d.kai.llama;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * V6.32.0 RAM storage for multi-GB GGUF using MemorySegment as the physical
 * representation.  256 MiB segments avoid ByteBuffer's int-addressing limit
 * during FileChannel reads; tensor views contained in a segment are zero-copy.
 * Cross-segment requests are copied into storage-owned MemorySegment memory.
 */
final class KAISegmentedRamGGUFStorage implements KAIGGUFStorage {

    static final int SEGMENT_BYTES = 256 * 1024 * 1024;

    private final long size;
    private Arena arena;
    private MemorySegment[] segments;
    private List<MemorySegment> stitched;

    KAISegmentedRamGGUFStorage(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        this.arena = Arena.ofShared();
        this.stitched = new ArrayList<>();
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            this.size = channel.size();
            int count = Math.toIntExact((size + SEGMENT_BYTES - 1L) / SEGMENT_BYTES);
            this.segments = new MemorySegment[count];
            long fileOffset = 0L;
            for (int i = 0; i < count; i++) {
                int bytes = (int) Math.min((long) SEGMENT_BYTES, size - fileOffset);
                MemorySegment segment = arena.allocate(bytes, 64);
                ByteBuffer write = segment.asByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
                long pos = fileOffset;
                while (write.hasRemaining()) {
                    int n = channel.read(write, pos);
                    if (n < 0) throw new IOException("Unexpected EOF loading GGUF RAM segment");
                    if (n == 0) continue;
                    pos += n;
                }
                segments[i] = segment.asReadOnly();
                fileOffset += bytes;
            }
        } catch (Throwable ex) {
            close();
            if (ex instanceof IOException io) throw io;
            throw new IOException("Unable to load GGUF into MemorySegment RAM", ex);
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
        if (length == 0L) return MemorySegment.ofArray(new byte[0]).asReadOnly();

        int first = Math.toIntExact(offset / SEGMENT_BYTES);
        int last = Math.toIntExact((offset + length - 1L) / SEGMENT_BYTES);
        long inFirst = offset % SEGMENT_BYTES;

        if (first == last) {
            return segments[first].asSlice(inFirst, length).asReadOnly();
        }

        // Tensor crossings are uncommon because GGUF tensors are aligned, but
        // the storage contract still supports them without a ByteBuffer bridge.
        MemorySegment out = arena.allocate(length, 64);
        long cursor = offset;
        long remaining = length;
        long dst = 0L;
        while (remaining > 0L) {
            int seg = Math.toIntExact(cursor / SEGMENT_BYTES);
            long segOff = cursor % SEGMENT_BYTES;
            long copy = Math.min(remaining, segments[seg].byteSize() - segOff);
            MemorySegment.copy(segments[seg], segOff, out, dst, copy);
            cursor += copy;
            dst += copy;
            remaining -= copy;
        }
        MemorySegment readOnly = out.asReadOnly();
        stitched.add(readOnly); // lifetime is tied to the storage Arena.
        return readOnly;
    }

    @Override
    public ByteBuffer slice(long offset, long length) {
        return KAIGGUFStorage.byteBufferView(segment(offset, length));
    }

    @Override
    public boolean isWindowed() { return true; }

    @Override
    public String kind() { return "RAM_MEMORYSEGMENT_SEGMENTED"; }

    @Override
    public void close() {
        segments = null;
        if (stitched != null) stitched.clear();
        stitched = null;
        Arena a = arena;
        arena = null;
        if (a != null) {
            try { a.close(); } catch (Throwable ignored) { }
        }
    }

    private void ensureOpen() {
        if (segments == null || arena == null) {
            throw new IllegalStateException("GGUF storage is closed");
        }
    }
}
