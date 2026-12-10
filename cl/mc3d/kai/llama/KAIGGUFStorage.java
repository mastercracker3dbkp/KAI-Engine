package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * V6.32.0 long-addressable GGUF backing storage.
 *
 * MemorySegment is the primary representation on the Java-25 target.  The
 * ByteBuffer view remains only as a compatibility adapter for historical
 * kernels/probes that have not yet been retired.  Production tensor loading
 * should prefer segment(offset,length).
 */
interface KAIGGUFStorage extends AutoCloseable {

    long size();

    /**
     * Primary zero-copy/read-only view [offset, offset+length).
     */
    default MemorySegment segment(long offset, long length) {
        ByteBuffer legacy = slice(offset, length);
        return MemorySegment.ofBuffer(legacy).asReadOnly();
    }

    /**
     * Compatibility ByteBuffer view.  A single compatibility window must fit
     * in ByteBuffer's int index range.  Core Java-25 KAI code should use
     * segment() instead.
     */
    ByteBuffer slice(long offset, long length);

    boolean isWindowed();

    String kind();

    @Override
    void close();

    static ByteBuffer byteBufferView(MemorySegment segment) {
        if (segment.byteSize() > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                    "MemorySegment exceeds ByteBuffer compatibility range: " + segment.byteSize());
        }
        return segment.asByteBuffer().asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
    }
}
