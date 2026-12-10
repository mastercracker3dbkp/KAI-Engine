package cl.mc3d.kai.llama;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Objects;
import java.util.ArrayList;
import java.util.List;

/**
 * Physical storage provider for LLAMA KV caches.
 *
 * <p>V6.35.0 makes native/off-heap F32 storage the production default so a
 * large context does not consume the Java heap.  A heap provider remains
 * available for small probes and diagnostics through
 * {@code -Dkai.llama.kv.storage=heap}.</p>
 */
public abstract class KAIKVCacheProvider implements AutoCloseable {

    static final ValueLayout.OfFloat F32 =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.nativeOrder());

    /** Physical F32 storage owned by a provider. */
    interface FloatStorage {
        long elements();
        boolean offHeap();
        float get(long index);
        void set(long index, float value);
        void copyFrom(float[] source, int sourceOffset, long destinationOffset, int count);
        void copyTo(long sourceOffset, float[] destination, int destinationOffset, int count);
        void clear(long fromElement, long elementCount);
        float[] heapArrayOrNull();
        MemorySegment segmentOrNull();
        /** Physical host storage has actually been allocated. */
        default boolean materialized() { return true; }
    }

    /** Human-readable implementation name used by diagnostics. */
    public abstract String name();

    /** Main location. Off-heap native storage is still host RAM. */
    public KAITensorLocation location() {
        return KAITensorLocation.RAM;
    }

    /** Allocate one F32 vector. Lifetime belongs to this provider. */
    abstract FloatStorage allocateFloats(long elements);

    /** True when this provider stores KV outside the Java heap. */
    public abstract boolean offHeap();

    /** Native bytes reserved by this provider. Heap providers return zero. */
    public abstract long nativeBytesAllocated();

    /** Heap bytes reserved by this provider. Native providers return zero. */
    public abstract long heapBytesAllocated();

    /** Provider close never exposes a checked exception to the runtime. */
    @Override
    public abstract void close();

    /**
     * Production provider. Native/off-heap is the default; heap exists only as
     * an explicit compatibility/debug switch.
     */
    public static KAIKVCacheProvider systemDefault() {
        String configured = System.getProperty("kai.llama.kv.storage", "offheap")
                .trim().toLowerCase(Locale.ROOT);
        if (configured.equals("heap") || configured.equals("onheap")) {
            return heapF32();
        }
        if (!configured.equals("offheap") && !configured.equals("native")) {
            throw new IllegalArgumentException(
                    "Unsupported kai.llama.kv.storage='" + configured
                    + "' (expected offheap|heap)");
        }
        return offHeapF32();
    }

    public static KAIKVCacheProvider offHeapF32() {
        return new NativeF32Provider();
    }

    public static KAIKVCacheProvider heapF32() {
        return new HeapF32Provider();
    }

    /**
     * Host-failover provider for GPU-primary contexts.  Logical capacity is
     * declared up front but native pages are reserved only when a CPU path
     * actually writes K/V.  Growth is geometric and old native arenas are
     * released immediately, so short CPU warmups do not reserve the full
     * context-sized mirror.
     */
    public static KAIKVCacheProvider growableOffHeapF32() {
        return new GrowableNativeF32Provider();
    }

    /** Exact F32 K+V byte estimate for one decoder context. */
    public static KAIKVCacheEstimate estimateF32(
            int layerCount,
            int capacity,
            int kvHeadCount,
            int headDim) {
        if (layerCount <= 0 || capacity <= 0 || kvHeadCount <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("invalid KV cache dimensions");
        }
        long perSideElements = Math.multiplyExact(
                Math.multiplyExact(
                        Math.multiplyExact((long) layerCount, (long) capacity),
                        (long) kvHeadCount),
                (long) headDim);
        long perSideBytes = Math.multiplyExact(perSideElements, (long) Float.BYTES);
        return new KAIKVCacheEstimate(
                layerCount, capacity, kvHeadCount, headDim,
                perSideBytes, perSideBytes, Math.addExact(perSideBytes, perSideBytes));
    }

    /** Immutable geometry + size estimate used before allocating the context. */
    public record KAIKVCacheEstimate(
            int layerCount,
            int capacity,
            int kvHeadCount,
            int headDim,
            long keyBytes,
            long valueBytes,
            long totalBytes) {
    }

    private static final class NativeF32Provider extends KAIKVCacheProvider {
        private final Arena arena = Arena.ofShared();
        private long nativeBytes;
        private boolean closed;

        @Override
        public synchronized String name() {
            return "NATIVE_OFFHEAP_F32";
        }

        @Override
        synchronized FloatStorage allocateFloats(long elements) {
            ensureOpen();
            if (elements <= 0) throw new IllegalArgumentException("elements <= 0");
            long bytes = Math.multiplyExact(elements, (long) Float.BYTES);
            MemorySegment segment = arena.allocate(bytes, Float.BYTES);
            nativeBytes = Math.addExact(nativeBytes, bytes);
            return new NativeFloatStorage(segment, elements);
        }

        @Override public boolean offHeap() { return true; }
        @Override public synchronized long nativeBytesAllocated() { return nativeBytes; }
        @Override public long heapBytesAllocated() { return 0L; }

        @Override
        public synchronized void close() {
            if (closed) return;
            closed = true;
            arena.close();
        }

        private void ensureOpen() {
            if (closed) throw new IllegalStateException("KV provider is closed");
        }
    }

    private static final class GrowableNativeF32Provider extends KAIKVCacheProvider {
        private final List<GrowableNativeFloatStorage> storages = new ArrayList<>();
        private long nativeBytes;
        private boolean closed;

        @Override public synchronized String name() { return "GROWABLE_OFFHEAP_F32"; }

        @Override
        synchronized FloatStorage allocateFloats(long elements) {
            ensureOpen();
            if (elements <= 0) throw new IllegalArgumentException("elements <= 0");
            GrowableNativeFloatStorage storage = new GrowableNativeFloatStorage(this, elements);
            storages.add(storage);
            return storage;
        }

        synchronized void resize(long oldBytes, long newBytes) {
            ensureOpen();
            nativeBytes = Math.addExact(Math.subtractExact(nativeBytes, oldBytes), newBytes);
        }

        @Override public boolean offHeap() { return true; }
        @Override public synchronized long nativeBytesAllocated() { return nativeBytes; }
        @Override public long heapBytesAllocated() { return 0L; }

        @Override
        public synchronized void close() {
            if (closed) return;
            closed = true;
            for (GrowableNativeFloatStorage storage : storages) {
                try { storage.closeStorage(); } catch (Throwable ignored) { }
            }
            storages.clear();
            nativeBytes = 0L;
        }

        private void ensureOpen() {
            if (closed) throw new IllegalStateException("KV provider is closed");
        }
    }

    private static final class HeapF32Provider extends KAIKVCacheProvider {
        private long heapBytes;
        private boolean closed;

        @Override public String name() { return "JAVA_HEAP_F32"; }

        @Override
        synchronized FloatStorage allocateFloats(long elements) {
            ensureOpen();
            if (elements <= 0 || elements > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("heap KV vector too large: " + elements);
            }
            float[] array = new float[(int) elements];
            heapBytes = Math.addExact(heapBytes, Math.multiplyExact(elements, (long) Float.BYTES));
            return new HeapFloatStorage(array);
        }

        @Override public boolean offHeap() { return false; }
        @Override public long nativeBytesAllocated() { return 0L; }
        @Override public synchronized long heapBytesAllocated() { return heapBytes; }
        @Override public synchronized void close() { closed = true; }
        private void ensureOpen() {
            if (closed) throw new IllegalStateException("KV provider is closed");
        }
    }

    private static final class NativeFloatStorage implements FloatStorage {
        private final MemorySegment segment;
        private final long elements;

        NativeFloatStorage(MemorySegment segment, long elements) {
            this.segment = Objects.requireNonNull(segment, "segment");
            this.elements = elements;
        }

        @Override public long elements() { return elements; }
        @Override public boolean offHeap() { return true; }

        @Override
        public float get(long index) {
            checkIndex(index);
            return segment.get(F32, Math.multiplyExact(index, (long) Float.BYTES));
        }

        @Override
        public void set(long index, float value) {
            checkIndex(index);
            segment.set(F32, Math.multiplyExact(index, (long) Float.BYTES), value);
        }

        @Override
        public void copyFrom(float[] source, int sourceOffset, long destinationOffset, int count) {
            Objects.requireNonNull(source, "source");
            checkRange(destinationOffset, count);
            if (sourceOffset < 0 || count < 0 || sourceOffset + count > source.length) {
                throw new IndexOutOfBoundsException("source range");
            }
            long srcByteOffset = Math.multiplyExact((long) sourceOffset, (long) Float.BYTES);
            long dstByteOffset = Math.multiplyExact(destinationOffset, (long) Float.BYTES);
            long byteLength = Math.multiplyExact((long) count, (long) Float.BYTES);
            segment.asSlice(dstByteOffset, byteLength).copyFrom(
                    MemorySegment.ofArray(source).asSlice(srcByteOffset, byteLength));
        }

        @Override
        public void copyTo(long sourceOffset, float[] destination, int destinationOffset, int count) {
            Objects.requireNonNull(destination, "destination");
            checkRange(sourceOffset, count);
            if (destinationOffset < 0 || count < 0 || destinationOffset + count > destination.length) {
                throw new IndexOutOfBoundsException("destination range");
            }
            long srcByteOffset = Math.multiplyExact(sourceOffset, (long) Float.BYTES);
            long dstByteOffset = Math.multiplyExact((long) destinationOffset, (long) Float.BYTES);
            long byteLength = Math.multiplyExact((long) count, (long) Float.BYTES);
            MemorySegment.ofArray(destination).asSlice(dstByteOffset, byteLength).copyFrom(
                    segment.asSlice(srcByteOffset, byteLength));
        }

        @Override
        public void clear(long fromElement, long elementCount) {
            checkRange(fromElement, elementCount);
            if (elementCount == 0) return;
            long byteOffset = Math.multiplyExact(fromElement, (long) Float.BYTES);
            long byteLength = Math.multiplyExact(elementCount, (long) Float.BYTES);
            segment.asSlice(byteOffset, byteLength).fill((byte) 0);
        }

        @Override public float[] heapArrayOrNull() { return null; }
        @Override public MemorySegment segmentOrNull() { return segment; }

        private void checkIndex(long index) {
            if (index < 0 || index >= elements) throw new IndexOutOfBoundsException("index=" + index);
        }
        private void checkRange(long from, long count) {
            if (from < 0 || count < 0 || from > elements || count > elements - from) {
                throw new IndexOutOfBoundsException("range=" + from + "+" + count + "/" + elements);
            }
        }
    }

    /**
     * Native storage with a fixed logical maximum and lazy physical capacity.
     * The segment grows to the next power-of-two element count required by a
     * host write.  This is intentionally a host failover surface, not the
     * authoritative GPU KV allocation.
     */
    private static final class GrowableNativeFloatStorage implements FloatStorage {
        private final GrowableNativeF32Provider owner;
        private final long elements;
        private Arena arena;
        private MemorySegment segment;
        private long allocatedElements;
        private boolean closed;

        GrowableNativeFloatStorage(GrowableNativeF32Provider owner, long elements) {
            this.owner = Objects.requireNonNull(owner, "owner");
            this.elements = elements;
        }

        @Override public long elements() { return elements; }
        @Override public boolean offHeap() { return true; }
        @Override public synchronized boolean materialized() { return allocatedElements > 0; }

        @Override public synchronized float get(long index) {
            checkIndex(index); requireAllocated(index + 1);
            return segment.get(F32, Math.multiplyExact(index, (long) Float.BYTES));
        }
        @Override public synchronized void set(long index, float value) {
            checkIndex(index); ensureCapacity(index + 1);
            segment.set(F32, Math.multiplyExact(index, (long) Float.BYTES), value);
        }
        @Override public synchronized void copyFrom(float[] source,int sourceOffset,long destinationOffset,int count) {
            Objects.requireNonNull(source,"source"); checkRange(destinationOffset,count);
            if(sourceOffset<0||count<0||sourceOffset+count>source.length) throw new IndexOutOfBoundsException("source range");
            ensureCapacity(destinationOffset + count);
            if(count==0)return;
            long src=Math.multiplyExact((long)sourceOffset,(long)Float.BYTES);
            long dst=Math.multiplyExact(destinationOffset,(long)Float.BYTES);
            long bytes=Math.multiplyExact((long)count,(long)Float.BYTES);
            segment.asSlice(dst,bytes).copyFrom(MemorySegment.ofArray(source).asSlice(src,bytes));
        }
        @Override public synchronized void copyTo(long sourceOffset,float[] destination,int destinationOffset,int count) {
            Objects.requireNonNull(destination,"destination"); checkRange(sourceOffset,count);
            if(destinationOffset<0||count<0||destinationOffset+count>destination.length) throw new IndexOutOfBoundsException("destination range");
            requireAllocated(sourceOffset + count);
            if(count==0)return;
            long src=Math.multiplyExact(sourceOffset,(long)Float.BYTES);
            long dst=Math.multiplyExact((long)destinationOffset,(long)Float.BYTES);
            long bytes=Math.multiplyExact((long)count,(long)Float.BYTES);
            MemorySegment.ofArray(destination).asSlice(dst,bytes).copyFrom(segment.asSlice(src,bytes));
        }
        @Override public synchronized void clear(long fromElement,long elementCount) {
            checkRange(fromElement,elementCount);
            if(elementCount==0||allocatedElements==0||fromElement>=allocatedElements)return;
            long end=Math.min(allocatedElements,Math.addExact(fromElement,elementCount));
            long bytes=Math.multiplyExact(end-fromElement,(long)Float.BYTES);
            segment.asSlice(Math.multiplyExact(fromElement,(long)Float.BYTES),bytes).fill((byte)0);
        }
        @Override public float[] heapArrayOrNull(){return null;}
        @Override public synchronized MemorySegment segmentOrNull(){return segment;}

        private void ensureCapacity(long requiredElements) {
            if(requiredElements<=allocatedElements)return;
            if(requiredElements>elements)throw new IndexOutOfBoundsException("required="+requiredElements+" max="+elements);
            long next=allocatedElements==0?Math.min(elements,1024L):allocatedElements;
            while(next<requiredElements){
                long doubled=Math.multiplyExact(next,2L);
                next=Math.min(elements,doubled);
                if(next<requiredElements&&next==elements)throw new IndexOutOfBoundsException("required="+requiredElements+" max="+elements);
            }
            Arena nextArena=Arena.ofShared();
            long nextBytes=Math.multiplyExact(next,(long)Float.BYTES);
            MemorySegment nextSegment=nextArena.allocate(nextBytes,Float.BYTES);
            long oldBytes=Math.multiplyExact(allocatedElements,(long)Float.BYTES);
            if(segment!=null&&oldBytes>0) nextSegment.asSlice(0,oldBytes).copyFrom(segment.asSlice(0,oldBytes));
            Arena oldArena=arena;
            arena=nextArena; segment=nextSegment; allocatedElements=next;
            owner.resize(oldBytes,nextBytes);
            if(oldArena!=null) oldArena.close();
        }
        private void requireAllocated(long requiredElements){
            if(requiredElements>allocatedElements) throw new KAIKVHostMirrorUnavailableException(
                    "KV host mirror is not materialized through element "+requiredElements+
                    " (allocated="+allocatedElements+"). Device-resident context replay is required.");
        }
        private void checkIndex(long index){if(index<0||index>=elements)throw new IndexOutOfBoundsException("index="+index);}
        private void checkRange(long from,long count){if(from<0||count<0||from>elements||count>elements-from)throw new IndexOutOfBoundsException("range="+from+"+"+count+"/"+elements);}
        synchronized void closeStorage(){
            if(closed)return;closed=true;long oldBytes=Math.multiplyExact(allocatedElements,(long)Float.BYTES);
            Arena old=arena;arena=null;segment=null;allocatedElements=0;
            if(!owner.closed) owner.resize(oldBytes,0L);
            if(old!=null)old.close();
        }
    }

    private static final class HeapFloatStorage implements FloatStorage {
        private final float[] array;
        HeapFloatStorage(float[] array) { this.array = Objects.requireNonNull(array, "array"); }
        @Override public long elements() { return array.length; }
        @Override public boolean offHeap() { return false; }
        @Override public float get(long index) { return array[Math.toIntExact(index)]; }
        @Override public void set(long index, float value) { array[Math.toIntExact(index)] = value; }
        @Override public void copyFrom(float[] source, int sourceOffset, long destinationOffset, int count) {
            System.arraycopy(source, sourceOffset, array, Math.toIntExact(destinationOffset), count);
        }
        @Override public void copyTo(long sourceOffset, float[] destination, int destinationOffset, int count) {
            System.arraycopy(array, Math.toIntExact(sourceOffset), destination, destinationOffset, count);
        }
        @Override public void clear(long fromElement, long elementCount) {
            java.util.Arrays.fill(array, Math.toIntExact(fromElement), Math.toIntExact(fromElement + elementCount), 0.0f);
        }
        @Override public float[] heapArrayOrNull() { return array; }
        @Override public MemorySegment segmentOrNull() { return null; }
    }
}
