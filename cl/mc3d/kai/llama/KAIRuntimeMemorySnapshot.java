package cl.mc3d.kai.llama;

import java.lang.management.BufferPoolMXBean;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;

/** Lightweight V6.32.0 runtime/GC/mapped-buffer snapshot; never triggers GC. */
public record KAIRuntimeMemorySnapshot(
        long heapUsedBytes,
        long heapCommittedBytes,
        long heapMaxBytes,
        long nonHeapUsedBytes,
        long gcCollections,
        long gcTimeMillis,
        long mappedBufferBytes,
        long mappedBufferCount,
        long mappedTotalCapacityBytes,
        long directBufferBytes,
        long directBufferCount) {

    public static KAIRuntimeMemorySnapshot capture() {
        MemoryUsage heap = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage();
        MemoryUsage nonHeap = ManagementFactory.getMemoryMXBean().getNonHeapMemoryUsage();
        long gcCount = 0L;
        long gcMillis = 0L;
        for (GarbageCollectorMXBean gc : ManagementFactory.getGarbageCollectorMXBeans()) {
            long count = gc.getCollectionCount();
            long time = gc.getCollectionTime();
            if (count > 0) gcCount += count;
            if (time > 0) gcMillis += time;
        }
        long mapped = 0L;
        long mappedCount = 0L;
        long mappedCapacity = 0L;
        long direct = 0L;
        long directCount = 0L;
        for (BufferPoolMXBean pool : ManagementFactory.getPlatformMXBeans(BufferPoolMXBean.class)) {
            if ("mapped".equalsIgnoreCase(pool.getName())) {
                mapped += Math.max(0L, pool.getMemoryUsed());
                mappedCount += Math.max(0L, pool.getCount());
                mappedCapacity += Math.max(0L, pool.getTotalCapacity());
            }
            if ("direct".equalsIgnoreCase(pool.getName())) {
                direct += Math.max(0L, pool.getMemoryUsed());
                directCount += Math.max(0L, pool.getCount());
            }
        }
        return new KAIRuntimeMemorySnapshot(
                Math.max(0L, heap.getUsed()),
                Math.max(0L, heap.getCommitted()),
                Math.max(0L, heap.getMax()),
                Math.max(0L, nonHeap.getUsed()),
                gcCount,
                gcMillis,
                mapped,
                mappedCount,
                mappedCapacity,
                direct,
                directCount);
    }

    public Delta deltaFrom(KAIRuntimeMemorySnapshot before) {
        if (before == null) throw new NullPointerException("before");
        return new Delta(
                heapUsedBytes - before.heapUsedBytes,
                heapCommittedBytes - before.heapCommittedBytes,
                gcCollections - before.gcCollections,
                gcTimeMillis - before.gcTimeMillis,
                mappedBufferBytes - before.mappedBufferBytes,
                mappedBufferCount - before.mappedBufferCount,
                mappedTotalCapacityBytes - before.mappedTotalCapacityBytes,
                directBufferBytes - before.directBufferBytes,
                directBufferCount - before.directBufferCount);
    }

    public record Delta(
            long heapUsedBytes,
            long heapCommittedBytes,
            long gcCollections,
            long gcTimeMillis,
            long mappedBufferBytes,
            long mappedBufferCount,
            long mappedTotalCapacityBytes,
            long directBufferBytes,
            long directBufferCount) { }
}
