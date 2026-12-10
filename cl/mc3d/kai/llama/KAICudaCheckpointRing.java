package cl.mc3d.kai.llama;

/**
 * V6.32.0 metadata-only checkpoint ring prepared for multi-token replay.
 * Production still commits the exact CPU mirror every token.
 */
final class KAICudaCheckpointRing {
    record Slot(int position, long epoch, boolean committed) { }
    private final Slot[] slots;
    private int next;
    KAICudaCheckpointRing(int capacity) { slots = new Slot[Math.max(2, capacity)]; }
    void record(int position, long epoch) { slots[next] = new Slot(position, epoch, true); next = (next + 1) % slots.length; }
    int capacity() { return slots.length; }
    int nextIndex() { return next; }
}
