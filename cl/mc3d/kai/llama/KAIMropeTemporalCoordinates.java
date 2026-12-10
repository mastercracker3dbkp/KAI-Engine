package cl.mc3d.kai.llama;

/**
 * Pure coordinate calculations for M-RoPE image patches and caller-supplied
 * temporal positions. No model-specific timestamp scale is inferred here.
 * Physical KV positions are managed independently by KAILlamaBatch.
 */
public final class KAIMropeTemporalCoordinates {
    private KAIMropeTemporalCoordinates() { }

    public static int temporalPosition(int base, int temporalOffset) {
        if (base < 0 || temporalOffset < 0) {
            throw new IllegalArgumentException("negative temporal coordinate");
        }
        return Math.addExact(base, temporalOffset);
    }

    public static int[] imagePatchPosition(int base, int temporal, int nx, int ny, int index) {
        if (base < 0 || temporal < base || nx <= 0 || ny <= 0
                || index < 0 || index >= Math.multiplyExact(nx, ny)) {
            throw new IllegalArgumentException("invalid temporal M-RoPE image grid/position");
        }
        return new int[]{temporal, Math.addExact(base, index % nx),
                Math.addExact(base, index / nx), 0};
    }

    public static int nextLogicalPosition(int base, int temporal, int nx, int ny) {
        if (base < 0 || temporal < base || nx <= 0 || ny <= 0) {
            throw new IllegalArgumentException("invalid M-RoPE cursor");
        }
        return Math.addExact(Math.max(base, temporal), Math.max(nx, ny));
    }
}
