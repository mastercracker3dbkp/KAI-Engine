package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 CPU-only Java adaptation of llama.cpp block_q4_Kx8.
 *
 * llama.cpp interleaves eight output rows and keeps compact Q4_K metadata so a
 * single GEMV kernel advances eight outputs together. V6.32.0 keeps the
 * 1024-byte interleaved quant stripe off-heap and exposes it once as a
 * MemorySegment, so the hot kernel can issue direct 256-bit ByteVector loads
 * without getLong -> long[] -> LongVector staging. The small decoded scale/min
 * metadata remains in heap arrays. This preserves the 8-output topology without paying
 * the V6.32.0 LOWREG 512-byte float-expanded metadata stripe per block.
 *
 * Per 8-row x Q4_K superblock:
 *   d[8] + dmin[8]       = 64 bytes (heap FP32 execution metadata)
 *   scales[8][8]         = 64 bytes (decoded 6-bit values)
 *   mins[8][8]           = 64 bytes (decoded 6-bit values)
 *   qs[4][32][8]         = 1024 bytes (direct, position-major output lanes)
 * Total execution representation = 1216 bytes vs 1536 bytes in old LOWREG.
 */
final class KAIQ4KLlamaX8RepackedMatrix {
    static final int TILE_ROWS = 8;
    static final int SUB_BLOCKS = 8;
    static final int GROUPS = 4;
    static final int POSITIONS_PER_GROUP = 32;
    static final int Q_BLOCK_BYTES = 1024;
    static final int EXECUTION_BYTES_PER_BLOCK = 1216;

    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4k.llamaX8", "true"));
    private static final AtomicLong MATRICES = new AtomicLong();
    private static final AtomicLong DIRECT_BYTES = new AtomicLong();
    private static final AtomicLong HEAP_BYTES = new AtomicLong();
    private static final AtomicLong BUILD_NANOS = new AtomicLong();
    private static final AtomicLong SKIPPED = new AtomicLong();
    private static final AtomicLong FAILED = new AtomicLong();

    private final String name;
    private final int rows;
    private final int cols;
    private final int blocks;
    private final int tiles;
    private final float[] d;
    private final float[] dmin;
    private final byte[] scales;
    private final byte[] mins;
    private final ByteBuffer quants;
    private final MemorySegment quantsSegment;

    private KAIQ4KLlamaX8RepackedMatrix(
            String name, int rows, int cols, int blocks, int tiles,
            float[] d, float[] dmin, byte[] scales, byte[] mins, ByteBuffer quants) {
        this.name = name;
        this.rows = rows;
        this.cols = cols;
        this.blocks = blocks;
        this.tiles = tiles;
        this.d = d;
        this.dmin = dmin;
        this.scales = scales;
        this.mins = mins;
        this.quants = quants.asReadOnlyBuffer().order(ByteOrder.nativeOrder());
        this.quantsSegment = MemorySegment.ofBuffer(this.quants);
    }

    static boolean globallyEligible() {
        return ENABLED
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() == 256
                && KAIQ4KVectorApiKernel.lanes() == 8;
    }

    static KAIQ4KLlamaX8RepackedMatrix maybeCreate(
            String name, ByteBuffer source, int rows, int cols) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(source, "source");
        if (!globallyEligible() || rows <= 0 || cols <= 0
                || cols % KAIQ4_KCodec.BLOCK_ELEMENTS != 0) {
            SKIPPED.incrementAndGet();
            return null;
        }

        long start = System.nanoTime();
        try {
            int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
            int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
            int tileBlocks = Math.multiplyExact(tiles, blocks);
            int laneMetadata = Math.multiplyExact(tileBlocks, TILE_ROWS);
            int subMetadata = Math.multiplyExact(laneMetadata, SUB_BLOCKS);
            long qBytesLong = Math.multiplyExact((long) tileBlocks, Q_BLOCK_BYTES);
            if (qBytesLong > Integer.MAX_VALUE) {
                SKIPPED.incrementAndGet();
                return null;
            }

            float[] d = new float[laneMetadata];
            float[] dmin = new float[laneMetadata];
            byte[] scales = new byte[subMetadata];
            byte[] mins = new byte[subMetadata];
            ByteBuffer q = ByteBuffer.allocateDirect((int) qBytesLong).order(ByteOrder.nativeOrder());
            ByteBuffer src = source.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
            int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));

            for (int tile = 0; tile < tiles; tile++) {
                int firstRow = tile * TILE_ROWS;
                for (int block = 0; block < blocks; block++) {
                    int tileBlock = tile * blocks + block;
                    int laneBase = tileBlock * TILE_ROWS;
                    int subBase = tileBlock * SUB_BLOCKS * TILE_ROWS;
                    int qBase = tileBlock * Q_BLOCK_BYTES;
                    for (int lane = 0; lane < TILE_ROWS; lane++) {
                        int row = firstRow + lane;
                        if (row >= rows) continue;
                        int srcBlock = Math.addExact(Math.multiplyExact(row, rowBytes),
                                block * KAIQ4_KCodec.BLOCK_BYTES);
                        d[laneBase + lane] = Float.float16ToFloat(src.getShort(srcBlock));
                        dmin[laneBase + lane] = Float.float16ToFloat(src.getShort(srcBlock + 2));
                        int srcScales = srcBlock + 4;
                        for (int sub = 0; sub < SUB_BLOCKS; sub++) {
                            int meta = subBase + sub * TILE_ROWS + lane;
                            scales[meta] = (byte) KAIQ4_KCodec.scaleForVector(src, srcScales, sub);
                            mins[meta] = (byte) KAIQ4_KCodec.minForVector(src, srcScales, sub);
                        }

                    }

                    // llama.cpp packs eight output columns together. Build one
                    // native-order 64-bit lane word per Q4 position so the hot
                    // kernel later consumes it with one getLong().
                    for (int group = 0; group < GROUPS; group++) {
                        int dstGroup = qBase + group * POSITIONS_PER_GROUP * TILE_ROWS;
                        for (int pos = 0; pos < POSITIONS_PER_GROUP; pos++) {
                            long word = 0L;
                            for (int lane = 0; lane < TILE_ROWS; lane++) {
                                int row = firstRow + lane;
                                int value = 0;
                                if (row < rows) {
                                    int srcBlock = Math.addExact(Math.multiplyExact(row, rowBytes),
                                            block * KAIQ4_KCodec.BLOCK_BYTES);
                                    value = src.get(srcBlock + 16 + group * POSITIONS_PER_GROUP + pos) & 0xff;
                                }
                                int shift = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN
                                        ? lane * 8 : (TILE_ROWS - 1 - lane) * 8;
                                word |= (long) value << shift;
                            }
                            q.putLong(dstGroup + pos * TILE_ROWS, word);
                        }
                    }
                }
            }

            long heap = (long) d.length * Float.BYTES
                    + (long) dmin.length * Float.BYTES
                    + scales.length + mins.length;
            MATRICES.incrementAndGet();
            DIRECT_BYTES.addAndGet(qBytesLong);
            HEAP_BYTES.addAndGet(heap);
            BUILD_NANOS.addAndGet(System.nanoTime() - start);
            return new KAIQ4KLlamaX8RepackedMatrix(
                    name, rows, cols, blocks, tiles, d, dmin, scales, mins, q);
        } catch (Throwable failure) {
            FAILED.incrementAndGet();
            BUILD_NANOS.addAndGet(System.nanoTime() - start);
            return null;
        }
    }

    String name() { return name; }
    int rows() { return rows; }
    int cols() { return cols; }
    int blocks() { return blocks; }
    int tiles() { return tiles; }
    int validRowsInTile(int tile) {
        return Math.max(0, Math.min(TILE_ROWS, rows - tile * TILE_ROWS));
    }
    int tileBlock(int tile, int block) { return tile * blocks + block; }
    int laneMetadataBase(int tileBlock) { return tileBlock * TILE_ROWS; }
    int subMetadataBase(int tileBlock, int sub) {
        return (tileBlock * SUB_BLOCKS + sub) * TILE_ROWS;
    }
    int qBlockBase(int tileBlock) { return tileBlock * Q_BLOCK_BYTES; }
    float[] d() { return d; }
    float[] dmin() { return dmin; }
    byte[] scales() { return scales; }
    byte[] mins() { return mins; }
    ByteBuffer quants() { return quants.asReadOnlyBuffer().order(ByteOrder.nativeOrder()); }
    MemorySegment quantsSegment() { return quantsSegment; }
    long directByteSize() { return quants.capacity(); }
    long heapByteSize() {
        return (long) d.length * Float.BYTES + (long) dmin.length * Float.BYTES
                + scales.length + mins.length;
    }
    long executionByteSize() { return directByteSize() + heapByteSize(); }

    static boolean enabled() { return ENABLED; }
    static void resetStats() {
        MATRICES.set(0L); DIRECT_BYTES.set(0L); HEAP_BYTES.set(0L);
        BUILD_NANOS.set(0L); SKIPPED.set(0L); FAILED.set(0L);
    }
    static long matrixCount() { return MATRICES.get(); }
    static long directBytes() { return DIRECT_BYTES.get(); }
    static long heapBytes() { return HEAP_BYTES.get(); }
    static long buildNanos() { return BUILD_NANOS.get(); }
    static long skippedCount() { return SKIPPED.get(); }
    static long failedCount() { return FAILED.get(); }
}
