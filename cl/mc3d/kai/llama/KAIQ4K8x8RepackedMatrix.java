package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 CPU-only Q4_K 8-row repack with tile-stripe transport.
 *
 * The GGUF tensor remains the source of truth. Each tile covers eight output
 * rows. Unlike V6.32.0, which stored [META,Q] once per Q4_K block, V6.32.0
 * stores one contiguous metadata stripe for every block followed by one
 * contiguous packed-Q stripe for every block:
 *
 *   tile = META[blocks * 512] | Q[blocks * 1024]
 *
 * Metadata within a block remains four groups of
 * [ds0(8f), dm0(8f), ds1(8f), dm1(8f)] and Q remains position-interleaved
 * across eight output rows. The arithmetic layout seen by the SIMD kernel is
 * therefore unchanged; only transport locality changes.
 *
 * For the 3584-column Qwen2 projections (14 Q4_K blocks), one worker now
 * crosses DirectByteBuffer -> heap twice per tile instead of 28 times.
 * No native API and no JDK-internal API is used.
 */
final class KAIQ4K8x8RepackedMatrix {
    static final int TILE_ROWS = 8;
    static final int GROUPS = 4;
    static final int POSITIONS_PER_GROUP = 32;

    static final int META_GROUP_BYTES = 128;
    static final int META_BLOCK_BYTES = GROUPS * META_GROUP_BYTES; // 512
    static final int DS0_OFFSET = 0;
    static final int DM0_OFFSET = 32;
    static final int DS1_OFFSET = 64;
    static final int DM1_OFFSET = 96;

    static final int Q_GROUP_BYTES = POSITIONS_PER_GROUP * TILE_ROWS; // 256
    static final int Q_BLOCK_BYTES = GROUPS * Q_GROUP_BYTES; // 1024
    static final int TILE_BLOCK_BYTES = META_BLOCK_BYTES + Q_BLOCK_BYTES; // 1536, size invariant

    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.cpu.q4k.repack8x8", "true"));
    private static final AtomicLong MATRICES = new AtomicLong();
    private static final AtomicLong BYTES = new AtomicLong();
    private static final AtomicLong BUILD_NANOS = new AtomicLong();
    private static final AtomicLong SKIPPED = new AtomicLong();
    private static final AtomicLong FAILED = new AtomicLong();

    private final String name;
    private final int rows;
    private final int cols;
    private final int blocks;
    private final int tiles;
    private final int metaStripeBytes;
    private final int qStripeBytes;
    private final int tileStripeBytes;
    private final ByteBuffer data;

    private KAIQ4K8x8RepackedMatrix(
            String name, int rows, int cols, int blocks, int tiles,
            int metaStripeBytes, int qStripeBytes, int tileStripeBytes,
            ByteBuffer data) {
        this.name = name;
        this.rows = rows;
        this.cols = cols;
        this.blocks = blocks;
        this.tiles = tiles;
        this.metaStripeBytes = metaStripeBytes;
        this.qStripeBytes = qStripeBytes;
        this.tileStripeBytes = tileStripeBytes;
        this.data = data.asReadOnlyBuffer().order(ByteOrder.nativeOrder());
    }

    static boolean globallyEligible() {
        return ENABLED
                && KAIQ4KVectorApiKernel.available()
                && KAIQ4KVectorApiKernel.vectorBits() == 256
                && KAIQ4KVectorApiKernel.lanes() == 8;
    }

    static KAIQ4K8x8RepackedMatrix maybeCreate(
            String name, ByteBuffer source, int rows, int cols) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(source, "source");

        if (!globallyEligible() || !name.startsWith("blk.")
                || rows <= 0 || cols <= 0 || cols % KAIQ4_KCodec.BLOCK_ELEMENTS != 0) {
            SKIPPED.incrementAndGet();
            return null;
        }

        long start = System.nanoTime();
        try {
            int blocks = cols / KAIQ4_KCodec.BLOCK_ELEMENTS;
            int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
            int metaStripeBytes = Math.multiplyExact(blocks, META_BLOCK_BYTES);
            int qStripeBytes = Math.multiplyExact(blocks, Q_BLOCK_BYTES);
            int tileStripeBytes = Math.addExact(metaStripeBytes, qStripeBytes);
            long totalLong = Math.multiplyExact((long) tiles, tileStripeBytes);
            if (totalLong > Integer.MAX_VALUE) {
                SKIPPED.incrementAndGet();
                return null;
            }

            ByteBuffer src = source.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer dst = ByteBuffer.allocateDirect((int) totalLong).order(ByteOrder.nativeOrder());
            int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));

            for (int tile = 0; tile < tiles; tile++) {
                int firstRow = tile * TILE_ROWS;
                int tileBase = Math.multiplyExact(tile, tileStripeBytes);
                int tileQBase = Math.addExact(tileBase, metaStripeBytes);

                for (int block = 0; block < blocks; block++) {
                    int metaBlockBase = Math.addExact(tileBase,
                            Math.multiplyExact(block, META_BLOCK_BYTES));
                    int qBlockBase = Math.addExact(tileQBase,
                            Math.multiplyExact(block, Q_BLOCK_BYTES));

                    for (int lane = 0; lane < TILE_ROWS; lane++) {
                        int row = firstRow + lane;
                        if (row >= rows) continue;

                        int srcBlock = Math.addExact(
                                Math.multiplyExact(row, rowBytes),
                                block * KAIQ4_KCodec.BLOCK_BYTES);
                        float d = Float.float16ToFloat(src.getShort(srcBlock));
                        float dmin = Float.float16ToFloat(src.getShort(srcBlock + 2));
                        int scales = srcBlock + 4;

                        for (int group = 0; group < GROUPS; group++) {
                            int sub0 = group << 1;
                            int sub1 = sub0 + 1;
                            int metaBase = metaBlockBase + group * META_GROUP_BYTES;
                            dst.putFloat(metaBase + DS0_OFFSET + lane * Float.BYTES,
                                    d * KAIQ4_KCodec.scaleForVector(src, scales, sub0));
                            dst.putFloat(metaBase + DM0_OFFSET + lane * Float.BYTES,
                                    dmin * KAIQ4_KCodec.minForVector(src, scales, sub0));
                            dst.putFloat(metaBase + DS1_OFFSET + lane * Float.BYTES,
                                    d * KAIQ4_KCodec.scaleForVector(src, scales, sub1));
                            dst.putFloat(metaBase + DM1_OFFSET + lane * Float.BYTES,
                                    dmin * KAIQ4_KCodec.minForVector(src, scales, sub1));
                        }

                        int qs = srcBlock + 16;
                        for (int group = 0; group < GROUPS; group++) {
                            int srcGroup = qs + group * POSITIONS_PER_GROUP;
                            int dstGroup = qBlockBase + group * Q_GROUP_BYTES;
                            for (int i = 0; i < POSITIONS_PER_GROUP; i++) {
                                dst.put(dstGroup + i * TILE_ROWS + lane, src.get(srcGroup + i));
                            }
                        }
                    }
                }
            }

            MATRICES.incrementAndGet();
            BYTES.addAndGet(totalLong);
            BUILD_NANOS.addAndGet(System.nanoTime() - start);
            return new KAIQ4K8x8RepackedMatrix(
                    name, rows, cols, blocks, tiles,
                    metaStripeBytes, qStripeBytes, tileStripeBytes, dst);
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

    ByteBuffer view() {
        return data.asReadOnlyBuffer().order(ByteOrder.nativeOrder());
    }

    int tileBaseOffset(int tile) {
        return Math.multiplyExact(tile, tileStripeBytes);
    }

    int tileMetaOffset(int tile) {
        return tileBaseOffset(tile);
    }

    int tileQOffset(int tile) {
        return Math.addExact(tileBaseOffset(tile), metaStripeBytes);
    }

    int metaBlockOffsetInScratch(int block) {
        return Math.multiplyExact(block, META_BLOCK_BYTES);
    }

    int qBlockOffsetInScratch(int block) {
        return Math.multiplyExact(block, Q_BLOCK_BYTES);
    }

    int metaStripeBytes() { return metaStripeBytes; }
    int metaStripeFloats() { return metaStripeBytes / Float.BYTES; }
    int qStripeBytes() { return qStripeBytes; }
    int tileStripeBytes() { return tileStripeBytes; }

    int validRowsInTile(int tile) {
        return Math.max(0, Math.min(TILE_ROWS, rows - tile * TILE_ROWS));
    }

    long byteSize() { return data.capacity(); }

    static void resetStats() {
        MATRICES.set(0L);
        BYTES.set(0L);
        BUILD_NANOS.set(0L);
        SKIPPED.set(0L);
        FAILED.set(0L);
    }

    static boolean enabled() { return ENABLED; }
    static long matrixCount() { return MATRICES.get(); }
    static long totalBytes() { return BYTES.get(); }
    static long buildNanos() { return BUILD_NANOS.get(); }
    static long skippedCount() { return SKIPPED.get(); }
    static long failedCount() { return FAILED.get(); }
}
