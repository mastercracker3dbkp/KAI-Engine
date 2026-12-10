package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.util.Objects;

/**
 * GPU-facing tensor representation backed by a Java2D managed image.
 *
 * <p>The image is intentionally a normal, trackable {@link BufferedImage}.
 * Phoenix never exposes its DataBuffer before Java2D promotes it through the
 * stock SurfaceDataProxy/OGL pipeline.  Once promoted, Java2D owns the OpenGL
 * texture and Phoenix continues to enter the GPU only through AWT/Java2D.</p>
 *
 * <p>RGB channels are numeric tensor lanes, not presentation colours.  The
 * current CENTERED_RGB3ROW_G3X8_24 encoding stores three output rows in RGB
 * and carries the per-row/group reconstruction scales separately on the host.
 * This class is the explicit boundary between logical KAI tensor data and the
 * texture representation consumed by the Java2D fragment pipeline.</p>
 */
public final class PhoenixAwtTextureTensor implements AutoCloseable {

    private final String encoding;
    private final int rows;
    private final int elementsPerChunk;
    private final int rowGroups;
    private final int grid;
    private final int physicalSide;
    private final BufferedImage sourceImage;
    private final float[] scales;
    private final long estimatedHostBytes;

    PhoenixAwtTextureTensor(
            String encoding,
            int rows,
            int elementsPerChunk,
            int rowGroups,
            int grid,
            int physicalSide,
            BufferedImage sourceImage,
            float[] scales) {
        this.encoding = Objects.requireNonNull(encoding, "encoding");
        this.rows = rows;
        this.elementsPerChunk = elementsPerChunk;
        this.rowGroups = rowGroups;
        this.grid = grid;
        this.physicalSide = physicalSide;
        this.sourceImage = Objects.requireNonNull(sourceImage, "sourceImage");
        this.scales = Objects.requireNonNull(scales, "scales");
        this.estimatedHostBytes = Math.addExact(
                Math.multiplyExact((long) physicalSide * physicalSide, Integer.BYTES),
                Math.multiplyExact((long) scales.length, Float.BYTES));
    }

    public String encoding() { return encoding; }
    public int rows() { return rows; }
    public int elementsPerChunk() { return elementsPerChunk; }
    public int rowGroups() { return rowGroups; }
    public int grid() { return grid; }
    public int physicalSide() { return physicalSide; }
    public long estimatedHostBytes() { return estimatedHostBytes; }

    BufferedImage sourceImage() { return sourceImage; }
    float[] scalesUnsafe() { return scales; }

    @Override
    public void close() {
        // Releases any Java2D-managed accelerated proxy associated with this
        // image.  No direct OpenGL resource API is touched here.
        sourceImage.flush();
    }
}
