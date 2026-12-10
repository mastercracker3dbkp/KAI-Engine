package cl.mc3d.kai.llama;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.Objects;

/**
 * Experimental, isolated CPU image preprocessor for the Qwen3.5/qwen3vl_merger
 * vision encoder. Produces normalized Conv3D patch INPUTS, not embeddings.
 *
 * Layout follows the published Qwen3VL image patchify contract:
 * [groupY, groupX, mergeY, mergeX, RGB, temporal, pixelY, pixelX].
 * For a still image the same pixels are repeated over the two temporal slices.
 * This class does not load or execute a vision encoder or a language decoder.
 *
 * Reference: transformers/models/qwen2_vl/image_processing_pil_qwen2_vl.py
 * and Qwen3.5's Qwen3VLProcessor configuration (patch=16, merge=2, t=2).
 */
public final class KAIQwen35ImagePatchProcessor {
    public static final int DEFAULT_TEMPORAL_PATCH = 2;

    /** Pixel budget is explicit; a caller may derive it from its context budget. */
    public record Options(int minPixels, int maxPixels, int temporalPatchSize) {
        public Options {
            if (minPixels <= 0 || maxPixels < minPixels || temporalPatchSize <= 0)
                throw new IllegalArgumentException("QWEN35_IMAGE_INVALID_PIXEL_BUDGET");
        }
        public static Options boundedDefault() {
            return new Options(65536, 1024 * 1024, DEFAULT_TEMPORAL_PATCH);
        }
    }

    /**
     * Patches are grouped in spatial-merge order, not regular raster order.
     * Callers must not confuse patch count with LLM visual-token count.
     */
    public record Prepared(int resizedWidth, int resizedHeight,
                           int gridT, int gridH, int gridW,
                           int mergedGridH, int mergedGridW,
                           int channels, int patchSize, int temporalPatchSize,
                           float[][] patchValues) {
        public int patchCount() { return Math.multiplyExact(gridH, gridW); }
        public int mergedTokenCount() { return Math.multiplyExact(mergedGridH, mergedGridW); }
        public int patchValueCount() {
            return Math.multiplyExact(channels,
                    Math.multiplyExact(temporalPatchSize,
                            Math.multiplyExact(patchSize, patchSize)));
        }
        public int[] mropeGrid() { return new int[] {mergedGridW, mergedGridH}; }
    }

    /**
     * Qwen3.5 uses Qwen3VL's image encoder topology. The output may only be
     * sent to a matching certified vision encoder, not directly to the LLM.
     */
    public static Prepared prepare(BufferedImage original,
            KAIQwen35VisionPreflight.Geometry geometry, Options options) {
        Objects.requireNonNull(original, "image");
        Objects.requireNonNull(geometry, "geometry");
        Objects.requireNonNull(options, "options");
        if (!geometry.metadataCompatible() || original.getWidth() < 1 || original.getHeight() < 1)
            throw new IllegalArgumentException("QWEN35_IMAGE_INVALID_SOURCE_GEOMETRY");
        int patch=geometry.patchSize(), merge=geometry.mergeSize();
        if (patch <= 0 || merge <= 0)
            throw new IllegalArgumentException("QWEN35_IMAGE_INVALID_PATCH_GEOMETRY");
        int factor=Math.multiplyExact(patch,merge);
        int[] target=smartResize(original.getHeight(),original.getWidth(),factor,
                options.minPixels(),options.maxPixels());
        int height=target[0], width=target[1];
        BufferedImage rgb=new BufferedImage(width,height,BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics=rgb.createGraphics();
        try {
            graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                    RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            graphics.drawImage(original,0,0,width,height,null);
        } finally { graphics.dispose(); }
        int gh=height/patch, gw=width/patch;
        int groupH=gh/merge, groupW=gw/merge;
        int count=Math.multiplyExact(gh,gw);
        int rowWidth=Math.multiplyExact(3,Math.multiplyExact(options.temporalPatchSize(),
                Math.multiplyExact(patch,patch)));
        // Avoid a single huge input allocation for a malformed/unbounded image.
        long byteCount=(long)count * rowWidth * Float.BYTES;
        if (byteCount > 256L*1024*1024)
            throw new IllegalArgumentException("QWEN35_IMAGE_PATCH_INPUT_TOO_LARGE bytes="+byteCount);
        float[][] output=new float[count][rowWidth];
        int row=0;
        for(int groupY=0;groupY<groupH;groupY++)
            for(int groupX=0;groupX<groupW;groupX++)
                for(int localY=0;localY<merge;localY++)
                    for(int localX=0;localX<merge;localX++) {
                        int x0=(groupX*merge+localX)*patch;
                        int y0=(groupY*merge+localY)*patch;
                        float[] dest=output[row++];
                        int out=0;
                        for(int channel=0;channel<3;channel++)
                            for(int t=0;t<options.temporalPatchSize();t++)
                                for(int py=0;py<patch;py++)
                                    for(int px=0;px<patch;px++) {
                                        int argb=rgb.getRGB(x0+px,y0+py);
                                        int value=(argb >>> (16-8*channel)) & 0xff;
                                        dest[out++]=(value / 127.5f)-1.0f;
                                    }
                    }
        if(row!=count)throw new AssertionError("QWEN35_IMAGE_PATCH_COUNT_MISMATCH");
        return new Prepared(width,height,1,gh,gw,groupH,groupW,
                3,patch,options.temporalPatchSize(),output);
    }

    /**
     * Native temporal patch INPUT preparation for two real, chronologically
     * distinct video frames. For still images, prepare() legitimately repeats
     * pixels in the temporal dimension; video MUST NOT repeat a frame in place
     * of a later observation. This method does not execute mmproj or M-RoPE.
     *
     * No optical-flow inference is performed: time comes from the caller's
     * source PTS and frame pixels remain distinguishable. The vision encoder
     * has to consume the returned Conv3D patches before LLM inference.
     */
    public static Prepared prepareVideoPair(BufferedImage earlier, BufferedImage later,
            KAIQwen35VisionPreflight.Geometry geometry, Options options) {
        Objects.requireNonNull(earlier,"earlier frame");
        Objects.requireNonNull(later,"later frame");
        Objects.requireNonNull(geometry,"geometry");
        Objects.requireNonNull(options,"options");
        if(earlier.getWidth()!=later.getWidth() || earlier.getHeight()!=later.getHeight())
            throw new IllegalArgumentException("QWEN35_VIDEO_FRAME_GEOMETRY_MISMATCH");
        if(options.temporalPatchSize()!=2)
            throw new IllegalArgumentException("QWEN35_VIDEO_TEMPORAL_PATCH_MUST_BE_2");
        Prepared a=prepare(earlier,geometry,options);
        Prepared b=prepare(later,geometry,options);
        if(a.patchCount()!=b.patchCount() || a.patchValueCount()!=b.patchValueCount())
            throw new IllegalArgumentException("QWEN35_VIDEO_PATCH_GRID_MISMATCH");
        final int pixels=a.patchSize()*a.patchSize();
        float[][] temporal=new float[a.patchCount()][a.patchValueCount()];
        for(int row=0;row<temporal.length;row++)
            for(int channel=0;channel<3;channel++) {
                int off=channel*2*pixels;
                System.arraycopy(a.patchValues()[row],off,temporal[row],off,pixels);
                System.arraycopy(b.patchValues()[row],off,temporal[row],off+pixels,pixels);
            }
        return new Prepared(a.resizedWidth(),a.resizedHeight(),1,a.gridH(),a.gridW(),
                a.mergedGridH(),a.mergedGridW(),a.channels(),a.patchSize(),2,temporal);
    }

    /** A temporal pair with source presentation timestamps; never fake time ticks. */
    public record TimedPair(long earlierPtsUs, long laterPtsUs, Prepared patches) {
        public TimedPair {
            if (earlierPtsUs < 0 || laterPtsUs <= earlierPtsUs || patches == null)
                throw new IllegalArgumentException("QWEN35_VIDEO_PTS_NOT_MONOTONIC");
        }
        public double earlierSeconds() { return earlierPtsUs / 1_000_000.0; }
        public double laterSeconds() { return laterPtsUs / 1_000_000.0; }
    }

    public static TimedPair prepareTimedVideoPair(BufferedImage earlier,long earlierPtsUs,
            BufferedImage later,long laterPtsUs,
            KAIQwen35VisionPreflight.Geometry geometry, Options options) {
        if (earlierPtsUs < 0 || laterPtsUs <= earlierPtsUs)
            throw new IllegalArgumentException("QWEN35_VIDEO_PTS_NOT_MONOTONIC");
        return new TimedPair(earlierPtsUs,laterPtsUs,prepareVideoPair(earlier,later,geometry,options));
    }

    /**
     * Separate boundary check after the actual vision tower has run. The
     * projected rows must match the merged patch grid and the decoder width.
     * Does not permit model execution by itself. Never coerce/fill missing
     * embedding rows: they are required visual evidence.
     */
    public static void validateProjectedEmbeddings(Prepared input,
            KAIQwen35VisionPreflight.Geometry geometry, float[][] projected) {
        Objects.requireNonNull(input, "image input");
        Objects.requireNonNull(geometry, "geometry");
        if (projected == null || projected.length != input.mergedTokenCount())
            throw new IllegalArgumentException("QWEN35_IMAGE_EMBEDDING_COUNT_MISMATCH expected="
                    + input.mergedTokenCount() + " actual="
                    + (projected == null ? -1 : projected.length));
        for (int i=0; i<projected.length; i++) {
            float[] row=projected[i];
            if (row == null || row.length != geometry.projection())
                throw new IllegalArgumentException("QWEN35_IMAGE_EMBEDDING_WIDTH_MISMATCH row="+i);
            for(float value:row)if(!Float.isFinite(value))
                throw new IllegalArgumentException("QWEN35_IMAGE_NONFINITE_EMBEDDING row="+i);
        }
    }

    /**
     * Smart resize to multiples of patch*merge. This follows the published
     * Qwen VL aspect-preserving size policy; pixel interpolation is bicubic
     * via Java2D and requires numerical comparison with the HF implementation.
     */
    public static int[] smartResize(int h, int w, int factor, int minPixels, int maxPixels) {
        if(h<=0||w<=0||factor<=0||minPixels<=0||maxPixels<minPixels)
            throw new IllegalArgumentException("QWEN35_IMAGE_BAD_RESIZE_ARGUMENTS");
        if ((double)Math.max(h,w)/Math.min(h,w)>200.0)
            throw new IllegalArgumentException("QWEN35_IMAGE_ASPECT_RATIO_TOO_LARGE");
        int rh=Math.max(factor,(int)Math.round((double)h/factor)*factor);
        int rw=Math.max(factor,(int)Math.round((double)w/factor)*factor);
        if((long)rh*rw > maxPixels) {
            double beta=Math.sqrt((double)h*w/maxPixels);
            rh=Math.max(factor,(int)Math.floor(h/beta/factor)*factor);
            rw=Math.max(factor,(int)Math.floor(w/beta/factor)*factor);
        } else if((long)rh*rw < minPixels) {
            double beta=Math.sqrt((double)minPixels/((double)h*w));
            rh=Math.max(factor,(int)Math.ceil(h*beta/factor)*factor);
            rw=Math.max(factor,(int)Math.ceil(w*beta/factor)*factor);
        }
        if((long)rh*rw > maxPixels && minPixels <= maxPixels) {
            // Some impossible aspect/budget pairs cannot be represented at
            // the patch-group granularity: fail rather than silently overrun.
            throw new IllegalArgumentException("QWEN35_IMAGE_RESIZE_EXCEEDS_BUDGET");
        }
        return new int[]{rh,rw};
    }

    private KAIQwen35ImagePatchProcessor() { }
}
