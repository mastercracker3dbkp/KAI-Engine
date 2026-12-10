package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Strict, non-executing compatibility gate for a qwen35 text GGUF and its
 * separate CLIP/qwen3vl_merger mmproj GGUF. Uses the original metadata keys.
 *
 * A successful preflight validates *metadata consistency*, not the execution
 * of the visual tower, nor the hybrid Gated DeltaNet decoder. In particular,
 * Qwen3.5 must not be routed through the Qwen3-VL text decoder on this basis.
 */
public final class KAIQwen35VisionPreflight {
    private static final Pattern FAMILY = Pattern.compile("qwen3[._-]?5[-_ ]*([0-9]+(?:[.][0-9]+)?)b",
            Pattern.CASE_INSENSITIVE);

    public record Geometry(int textEmbedding, int projection,
            int imageSize, int patchSize, int mergeSize, int visionEmbedding,
            int visionBlocks, int attentionHeads, int visionTokensPerImage) {
        public boolean metadataCompatible() { return textEmbedding == projection; }
        /** Never signals that an actual Qwen3.5 inference route is available. */
        public boolean inferenceCertified() { return false; }
    }

    public static Geometry inspect(Map<String, ?> text,
            Map<String, ?> projector, Set<String> projectorTensorNames) {
        Objects.requireNonNull(text, "text metadata");
        Objects.requireNonNull(projector, "projector metadata");
        Objects.requireNonNull(projectorTensorNames, "projector tensors");
        String arch=string(text,"general.architecture");
        if (!KAIQwen35HybridProfile.matches(arch))
            throw new IllegalArgumentException("QWEN35_VISION_TEXT_ARCHITECTURE_MISMATCH " + arch);
        if (!"clip".equalsIgnoreCase(string(projector,"general.architecture"))
                || !"mmproj".equalsIgnoreCase(string(projector,"general.type")))
            throw new IllegalArgumentException("QWEN35_VISION_NOT_A_CLIP_MMPROJ");
        Object hasVision=projector.get("clip.has_vision_encoder");
        if (!Boolean.TRUE.equals(hasVision))
            throw new IllegalArgumentException("QWEN35_VISION_ENCODER_ABSENT");
        String type=string(projector,"clip.projector_type");
        if (type.isEmpty()) type=string(projector,"clip.vision.projector_type");
        if (!"qwen3vl_merger".equalsIgnoreCase(type))
            throw new IllegalArgumentException("QWEN35_VISION_PROJECTOR_UNSUPPORTED " + type);
        int embedding=positive(text,"qwen35.embedding_length");
        int projection=positive(projector,"clip.vision.projection_dim");
        if(embedding!=projection)
            throw new IllegalArgumentException("QWEN35_VISION_PROJECTION_DIM_MISMATCH text="
                    + embedding + " mmproj=" + projection);
        int size=positive(projector,"clip.vision.image_size");
        int patch=positive(projector,"clip.vision.patch_size");
        int merge=positive(projector,"clip.vision.spatial_merge_size");
        int vision=positive(projector,"clip.vision.embedding_length");
        int blocks=positive(projector,"clip.vision.block_count");
        int heads=positive(projector,"clip.vision.attention.head_count");
        if (size%patch!=0 || (size/patch)%merge!=0 || vision%heads!=0)
            throw new IllegalArgumentException("QWEN35_VISION_PATCH_HEAD_GEOMETRY_MISMATCH");
        if (projectorTensorNames.stream().noneMatch(n -> n.startsWith("v."))
                || projectorTensorNames.stream().noneMatch(n -> n.startsWith("mm.")))
            throw new IllegalArgumentException("QWEN35_VISION_TENSORS_INCOMPLETE");
        // Dimension equality alone is insufficient when the projector belongs
        // to a different size/model; reject a known, explicit size mismatch.
        String textFamily=family(string(text,"general.name"));
        String projectorFamily=family(string(projector,"general.name"));
        if (!textFamily.isEmpty() && !projectorFamily.isEmpty()
                && !textFamily.equals(projectorFamily))
            throw new IllegalArgumentException("QWEN35_VISION_MODEL_SIZE_MISMATCH text="
                    + textFamily + " mmproj=" + projectorFamily);
        int grid=size/patch/merge;
        return new Geometry(embedding,projection,size,patch,merge,vision,
                blocks,heads,Math.multiplyExact(grid,grid));
    }

    private static String family(String name) {
        Matcher matcher=FAMILY.matcher(name.toLowerCase(Locale.ROOT));
        return matcher.find() ? matcher.group(1) : "";
    }
    private static String string(Map<String,?> metadata,String key){
        Object value=metadata.get(key);
        return value instanceof String s?s.trim():"";
    }
    private static int positive(Map<String,?> metadata,String key){
        Object value=metadata.get(key);
        if (!(value instanceof Number n) || n.longValue()<=0 || n.longValue()>Integer.MAX_VALUE)
            throw new IllegalArgumentException("QWEN35_VISION_INVALID_METADATA " + key + "=" + value);
        return n.intValue();
    }
    private KAIQwen35VisionPreflight() { }
}
