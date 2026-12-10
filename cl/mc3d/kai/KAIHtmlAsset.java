package cl.mc3d.kai;

import java.nio.file.Path;

/** One local resource referenced by a canonical KAI task HTML document. */
public record KAIHtmlAsset(
        String element,
        String attribute,
        String reference,
        Path path,
        String mediaFamily) {

    public KAIHtmlAsset {
        element = element == null ? "" : element;
        attribute = attribute == null ? "" : attribute;
        reference = reference == null ? "" : reference;
        mediaFamily = mediaFamily == null ? "binary" : mediaFamily;
        if (path != null) path = path.toAbsolutePath().normalize();
    }
}
