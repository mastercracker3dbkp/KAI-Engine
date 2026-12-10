package cl.mc3d.kai;

import java.nio.file.Path;
import java.util.List;

/** Parsed, validated, passive view of one canonical task.html document. */
public record KAIHtmlTaskDocument(
        Path htmlFile,
        String text,
        List<KAIHtmlAsset> assets) {

    public KAIHtmlTaskDocument {
        if (htmlFile != null) htmlFile = htmlFile.toAbsolutePath().normalize();
        text = text == null ? "" : text;
        assets = assets == null ? List.of() : List.copyOf(assets);
    }

    public long imageCount() { return assets.stream().filter(a -> "image".equals(a.mediaFamily())).count(); }
    public long audioCount() { return assets.stream().filter(a -> "audio".equals(a.mediaFamily())).count(); }
    public long videoCount() { return assets.stream().filter(a -> "video".equals(a.mediaFamily())).count(); }
    public long documentCount() { return assets.stream().filter(a -> "document".equals(a.mediaFamily())).count(); }
}
