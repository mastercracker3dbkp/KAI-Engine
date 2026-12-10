package cl.mc3d.kai;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Canonical HTML contract for filesystem integration tasks.
 *
 * <p>Every {@link KAITask} owns a {@code task.html}. Native HTML inputs are
 * preserved byte-for-byte. Plain-text inputs are escaped into UTF-8 HTML.
 * Other single-file inputs are preserved under {@code assets/} and represented
 * by a safe relative reference in the generated HTML. Native HTML is validated
 * through {@link KAIHtmlTaskParser}; referenced local assets are imported from
 * its sibling {@code assets/} directory before the document becomes canonical.</p>
 */
public final class KAITaskHtml {
    public static final String FORMAT_HTML = "text/html";
    public static final String FORMAT_TEXT = "text/plain";

    public static final String MODE_HTML_DIRECT = "HTML_DIRECT";
    public static final String MODE_TEXT_TO_HTML = "TEXT_TO_HTML";
    public static final String MODE_ASSET_WRAPPER = "ASSET_WRAPPER";
    public static final String MODE_HTML_EDITED = "HTML_EDITED";

    private KAITaskHtml() { }

    public static void normalize(KAITask task, Path source) throws IOException {
        if (task == null) throw new IllegalArgumentException("task is null");
        if (source == null || !Files.isRegularFile(source)) {
            throw new IOException("KAI canonical HTML source is not a regular file: " + source);
        }

        task.initializeDirectories();
        String extension = extension(source);
        if ("html".equals(extension) || "htm".equals(extension)) {
            normalizeHtml(task, source);
            return;
        }
        if (isTextExtension(extension)) {
            normalizeText(task, source);
            return;
        }
        normalizeAsset(task, source, extension);
    }

    public static boolean isCanonical(KAITask task) {
        return task != null
                && FORMAT_HTML.equalsIgnoreCase(task.format())
                && Files.isRegularFile(task.taskHtmlFile());
    }

    private static void normalizeHtml(KAITask task, Path source) throws IOException {
        KAIHtmlTaskParser.validateAndImport(task, source);
        Path target = task.taskHtmlFile();
        Files.copy(source, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.COPY_ATTRIBUTES);
        task.setCanonicalHtml(FORMAT_HTML, MODE_HTML_DIRECT);
        validateCanonical(task);
    }

    private static void normalizeText(KAITask task, Path source) throws IOException {
        DecodedText decoded = decodeText(source);
        String title = source.getFileName() == null ? "KAI task" : source.getFileName().toString();
        String html = "<!doctype html>\n"
                + "<html><head><meta charset=\"UTF-8\"><title>" + escapeHtml(title) + "</title></head>\n"
                + "<body><main data-kai-role=\"problem\" data-kai-source-format=\"text/plain\">\n"
                + "<pre>" + escapeHtml(decoded.text) + "</pre>\n"
                + "</main></body></html>\n";
        Files.writeString(task.taskHtmlFile(), html, StandardCharsets.UTF_8);
        task.setCanonicalHtml(FORMAT_TEXT + "; charset=" + decoded.charset.name(), MODE_TEXT_TO_HTML);
        validateCanonical(task);
    }

    private static void normalizeAsset(KAITask task, Path source, String extension) throws IOException {
        String fileName = source.getFileName() == null ? "asset.bin" : source.getFileName().toString();
        Path asset = task.assetsHome().resolve(fileName).normalize();
        if (!asset.getParent().equals(task.assetsHome().toAbsolutePath().normalize())) {
            throw new IOException("Invalid KAI asset filename: " + fileName);
        }
        preserve(source, asset);

        String escapedName = escapeHtml(fileName);
        String escapedHref = escapeHtmlAttribute("assets/" + fileName);
        String element;
        String sourceFormat;
        if (isImageExtension(extension)) {
            sourceFormat = mediaType(extension, "image");
            element = "<img data-kai-role=\"input\" src=\"" + escapedHref + "\" alt=\"" + escapedName + "\">";
        } else if (isAudioExtension(extension)) {
            sourceFormat = mediaType(extension, "audio");
            element = "<audio data-kai-role=\"input\" controls src=\"" + escapedHref + "\"></audio>";
        } else if (isVideoExtension(extension)) {
            sourceFormat = mediaType(extension, "video");
            element = "<video data-kai-role=\"input\" controls src=\"" + escapedHref + "\"></video>";
        } else {
            sourceFormat = "application/octet-stream";
            element = "<a data-kai-role=\"input\" href=\"" + escapedHref + "\">" + escapedName + "</a>";
        }
        String html = "<!doctype html>\n"
                + "<html><head><meta charset=\"UTF-8\"><title>" + escapedName + "</title></head>\n"
                + "<body><main data-kai-role=\"problem\">" + element + "</main></body></html>\n";
        Files.writeString(task.taskHtmlFile(), html, StandardCharsets.UTF_8);
        task.setCanonicalHtml(sourceFormat, MODE_ASSET_WRAPPER);
        validateCanonical(task);
    }

    static void validateCanonical(KAITask task) throws IOException {
        KAIHtmlTaskDocument document = KAIHtmlTaskParser.parse(task);
        task.setHtmlValidation(document.assets().size());
        task.save();
    }

    private static void preserve(Path source, Path destination) throws IOException {
        Files.createDirectories(destination.getParent());
        if (Files.exists(destination)) return;
        try {
            Files.createLink(destination, source.toAbsolutePath().normalize());
        } catch (UnsupportedOperationException | IOException e) {
            Files.copy(source, destination, StandardCopyOption.COPY_ATTRIBUTES);
        }
    }

    private static DecodedText decodeText(Path source) throws IOException {
        byte[] bytes = Files.readAllBytes(source);
        int offset = bytes.length >= 3
                && (bytes[0] & 0xff) == 0xef && (bytes[1] & 0xff) == 0xbb && (bytes[2] & 0xff) == 0xbf ? 3 : 0;
        ByteBuffer data = ByteBuffer.wrap(bytes, offset, bytes.length - offset);
        try {
            String text = StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(data).toString();
            return new DecodedText(text, StandardCharsets.UTF_8);
        } catch (CharacterCodingException malformedUtf8) {
            Charset fallback = Charset.defaultCharset();
            return new DecodedText(new String(bytes, fallback), fallback);
        }
    }

    private static boolean isTextExtension(String ext) {
        return switch (ext) {
            case "txt", "ocr", "log", "md", "csv", "json", "xml", "properties" -> true;
            default -> false;
        };
    }

    private static boolean isImageExtension(String ext) {
        return switch (ext) {
            case "png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff" -> true;
            default -> false;
        };
    }

    private static boolean isAudioExtension(String ext) {
        return switch (ext) {
            case "wav", "mp3", "ogg", "flac", "m4a", "aac" -> true;
            default -> false;
        };
    }

    private static boolean isVideoExtension(String ext) {
        return switch (ext) {
            case "mp4", "mkv", "avi", "mov", "webm", "mpeg", "mpg" -> true;
            default -> false;
        };
    }

    private static String mediaType(String ext, String family) {
        return switch (ext) {
            case "jpg", "jpeg" -> "image/jpeg";
            case "png" -> "image/png";
            case "gif" -> "image/gif";
            case "webp" -> "image/webp";
            case "wav" -> "audio/wav";
            case "mp3" -> "audio/mpeg";
            case "ogg" -> "audio/ogg";
            case "flac" -> "audio/flac";
            case "mp4" -> "video/mp4";
            case "webm" -> "video/webm";
            case "mpeg", "mpg" -> "video/mpeg";
            default -> family + "/" + (ext.isBlank() ? "unknown" : ext.toLowerCase(Locale.ROOT));
        };
    }

    private static String extension(Path source) {
        String name = source.getFileName() == null ? "" : source.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return dot >= 0 && dot + 1 < name.length() ? name.substring(dot + 1).toLowerCase(Locale.ROOT) : "";
    }

    public static String escapeHtml(String value) {
        if (value == null || value.isEmpty()) return "";
        StringBuilder out = new StringBuilder(value.length() + 32);
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '&' -> out.append("&amp;");
                case '<' -> out.append("&lt;");
                case '>' -> out.append("&gt;");
                case '"' -> out.append("&quot;");
                case '\'' -> out.append("&#39;");
                default -> out.append(c);
            }
        }
        return out.toString();
    }

    private static String escapeHtmlAttribute(String value) {
        return escapeHtml(value).replace("`", "&#96;");
    }

    private record DecodedText(String text, Charset charset) { }
}
