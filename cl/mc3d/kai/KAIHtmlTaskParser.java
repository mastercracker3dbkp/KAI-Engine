package cl.mc3d.kai;

import java.io.IOException;
import java.io.Reader;
import java.net.URI;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import javax.swing.text.MutableAttributeSet;
import javax.swing.text.html.HTML;
import javax.swing.text.html.HTMLEditorKit;
import javax.swing.text.html.parser.ParserDelegator;

/**
 * Safe parser and local asset resolver for canonical KAI task HTML.
 *
 * <p>The contract is deliberately passive: no scripts, frames, embedded objects,
 * forms, CSS, event handlers, external URLs, data URLs, absolute paths or parent
 * traversal are accepted. Binary resources must live below {@code assets/} and
 * are resolved relative to the task directory.</p>
 */
public final class KAIHtmlTaskParser {
    private static final Set<String> FORBIDDEN_TAGS = Set.of(
            "script", "iframe", "frame", "frameset", "object", "embed", "applet",
            "form", "input", "button", "textarea", "select", "option",
            "style", "link", "base", "svg", "math");

    private static final Set<String> RESOURCE_ATTRIBUTES = Set.of("src", "href", "poster");

    private KAIHtmlTaskParser() { }

    /** Parse and validate the canonical document already inside a KAITask. */
    public static KAIHtmlTaskDocument parse(KAITask task) throws IOException {
        if (task == null) throw new IllegalArgumentException("task is null");
        return parse(task.home(), task.taskHtmlFile());
    }

    /**
     * Parse and validate an HTML candidate against one task root without
     * mutating the canonical task.html. This is the safety gate used by the
     * engineering-console editor before preview/apply. All referenced binary
     * resources must already exist below {@code taskRoot/assets/}.
     */
    public static KAIHtmlTaskDocument parse(Path taskRoot, Path htmlFile) throws IOException {
        if (taskRoot == null) throw new IllegalArgumentException("taskRoot is null");
        if (htmlFile == null) throw new IllegalArgumentException("htmlFile is null");
        Path root = taskRoot.toAbsolutePath().normalize();
        Path html = htmlFile.toAbsolutePath().normalize();
        if (!Files.isDirectory(root)) throw new IOException("KAI task root is not a directory: " + root);
        if (!Files.isRegularFile(html)) throw new IOException("KAI HTML candidate is not a regular file: " + html);
        if (!html.startsWith(root)) throw new KAIHtmlSecurityException("KAI HTML candidate is outside task root: " + html);
        ParseResult result = parseFile(html);
        List<KAIHtmlAsset> assets = resolveReferences(result.references, root, true);
        return new KAIHtmlTaskDocument(html, normalizeText(result.text.toString()), assets);
    }

    /**
     * Validate an incoming native HTML file and import its local assets into the
     * task before the HTML itself becomes canonical. References remain unchanged,
     * so incoming binary references must use the canonical {@code assets/...} path.
     */
    public static void validateAndImport(KAITask task, Path sourceHtml) throws IOException {
        if (task == null) throw new IllegalArgumentException("task is null");
        Path source = sourceHtml.toAbsolutePath().normalize();
        if (!Files.isRegularFile(source)) throw new IOException("HTML source is not a regular file: " + source);
        ParseResult result = parseFile(source);
        Path sourceRoot = source.getParent() == null ? source.toAbsolutePath().getParent() : source.getParent();
        if (sourceRoot == null) throw new IOException("Cannot resolve HTML source root: " + source);

        Set<Path> copied = new HashSet<>();
        for (Reference ref : result.references) {
            if (isFragmentOnly(ref.value)) continue;
            LocalReference local = validateLocalReference(ref.value);
            if (!local.path.startsWith("assets/")) {
                throw new KAIHtmlSecurityException("KAI HTML binary resource must be under assets/: " + ref.value);
            }
            Path relative = Path.of(local.path).normalize();
            Path src = sourceRoot.resolve(relative).normalize();
            if (!src.startsWith(sourceRoot.toAbsolutePath().normalize())) {
                throw new KAIHtmlSecurityException("HTML asset escapes source root: " + ref.value);
            }
            if (!Files.isRegularFile(src)) {
                throw new IOException("Referenced HTML asset does not exist: " + src);
            }
            Path dst = task.home().resolve(relative).normalize();
            requireInsideAssets(task.home(), dst, ref.value);
            if (copied.add(dst)) preserve(src, dst);
        }
    }

    private static ParseResult parseFile(Path html) throws IOException {
        ParseResult result = new ParseResult();
        try (Reader reader = Files.newBufferedReader(html, StandardCharsets.UTF_8)) {
            new ParserDelegator().parse(reader, new HTMLEditorKit.ParserCallback() {
                @Override public void handleStartTag(HTML.Tag tag, MutableAttributeSet attrs, int pos) {
                    inspectTag(tag, attrs, result, pos);
                }
                @Override public void handleSimpleTag(HTML.Tag tag, MutableAttributeSet attrs, int pos) {
                    inspectTag(tag, attrs, result, pos);
                }
                @Override public void handleText(char[] data, int pos) {
                    if (data != null && data.length > 0) result.text.append(data).append('\n');
                }
                @Override public void handleError(String errorMsg, int pos) {
                    // ParserDelegator is tolerant by design. Security validation is explicit.
                }
            }, true);
        }
        if (!result.violations.isEmpty()) {
            throw new KAIHtmlSecurityException(String.join("; ", result.violations));
        }
        return result;
    }

    private static void inspectTag(HTML.Tag tag, MutableAttributeSet attrs, ParseResult result, int pos) {
        String element = tag == null ? "" : tag.toString().toLowerCase(Locale.ROOT);
        if (FORBIDDEN_TAGS.contains(element)) {
            result.violations.add("Forbidden KAI HTML element <" + element + "> at " + pos);
        }
        if (attrs == null) return;
        var names = attrs.getAttributeNames();
        while (names.hasMoreElements()) {
            Object key = names.nextElement();
            Object valueObject = attrs.getAttribute(key);
            String name = key == null ? "" : key.toString().toLowerCase(Locale.ROOT);
            String value = valueObject == null ? "" : valueObject.toString().trim();
            if (name.startsWith("on")) {
                result.violations.add("Forbidden KAI HTML event attribute " + name + " at " + pos);
                continue;
            }
            if ("style".equals(name) || "srcset".equals(name) || "action".equals(name) || "formaction".equals(name)) {
                result.violations.add("Forbidden KAI HTML attribute " + name + " at " + pos);
                continue;
            }
            if ("http-equiv".equals(name) && "refresh".equalsIgnoreCase(value)) {
                result.violations.add("Forbidden HTML meta refresh at " + pos);
                continue;
            }
            if (RESOURCE_ATTRIBUTES.contains(name) && !value.isBlank()) {
                if ("href".equals(name) && isFragmentOnly(value)) continue;
                try {
                    validateLocalReference(value);
                    result.references.add(new Reference(element, name, value));
                } catch (KAIHtmlSecurityException e) {
                    result.violations.add(e.getMessage());
                }
            }
        }
    }

    private static List<KAIHtmlAsset> resolveReferences(List<Reference> references, Path taskRoot, boolean requireFiles)
            throws IOException {
        List<KAIHtmlAsset> assets = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (Reference ref : references) {
            if (isFragmentOnly(ref.value)) continue;
            LocalReference local = validateLocalReference(ref.value);
            if (!local.path.startsWith("assets/")) {
                throw new KAIHtmlSecurityException("KAI HTML binary resource must be under assets/: " + ref.value);
            }
            Path resolved = taskRoot.resolve(Path.of(local.path)).normalize();
            requireInsideAssets(taskRoot, resolved, ref.value);
            if (requireFiles && !Files.isRegularFile(resolved)) {
                throw new IOException("Referenced KAI task asset does not exist: " + resolved);
            }
            String unique = ref.element + "\u0000" + ref.attribute + "\u0000" + local.path;
            if (seen.add(unique)) {
                assets.add(new KAIHtmlAsset(ref.element, ref.attribute, ref.value, resolved, mediaFamily(ref.element, resolved)));
            }
        }
        return assets;
    }

    private static void requireInsideAssets(Path taskRoot, Path resolved, String reference) throws KAIHtmlSecurityException {
        Path assets = taskRoot.toAbsolutePath().normalize().resolve(KAITask.ASSETS_DIR).normalize();
        Path target = resolved.toAbsolutePath().normalize();
        if (!target.startsWith(assets)) {
            throw new KAIHtmlSecurityException("KAI HTML resource is outside task assets/: " + reference);
        }
    }

    private static LocalReference validateLocalReference(String value) throws KAIHtmlSecurityException {
        String ref = value == null ? "" : value.trim();
        if (ref.isBlank()) throw new KAIHtmlSecurityException("Blank HTML resource reference");
        if (ref.startsWith("//") || ref.startsWith("\\\\")) {
            throw new KAIHtmlSecurityException("Network HTML resource is forbidden: " + ref);
        }
        try {
            URI uri = new URI(ref);
            if (uri.isAbsolute() || uri.getScheme() != null || uri.getAuthority() != null) {
                throw new KAIHtmlSecurityException("External/absolute HTML resource is forbidden: " + ref);
            }
            if (uri.getQuery() != null) {
                throw new KAIHtmlSecurityException("Query strings are not allowed in KAI task assets: " + ref);
            }
            String path = uri.getPath();
            if (path == null || path.isBlank()) throw new KAIHtmlSecurityException("HTML resource has no local path: " + ref);
            Path p = Path.of(path);
            if (p.isAbsolute()) throw new KAIHtmlSecurityException("Absolute HTML path is forbidden: " + ref);
            Path normalized = p.normalize();
            if (normalized.startsWith("..") || path.indexOf('\\') >= 0) {
                throw new KAIHtmlSecurityException("HTML parent/path traversal is forbidden: " + ref);
            }
            String normalizedString = normalized.toString().replace('\\', '/');
            return new LocalReference(normalizedString);
        } catch (URISyntaxException | IllegalArgumentException e) {
            throw new KAIHtmlSecurityException("Invalid KAI HTML resource URI: " + ref, e);
        }
    }

    private static boolean isFragmentOnly(String value) {
        return value != null && value.trim().startsWith("#");
    }

    private static String mediaFamily(String element, Path path) {
        String e = element == null ? "" : element;
        if ("img".equals(e) || "poster".equals(e)) return "image";
        if ("audio".equals(e)) return "audio";
        if ("video".equals(e) || "track".equals(e)) return "video";
        String name = path.getFileName() == null ? "" : path.getFileName().toString().toLowerCase(Locale.ROOT);
        int dot = name.lastIndexOf('.');
        String ext = dot >= 0 ? name.substring(dot + 1) : "";
        if (Set.of("png","jpg","jpeg","gif","bmp","webp","tif","tiff").contains(ext)) return "image";
        if (Set.of("wav","mp3","ogg","flac","m4a","aac").contains(ext)) return "audio";
        if (Set.of("mp4","mkv","avi","mov","webm","mpeg","mpg").contains(ext)) return "video";
        return "document";
    }

    private static String normalizeText(String text) {
        if (text == null || text.isBlank()) return "";
        return text.replace("\r\n", "\n").replace('\r', '\n').trim();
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

    private record Reference(String element, String attribute, String value) { }
    private record LocalReference(String path) { }
    private static final class ParseResult {
        final StringBuilder text = new StringBuilder();
        final List<Reference> references = new ArrayList<>();
        final List<String> violations = new ArrayList<>();
    }
}
