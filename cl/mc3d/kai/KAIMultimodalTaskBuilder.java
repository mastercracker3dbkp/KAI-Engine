package cl.mc3d.kai;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;

/**
 * Builds a safe multimodal HTML package for console/integration tests and
 * materializes it as a normal {@link KAITask}.
 *
 * <p>The package follows the canonical contract expected by
 * {@link KAIHtmlTaskParser}: one UTF-8 {@code task.html} plus local resources
 * below {@code assets/}. Assets are copied/hard-linked into a staging package
 * under the active instance temp directory and are then imported by the normal
 * {@link KAITaskManager} path. No data URLs or absolute file URLs are emitted.</p>
 */
public final class KAIMultimodalTaskBuilder {
    private static final DateTimeFormatter STAMP = DateTimeFormatter
            .ofPattern("yyyyMMdd-HHmmss-SSS", Locale.ROOT)
            .withZone(ZoneOffset.UTC);

    private KAIMultimodalTaskBuilder() { }

    /**
     * Creates a canonical KAI task from a textual problem and zero or more
     * local assets. At least one of problem/assets must be provided.
     */
    public static KAITask createTask(String problem, List<Path> assets, String groupId) throws IOException {
        String text = problem == null ? "" : problem.trim();
        List<Path> normalizedAssets = normalizeAssets(assets);
        if (text.isBlank() && normalizedAssets.isEmpty()) {
            throw new IOException("A multimodal KAI test requires problem text or at least one asset");
        }

        KAIHome.initialize();
        String group = resolveGroup(groupId);
        Path packageHome = createPackageHome();
        Path packageAssets = packageHome.resolve(KAITask.ASSETS_DIR);
        Files.createDirectories(packageAssets);

        List<AssetEntry> entries = copyAssets(normalizedAssets, packageAssets);
        Path taskHtml = packageHome.resolve(KAITask.TASK_HTML_FILE);
        Files.writeString(taskHtml, buildHtml(text, entries), StandardCharsets.UTF_8);

        // The normal task manager remains the only authority that creates a
        // KAITask. It validates HTML and imports assets into the task home.
        return KAITaskManager.createFromInput(taskHtml, group);
    }

    /** Builds the canonical HTML text used by the console task builder. */
    static String buildHtml(String problem, List<AssetEntry> assets) {
        StringBuilder html = new StringBuilder(2048);
        html.append("<!doctype html>\n")
                .append("<html><head><meta charset=\"UTF-8\"><title>KAI multimodal test</title></head>\n")
                .append("<body><main data-kai-role=\"problem\">\n");
        if (problem != null && !problem.isBlank()) {
            html.append("<pre data-kai-role=\"question\">")
                    .append(KAITaskHtml.escapeHtml(problem))
                    .append("</pre>\n");
        }
        if (assets != null && !assets.isEmpty()) {
            html.append("<section data-kai-role=\"assets\">\n");
            for (AssetEntry asset : assets) {
                String ref = escapeAttribute("assets/" + asset.fileName());
                String name = KAITaskHtml.escapeHtml(asset.fileName());
                switch (asset.kind()) {
                    case IMAGE -> html.append("<figure data-kai-role=\"input\" data-kai-media=\"image\"><img src=\"")
                            .append(ref).append("\" alt=\"").append(name).append("\"></figure>\n");
                    case AUDIO -> html.append("<figure data-kai-role=\"input\" data-kai-media=\"audio\"><audio controls src=\"")
                            .append(ref).append("\"></audio></figure>\n");
                    case VIDEO -> html.append("<figure data-kai-role=\"input\" data-kai-media=\"video\"><video controls src=\"")
                            .append(ref).append("\"></video></figure>\n");
                    case DOCUMENT -> html.append("<p data-kai-role=\"input\" data-kai-media=\"document\"><a href=\"")
                            .append(ref).append("\">").append(name).append("</a></p>\n");
                }
            }
            html.append("</section>\n");
        }
        html.append("</main></body></html>\n");
        return html.toString();
    }

    private static List<Path> normalizeAssets(List<Path> assets) throws IOException {
        if (assets == null || assets.isEmpty()) return List.of();
        List<Path> out = new ArrayList<>();
        Set<Path> seen = new HashSet<>();
        for (Path source : assets) {
            if (source == null) continue;
            Path p = source.toAbsolutePath().normalize();
            if (!Files.isRegularFile(p)) throw new IOException("KAI task asset is not a regular file: " + p);
            if (seen.add(p)) out.add(p);
        }
        return List.copyOf(out);
    }

    private static List<AssetEntry> copyAssets(List<Path> assets, Path destination) throws IOException {
        List<AssetEntry> out = new ArrayList<>();
        Set<String> used = new HashSet<>();
        for (Path source : assets) {
            String original = source.getFileName() == null ? "asset.bin" : source.getFileName().toString();
            String fileName = uniqueFileName(sanitizeFileName(original), used);
            Path target = destination.resolve(fileName).normalize();
            if (!target.getParent().equals(destination.toAbsolutePath().normalize())) {
                throw new IOException("Invalid KAI multimodal asset filename: " + fileName);
            }
            preserve(source, target);
            out.add(new AssetEntry(fileName, kind(source)));
        }
        return List.copyOf(out);
    }

    private static String resolveGroup(String requested) {
        if (requested != null && !requested.isBlank()) return requested.trim();
        return KAIGroupManager.activeGroup().map(KAIGroup::id).orElse("default");
    }

    private static Path createPackageHome() throws IOException {
        Path root = KAIHome.getTempHome().resolve("task-builder");
        Files.createDirectories(root);
        String id = STAMP.format(Instant.now()) + "-" + UUID.randomUUID().toString().substring(0, 8);
        Path home = root.resolve(id);
        Files.createDirectories(home);
        return home;
    }

    private static String sanitizeFileName(String value) {
        String name = value == null ? "asset.bin" : value.trim();
        name = name.replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]", "_");
        if (name.isBlank() || name.equals(".") || name.equals("..")) name = "asset.bin";
        if (name.length() > 160) {
            int dot = name.lastIndexOf('.');
            String ext = dot > 0 && name.length() - dot <= 16 ? name.substring(dot) : "";
            name = name.substring(0, Math.max(1, 160 - ext.length())) + ext;
        }
        return name;
    }

    private static String uniqueFileName(String base, Set<String> used) {
        if (used.add(base.toLowerCase(Locale.ROOT))) return base;
        int dot = base.lastIndexOf('.');
        String stem = dot > 0 ? base.substring(0, dot) : base;
        String ext = dot > 0 ? base.substring(dot) : "";
        for (int n = 2; ; n++) {
            String candidate = stem + "-" + n + ext;
            if (used.add(candidate.toLowerCase(Locale.ROOT))) return candidate;
        }
    }

    private static AssetKind kind(Path source) {
        String name = source.getFileName() == null ? "" : source.getFileName().toString().toLowerCase(Locale.ROOT);
        int dot = name.lastIndexOf('.');
        String ext = dot >= 0 ? name.substring(dot + 1) : "";
        if (Set.of("png","jpg","jpeg","gif","bmp","webp","tif","tiff").contains(ext)) return AssetKind.IMAGE;
        if (Set.of("wav","mp3","ogg","flac","m4a","aac").contains(ext)) return AssetKind.AUDIO;
        if (Set.of("mp4","mkv","avi","mov","webm","mpeg","mpg").contains(ext)) return AssetKind.VIDEO;
        return AssetKind.DOCUMENT;
    }

    private static void preserve(Path source, Path destination) throws IOException {
        Files.createDirectories(destination.getParent());
        try {
            Files.createLink(destination, source);
        } catch (UnsupportedOperationException | IOException e) {
            Files.copy(source, destination, StandardCopyOption.COPY_ATTRIBUTES);
        }
    }

    private static String escapeAttribute(String value) {
        return KAITaskHtml.escapeHtml(value).replace("`", "&#96;");
    }

    enum AssetKind { IMAGE, AUDIO, VIDEO, DOCUMENT }
    record AssetEntry(String fileName, AssetKind kind) { }
}
