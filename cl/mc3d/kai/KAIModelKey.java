package cl.mc3d.kai;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Collections;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Stable identity of one heavy model resource on a physical node.
 *
 * <p>The identity uses the real/canonical path when possible, file size,
 * modification time, resource kind and sorted qualifiers. This avoids treating
 * an in-place replaced model as the same residency and allows future callers
 * to distinguish compatible variants/adapters without hashing multi-GB model
 * contents on every startup.</p>
 */
public final class KAIModelKey {
    private final String kind;
    private final Path path;
    private final long size;
    private final long lastModifiedEpochMs;
    private final Map<String, String> qualifiers;
    private final String fingerprint;
    private final String id;

    private KAIModelKey(String kind, Path path, long size, long lastModifiedEpochMs,
            Map<String, String> qualifiers, String fingerprint, String id) {
        this.kind = kind;
        this.path = path;
        this.size = size;
        this.lastModifiedEpochMs = lastModifiedEpochMs;
        this.qualifiers = qualifiers;
        this.fingerprint = fingerprint;
        this.id = id;
    }

    public static KAIModelKey of(String kind, Path modelPath) {
        return of(kind, modelPath, Collections.emptyMap());
    }

    public static KAIModelKey of(String kind, Path modelPath, Map<String, String> qualifiers) {
        if (kind == null || kind.isBlank()) throw new IllegalArgumentException("model kind is blank");
        Objects.requireNonNull(modelPath, "modelPath");

        Path canonical = canonical(modelPath);
        long size = fileSize(canonical);
        long modified = lastModified(canonical);
        TreeMap<String, String> sorted = new TreeMap<>();
        if (qualifiers != null) {
            qualifiers.forEach((k, v) -> {
                if (k != null && !k.isBlank() && v != null) sorted.put(k.trim(), v);
            });
        }
        String normalizedKind = safeKind(kind);
        StringBuilder material = new StringBuilder(256)
                .append("kind=").append(normalizedKind).append('\n')
                .append("path=").append(canonical).append('\n')
                .append("size=").append(size).append('\n')
                .append("mtime=").append(modified).append('\n');
        sorted.forEach((k, v) -> material.append("q.").append(k).append('=').append(v).append('\n'));
        String fingerprint = sha256(material.toString());
        String id = normalizedKind.toLowerCase(java.util.Locale.ROOT) + "-" + fingerprint.substring(0, 24);
        return new KAIModelKey(normalizedKind, canonical, size, modified,
                Collections.unmodifiableMap(sorted), fingerprint, id);
    }

    public String kind() { return kind; }
    public Path path() { return path; }
    public long size() { return size; }
    public long lastModifiedEpochMs() { return lastModifiedEpochMs; }
    public Map<String, String> qualifiers() { return qualifiers; }
    public String fingerprint() { return fingerprint; }
    public String id() { return id; }

    private static Path canonical(Path path) {
        Path p = path.toAbsolutePath().normalize();
        try { return p.toRealPath(); }
        catch (IOException ignored) { return p; }
    }

    private static long fileSize(Path p) {
        try { return Files.isRegularFile(p) ? Files.size(p) : -1L; }
        catch (IOException e) { return -1L; }
    }

    private static long lastModified(Path p) {
        try { return Files.exists(p) ? Files.getLastModifiedTime(p).toMillis() : -1L; }
        catch (IOException e) { return -1L; }
    }

    private static String safeKind(String value) {
        String v = value.trim().replaceAll("[^A-Za-z0-9._-]", "_");
        if (v.isBlank()) throw new IllegalArgumentException("invalid model kind: " + value);
        return v;
    }

    private static String sha256(String value) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(value.getBytes(StandardCharsets.UTF_8));
            return java.util.HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    @Override
    public String toString() {
        return id + "[" + kind + ":" + path + "]";
    }
}
