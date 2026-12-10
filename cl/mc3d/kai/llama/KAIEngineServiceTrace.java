package cl.mc3d.kai.llama;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.UUID;
import java.time.OffsetDateTime;
import java.time.format.DateTimeFormatter;

/**
 * v6.41.0 structured boundary logging for calls entering KAI Engine.
 *
 * <p>Prompt and generated output tracing is enabled by default for the current
 * diagnostic build so an end-to-end inference can be inspected from the
 * service boundary. It can still be disabled explicitly with
 * {@code -Dkai.engine.log.prompt=false} and
 * {@code -Dkai.engine.log.output=false}. Configured character limits are
 * always applied.</p>
 */
public final class KAIEngineServiceTrace {

    public static final String PREFIX = "[KAI-ENGINE-SERVICE]";

    private KAIEngineServiceTrace() { }

    /** ISO-8601 timestamp in the JVM local offset, suitable for cross-log correlation. */
    public static String timestamp() {
        return OffsetDateTime.now().format(DateTimeFormatter.ISO_OFFSET_DATE_TIME);
    }

    /** Adds the canonical timestamp field to non-service KAI Engine diagnostics. */
    public static String stamped(String prefix) {
        return String.valueOf(prefix) + " ts=" + timestamp();
    }

    public static String newRequestId() {
        return UUID.randomUUID().toString();
    }

    public static String correlationId(String requestId, String supplied) {
        if (supplied != null && !supplied.isBlank()) return supplied.trim();
        return requestId == null || requestId.isBlank() ? newRequestId() : requestId.trim();
    }

    public static String promptSha256(String prompt) {
        if (prompt == null) return "";
        try {
            byte[] hash = MessageDigest.getInstance("SHA-256")
                    .digest(prompt.getBytes(StandardCharsets.UTF_8));
            StringBuilder out = new StringBuilder(hash.length * 2);
            for (byte b : hash) out.append(String.format("%02x", b & 0xff));
            return out.toString();
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 is unavailable", impossible);
        }
    }

    public static String promptForLog(String prompt) {
        if (!Boolean.parseBoolean(System.getProperty("kai.engine.log.prompt", "true"))) return null;
        return textForLog(prompt, "kai.engine.log.prompt.maxChars", 65536);
    }

    public static String outputForLog(String output) {
        if (!Boolean.parseBoolean(System.getProperty("kai.engine.log.output", "true"))) return null;
        return textForLog(output, "kai.engine.log.output.maxChars", 65536);
    }

    private static String textForLog(String text, String maxCharsProperty, int defaultMaxChars) {
        if (text == null) return "";
        int max = Math.max(1, Integer.getInteger(maxCharsProperty, defaultMaxChars));
        String normalized = text.replace("\r", "\\r").replace("\n", "\\n");
        return normalized.length() <= max ? normalized : normalized.substring(0, max) + "…";
    }

    /**
     * Logs key/value fields. Arguments after correlationId must be key,value
     * pairs. Null values are rendered explicitly to avoid hiding diagnostics.
     */
    public static void log(String stage, String service, String requestId,
            String correlationId, Object... fields) {
        StringBuilder line = new StringBuilder(288)
                .append(PREFIX)
                .append(" ts=").append(timestamp())
                .append(" stage=").append(safe(stage))
                .append(" service=").append(safe(service))
                .append(" requestId=").append(safe(requestId))
                .append(" correlationId=").append(safe(correlationId));
        if (fields != null) {
            for (int i = 0; i + 1 < fields.length; i += 2) {
                line.append(' ').append(safe(String.valueOf(fields[i]))).append('=')
                        .append(safeValue(fields[i + 1]));
            }
        }
        System.out.println(line);
    }

    public static String effectiveBackend(boolean placementGpu) {
        if (!placementGpu) return "CPU";
        if (Boolean.getBoolean("kai.cuda.production.enabled")) return "CUDA";
        return "CPU_FALLBACK";
    }

    public static boolean cudaDriverCertified() {
        return Boolean.getBoolean("kai.cuda.driver.certified");
    }

    public static boolean cudaProductionEnabled() {
        return Boolean.getBoolean("kai.cuda.production.enabled");
    }

    public static boolean cudaMixedPlanCertified() {
        return Boolean.getBoolean("kai.cuda.production.mixedPlanCertified");
    }

    private static String safe(Object value) {
        return value == null ? "null" : String.valueOf(value)
                .replace('\r', '_').replace('\n', '_').replace('\t', '_').replace(' ', '_');
    }

    private static String safeValue(Object value) {
        if (value == null) return "null";
        String text = String.valueOf(value).replace("\r", "\\r").replace("\n", "\\n");
        if (text.isEmpty()) return "\"\"";
        boolean quote = false;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isWhitespace(c) || c == '=' || c == '"') { quote = true; break; }
        }
        if (!quote) return text;
        return '"' + text.replace("\\", "\\\\").replace("\"", "\\\"") + '"';
    }
}
