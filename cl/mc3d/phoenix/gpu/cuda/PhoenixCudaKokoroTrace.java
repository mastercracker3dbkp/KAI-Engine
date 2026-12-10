package cl.mc3d.phoenix.gpu.cuda;

import java.time.OffsetDateTime;
import java.time.format.DateTimeFormatter;

/** Timestamped structured diagnostics for the Kokoro CUDA runtime. */
final class PhoenixCudaKokoroTrace {
    private static final boolean ENABLED = Boolean.parseBoolean(
            System.getProperty("kai.kokoro.cuda.trace", "true"));
    private static final boolean DETAIL = Boolean.parseBoolean(
            System.getProperty("kai.kokoro.cuda.workspace.trace.detail", "false"));

    private PhoenixCudaKokoroTrace() { }

    static String timestamp() {
        return OffsetDateTime.now().format(DateTimeFormatter.ISO_OFFSET_DATE_TIME);
    }

    static void log(String prefix, String stage, Object... fields) {
        if (!ENABLED) return;
        StringBuilder line = new StringBuilder(256)
                .append(prefix)
                .append(" ts=").append(timestamp())
                .append(" stage=").append(safe(stage));
        append(line, fields);
        System.out.println(line);
    }

    static void detail(String prefix, String stage, Object... fields) {
        if (!DETAIL) return;
        log(prefix, stage, fields);
    }

    private static void append(StringBuilder line, Object... fields) {
        if (fields == null) return;
        for (int i = 0; i + 1 < fields.length; i += 2) {
            line.append(' ').append(safe(fields[i])).append('=').append(safe(fields[i + 1]));
        }
    }

    private static String safe(Object value) {
        if (value == null) return "null";
        return String.valueOf(value)
                .replace('\r', '_')
                .replace('\n', '_')
                .replace('\t', '_')
                .replace(' ', '_');
    }
}
