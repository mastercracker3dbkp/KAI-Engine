package cl.mc3d.kai.llama;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;

/**
 * V6.54.20 - Incremental, strictly validated UTF-8 byte assembler for GGUF BPE.
 * Never publishes an unfinished multibyte code point or the replacement glyph.
 * An orphan byte in the Latin-1 printable range is shown literally (e.g. A1
 * becomes ¡); other malformed bytes are escaped as \\xNN for lossless diagnosis.
 */
public final class KAIIncrementalUtf8 {
    private final ByteArrayOutputStream pending = new ByteArrayOutputStream(8);
    private long malformedBytes;

    public String accept(byte[] bytes) {
        if (bytes != null && bytes.length != 0) pending.writeBytes(bytes);
        return drain(false);
    }

    /** Consume any incomplete trailing byte sequence at EOG/cutoff. */
    public String finish() { return drain(true); }

    public long malformedBytes() { return malformedBytes; }

    /** Is a GPT-2 UTF-8 sequence still awaiting continuation bytes? */
    public boolean hasPending() { return pending.size() != 0; }

    private String drain(boolean last) {
        byte[] data = pending.toByteArray();
        if (data.length == 0) return "";
        StringBuilder text = new StringBuilder(data.length);
        int i = 0;
        while (i < data.length) {
            int b0 = data[i] & 0xff;
            if (b0 < 0x80) {
                text.append((char) b0);
                i++;
                continue;
            }
            int length = b0 >= 0xC2 && b0 <= 0xDF ? 2
                    : b0 >= 0xE0 && b0 <= 0xEF ? 3
                    : b0 >= 0xF0 && b0 <= 0xF4 ? 4 : 0;
            if (length == 0) {
                malformed(text, b0);
                i++;
                continue;
            }
            int available = data.length - i;
            int check = Math.min(length, available);
            boolean validPrefix = true;
            for (int j = 1; j < check; j++) {
                int bj = data[i+j] & 0xff;
                if ((bj & 0xC0) != 0x80
                        || (j == 1 && b0 == 0xE0 && bj < 0xA0)
                        || (j == 1 && b0 == 0xED && bj >= 0xA0)
                        || (j == 1 && b0 == 0xF0 && bj < 0x90)
                        || (j == 1 && b0 == 0xF4 && bj > 0x8F)) {
                    validPrefix = false;
                    break;
                }
            }
            if (!validPrefix) {
                malformed(text, b0);
                i++;
                continue;
            }
            if (available < length) {
                if (!last) break;
                // EOG/cutoff with an unfinished token: show its raw bytes rather
                // than silently losing them or injecting U+FFFD.
                for (int j = i; j < data.length; j++) { malformedBytes++; appendHex(text, data[j] & 0xff); }
                i = data.length;
                break;
            }
            text.append(new String(data, i, length, StandardCharsets.UTF_8));
            i += length;
        }
        pending.reset();
        if (i < data.length) pending.write(data, i, data.length-i);
        return text.toString();
    }

    private void malformed(StringBuilder output, int octet) {
        malformedBytes++;
        if (octet >= 0xA0 && octet <= 0xFF) {
            output.append((char) octet);
        } else {
            appendHex(output, octet);
        }
    }

    private static void appendHex(StringBuilder output, int octet) {
        output.append("\\x");
        output.append("0123456789ABCDEF".charAt((octet >>> 4) & 15));
        output.append("0123456789ABCDEF".charAt(octet & 15));
    }
}
