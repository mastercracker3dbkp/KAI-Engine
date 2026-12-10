package cl.mc3d.kai.llama;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * V6.32.0 - incremental streaming token decoder.
 *
 * BPE/Qwen no longer detokenizes the complete generated token history for each
 * token.  It converts only the newly accepted token back to the original byte
 * alphabet, keeps an incomplete UTF-8 suffix when necessary and publishes the
 * largest complete UTF-8 prefix.  This changes streaming from O(n^2) to O(n).
 */
public final class KAIStreamingTokenDecoder {

    private static final char[] BYTE_TO_UNICODE = buildByteToUnicode();
    private static final Map<Character, Integer> UNICODE_TO_BYTE = buildUnicodeToByte();

    private final KAILlama llama;
    private final KAILlamaVocab vocab;
    private final KAIIncrementalUtf8 utf8 = new KAIIncrementalUtf8();
    private final StringBuilder published = new StringBuilder();

    // Non-BPE fallback preserves the previous general behaviour.
    private final List<Integer> fallbackTokens = new ArrayList<>();
    private int acceptedTokens;
    private long preCorruptedVocabPieces;

    public KAIStreamingTokenDecoder(KAILlama llama, KAILlamaVocab vocab) {
        this.llama = Objects.requireNonNull(llama, "llama");
        this.vocab = Objects.requireNonNull(vocab, "vocab");
    }

    public String accept(int token) {
        if (!vocab.isValidToken(token)) return "";
        acceptedTokens++;

        if (vocab.type() != KAILlamaVocabType.BPE) {
            return acceptFallback(token);
        }

        KAILlamaTokenType type = vocab.tokenType(token);
        if (type.isSpecial() || vocab.isEog(token) || token == vocab.bos()) {
            // Same UI policy as V6.32.0/4: model control tokens such as <think>
            // are visible in diagnostics but are not injected into answer text.
            return "";
        }

        String rawPiece = vocab.token(token);
        if (rawPiece != null && rawPiece.indexOf('\uFFFD') >= 0) {
            preCorruptedVocabPieces++;
            if (preCorruptedVocabPieces <= 3) {
                System.err.println("[KAI-UTF8-VOCAB] token=" + token
                        + " alreadyContainsReplacement=true source=GGUF_VOCAB"
                        + " recovery=REQUIRES_ORIGINAL_GGUF_BYTES");
            }
        }
        byte[] tokenBytes = KAIBpePieceBytes.decode(
                rawPiece, type.isByte(), utf8.hasPending());
        if (tokenBytes.length == 0) return "";
        String delta = utf8.accept(tokenBytes);
        published.append(delta);
        return delta;
    }

    /** Flush incomplete BPE byte tails on EOG or a bounded cutoff. */
    public String finish() {
        if (vocab.type() != KAILlamaVocabType.BPE) return "";
        String delta = utf8.finish();
        published.append(delta);
        return delta;
    }

    public long malformedUtf8Bytes() { return utf8.malformedBytes(); }
    public long preCorruptedVocabPieces() { return preCorruptedVocabPieces; }

    private String acceptFallback(int token) {
        fallbackTokens.add(token);
        String decoded = llama.detokenize(
                vocab,
                fallbackTokens.stream().mapToInt(Integer::intValue).toArray(),
                true,
                false);

        String old = published.toString();
        if (decoded.startsWith(old)) {
            String delta = decoded.substring(old.length());
            published.setLength(0);
            published.append(decoded);
            return delta;
        }

        int common = 0;
        int max = Math.min(decoded.length(), old.length());
        while (common < max && decoded.charAt(common) == old.charAt(common)) common++;
        String delta = decoded.substring(common);
        published.setLength(0);
        published.append(decoded);
        return delta;
    }

    public String text() {
        return published.toString();
    }

    public int tokenCount() {
        return acceptedTokens;
    }

    private static byte[] bpeTokenBytes(String piece, KAILlamaTokenType type) {
        if (piece == null || piece.isEmpty()) return new byte[0];

        if (piece.length() == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
            try {
                return new byte[]{(byte) Integer.parseInt(piece.substring(3, 5), 16)};
            } catch (NumberFormatException ignored) { }
        }

        if (type.isByte() && piece.length() == 1) {
            Integer value = UNICODE_TO_BYTE.get(piece.charAt(0));
            if (value != null) return new byte[]{(byte) (value & 0xff)};
        }

        ByteArrayOutputStream out = new ByteArrayOutputStream(piece.length());
        for (int i = 0; i < piece.length(); i++) {
            Integer value = UNICODE_TO_BYTE.get(piece.charAt(i));
            if (value == null) {
                // A normal textual piece outside GPT-2's reversible alphabet.
                return piece.getBytes(StandardCharsets.UTF_8);
            }
            out.write(value);
        }
        return out.toByteArray();
    }

    private static char[] buildByteToUnicode() {
        List<Integer> bs = new ArrayList<>();
        for (int i = 33; i <= 126; i++) bs.add(i);
        for (int i = 161; i <= 172; i++) bs.add(i);
        for (int i = 174; i <= 255; i++) bs.add(i);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n++);
            }
        }
        char[] map = new char[256];
        for (int i = 0; i < bs.size(); i++) map[bs.get(i)] = (char) cs.get(i).intValue();
        return map;
    }

    private static Map<Character, Integer> buildUnicodeToByte() {
        Map<Character, Integer> map = new HashMap<>();
        for (int i = 0; i < BYTE_TO_UNICODE.length; i++) map.put(BYTE_TO_UNICODE[i], i);
        return map;
    }
}
