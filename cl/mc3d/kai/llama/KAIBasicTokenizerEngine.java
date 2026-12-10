package cl.mc3d.kai.llama;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * V6.32.0 - tokenizer GGUF inicial compatible con la semántica de llama.cpp.
 *
 * Implementa las dos familias necesarias para el primer ciclo textual KAI:
 *
 * - SPM / SentencePiece (segmentación por score + byte fallback)
 * - BPE tipo GPT-2 (byte encoder + merges GGUF)
 *
 * El engine opera exclusivamente en CPU y no conoce Phoenix/OpenGL.
 */
public final class KAIBasicTokenizerEngine implements KAITokenizerEngine {

    private static final String META_MODEL = "tokenizer.ggml.model";
    private static final String META_TOKENS = "tokenizer.ggml.tokens";
    private static final String META_SCORES = "tokenizer.ggml.scores";
    private static final String META_TYPES = "tokenizer.ggml.token_type";
    private static final String META_MERGES = "tokenizer.ggml.merges";
    private static final String META_PRE = "tokenizer.ggml.pre";

    private static final Pattern GPT2_PRETOKEN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[\\p{L}]+| ?[\\p{N}]+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");

    // llama.cpp pre-tokenizer QWEN2 used by tokenizer.ggml.pre=deepseek-r1-qwen.
    private static final Pattern QWEN2_PRETOKEN = Pattern.compile(
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            + "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
            + "|\\p{N}"
            + "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
            + "|\\s*[\\r\\n]+"
            + "|\\s+(?!\\S)"
            + "|\\s+");

    private static final char[] BYTE_TO_UNICODE = buildByteToUnicode();
    private static final Map<Character, Integer> UNICODE_TO_BYTE = buildUnicodeToByte();

    @Override
    public KAILlamaVocab createVocab(KAIGGUFModelData modelData) {
        Objects.requireNonNull(modelData, "modelData");

        String model = stringValue(modelData.metadata(META_MODEL), "unknown");
        KAILlamaVocabType type = KAILlamaVocabType.fromGGUF(model);

        String[] tokens = stringArray(modelData.metadata(META_TOKENS));
        if (tokens.length == 0) {
            throw new IllegalArgumentException("GGUF tokenizer.ggml.tokens is missing or empty");
        }

        float[] scores = floatArray(modelData.metadata(META_SCORES), tokens.length);
        KAILlamaTokenType[] tokenTypes = tokenTypeArray(modelData.metadata(META_TYPES), tokens.length);

        int bos = intValue(modelData.metadata("tokenizer.ggml.bos_token_id"), KAILlamaVocab.TOKEN_NULL);
        int eos = intValue(modelData.metadata("tokenizer.ggml.eos_token_id"), KAILlamaVocab.TOKEN_NULL);
        int eot = intValue(modelData.metadata("tokenizer.ggml.eot_token_id"), KAILlamaVocab.TOKEN_NULL);
        int eom = intValue(modelData.metadata("tokenizer.ggml.eom_token_id"), KAILlamaVocab.TOKEN_NULL);
        int unk = intValue(modelData.metadata("tokenizer.ggml.unknown_token_id"), KAILlamaVocab.TOKEN_NULL);
        int sep = intValue(modelData.metadata("tokenizer.ggml.seperator_token_id"),
                intValue(modelData.metadata("tokenizer.ggml.separator_token_id"), KAILlamaVocab.TOKEN_NULL));
        int pad = intValue(modelData.metadata("tokenizer.ggml.padding_token_id"), KAILlamaVocab.TOKEN_NULL);
        int cls = intValue(modelData.metadata("tokenizer.ggml.cls_token_id"), KAILlamaVocab.TOKEN_NULL);
        int mask = intValue(modelData.metadata("tokenizer.ggml.mask_token_id"), KAILlamaVocab.TOKEN_NULL);

        boolean addBos = booleanValue(modelData.metadata("tokenizer.ggml.add_bos_token"), true);
        boolean addEos = booleanValue(modelData.metadata("tokenizer.ggml.add_eos_token"), false);

        Map<String, Integer> special = new LinkedHashMap<>();
        addSpecial(special, "bos", bos);
        addSpecial(special, "eos", eos);
        addSpecial(special, "eot", eot);
        addSpecial(special, "eom", eom);
        addSpecial(special, "unk", unk);
        addSpecial(special, "sep", sep);
        addSpecial(special, "pad", pad);
        addSpecial(special, "cls", cls);
        addSpecial(special, "mask", mask);

        for (int i = 0; i < tokenTypes.length; i++) {
            if (tokenTypes[i].isSpecial()) {
                special.putIfAbsent(tokens[i], i);
            }
        }

        KAILlamaVocab vocab = new KAILlamaVocab(
                type, model, tokens, scores, tokenTypes,
                bos, eos, eot, eom, unk, sep, pad, cls, mask,
                addBos, addEos, special);

        if (type == KAILlamaVocabType.BPE) {
            registerBpeMerges(vocab, modelData.metadata(META_MERGES));
            TokenizerPreRegistry.put(
                    vocab,
                    stringValue(modelData.metadata(META_PRE), ""));
        }
        return vocab;
    }

    @Override
    public int[] tokenize(KAILlamaVocab vocab, String text, boolean addSpecial, boolean parseSpecial) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(text, "text");
        ensureSupported(vocab.type());

        List<Integer> out = new ArrayList<>();
        if (addSpecial && vocab.addBos() && vocab.bos() != KAILlamaVocab.TOKEN_NULL) {
            out.add(vocab.bos());
        }

        if (parseSpecial) {
            tokenizeWithSpecials(vocab, text, out);
        } else {
            tokenizeNormal(vocab, text, out);
        }

        if (addSpecial && vocab.addEos() && vocab.eos() != KAILlamaVocab.TOKEN_NULL) {
            out.add(vocab.eos());
        }

        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    @Override
    public String detokenize(KAILlamaVocab vocab, int[] tokens, boolean removeSpecial, boolean unparseSpecial) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(tokens, "tokens");
        ensureSupported(vocab.type());

        if (vocab.type() == KAILlamaVocabType.BPE) {
            return detokenizeBpe(vocab, tokens, removeSpecial, unparseSpecial);
        }

        StringBuilder builder = new StringBuilder();
        ByteArrayOutputStream byteRun = new ByteArrayOutputStream();

        for (int token : tokens) {
            if (!vocab.isValidToken(token)) {
                continue;
            }
            KAILlamaTokenType type = vocab.tokenType(token);
            if (removeSpecial && (type.isSpecial() || vocab.isEog(token) || token == vocab.bos())) {
                continue;
            }
            if (type.isSpecial() && !unparseSpecial) {
                continue;
            }

            Integer byteValue = byteTokenValue(vocab.token(token), type);
            if (byteValue != null) {
                byteRun.write(byteValue);
                continue;
            }
            flushBytes(builder, byteRun);

            String piece = vocab.token(token);
            if (piece != null) {
                builder.append(piece.replace('\u2581', ' '));
            }
        }
        flushBytes(builder, byteRun);

        String result = builder.toString();
        if (result.startsWith(" ")) {
            result = result.substring(1);
        }
        return result;
    }

    @Override
    public String tokenToPiece(KAILlamaVocab vocab, int token) {
        Objects.requireNonNull(vocab, "vocab");
        if (!vocab.isValidToken(token)) {
            throw new IndexOutOfBoundsException("Invalid token id: " + token);
        }

        /*
         * V6.32.0: GPT-2/Qwen BPE stores byte values through the reversible
         * byte->unicode alphabet. Returning vocab.token(token) leaks internal
         * symbols such as Ġ/Ċ to the UI. llama_token_to_piece semantics are
         * textual, therefore decode the BPE bytes before returning the piece.
         * The interactive UI additionally uses KAIStreamingTokenDecoder to
         * handle UTF-8 code points split across token boundaries.
         */
        if (vocab.type() == KAILlamaVocabType.BPE) {
            return detokenizeBpe(vocab, new int[]{token}, false, true);
        }

        return vocab.token(token);
    }

    @Override
    public boolean supports(KAILlamaVocabType type) {
        return type == KAILlamaVocabType.SPM || type == KAILlamaVocabType.BPE;
    }

    private void tokenizeWithSpecials(KAILlamaVocab vocab, String text, List<Integer> out) {
        List<Map.Entry<String, Integer>> specials = new ArrayList<>();
        for (int i = 0; i < vocab.size(); i++) {
            if (vocab.tokenType(i).isSpecial()) {
                String piece = vocab.token(i);
                if (piece != null && !piece.isEmpty()) {
                    specials.add(Map.entry(piece, i));
                }
            }
        }
        specials.sort(Comparator.comparingInt((Map.Entry<String, Integer> e) -> e.getKey().length()).reversed());

        int cursor = 0;
        while (cursor < text.length()) {
            Map.Entry<String, Integer> found = null;
            int foundAt = text.length();
            for (Map.Entry<String, Integer> special : specials) {
                int pos = text.indexOf(special.getKey(), cursor);
                if (pos >= 0 && (pos < foundAt || (pos == foundAt && (found == null || special.getKey().length() > found.getKey().length())))) {
                    foundAt = pos;
                    found = special;
                }
            }
            if (found == null) {
                tokenizeNormal(vocab, text.substring(cursor), out);
                return;
            }
            if (foundAt > cursor) {
                tokenizeNormal(vocab, text.substring(cursor, foundAt), out);
            }
            out.add(found.getValue());
            cursor = foundAt + found.getKey().length();
        }
    }

    private void tokenizeNormal(KAILlamaVocab vocab, String text, List<Integer> out) {
        if (text.isEmpty()) return;
        switch (vocab.type()) {
            case SPM -> tokenizeSpm(vocab, text, out);
            case BPE -> tokenizeBpe(vocab, text, out);
            default -> throw new UnsupportedOperationException("Tokenizer not implemented for " + vocab.type());
        }
    }

    private void tokenizeSpm(KAILlamaVocab vocab, String text, List<Integer> out) {
        String normalized = text.replace(' ', '\u2581');
        if (!normalized.startsWith("\u2581")) {
            normalized = '\u2581' + normalized;
        }

        int n = normalized.length();
        double[] best = new double[n + 1];
        int[] prev = new int[n + 1];
        int[] tokenAt = new int[n + 1];
        Arrays.fill(best, Double.NEGATIVE_INFINITY);
        Arrays.fill(prev, -1);
        Arrays.fill(tokenAt, KAILlamaVocab.TOKEN_NULL);
        best[0] = 0.0;

        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < vocab.size(); i++) {
            KAILlamaTokenType tt = vocab.tokenType(i);
            if (!tt.isUnused() && !tt.isControl() && !tt.isByte()) {
                String p = vocab.token(i);
                if (p != null && !p.isEmpty()) candidates.add(i);
            }
        }

        for (int pos = 0; pos < n; pos++) {
            if (!Double.isFinite(best[pos])) continue;
            for (int id : candidates) {
                String piece = vocab.token(id);
                if (normalized.startsWith(piece, pos)) {
                    int end = pos + piece.length();
                    double score = best[pos] + vocab.score(id) + piece.length() * 1.0e-7;
                    if (score > best[end]) {
                        best[end] = score;
                        prev[end] = pos;
                        tokenAt[end] = id;
                    }
                }
            }
        }

        if (Double.isFinite(best[n])) {
            List<Integer> reversed = new ArrayList<>();
            for (int p = n; p > 0; p = prev[p]) {
                int id = tokenAt[p];
                if (id == KAILlamaVocab.TOKEN_NULL || prev[p] < 0) {
                    reversed.clear();
                    break;
                }
                reversed.add(id);
            }
            if (!reversed.isEmpty()) {
                for (int i = reversed.size() - 1; i >= 0; i--) out.add(reversed.get(i));
                return;
            }
        }

        // Fallback robusto: longest-match por posición y luego bytes UTF-8.
        int pos = 0;
        while (pos < normalized.length()) {
            int bestId = KAILlamaVocab.TOKEN_NULL;
            int bestLen = 0;
            float bestScore = -Float.MAX_VALUE;
            for (int id : candidates) {
                String piece = vocab.token(id);
                if (piece.length() >= bestLen && normalized.startsWith(piece, pos)) {
                    if (piece.length() > bestLen || vocab.score(id) > bestScore) {
                        bestId = id;
                        bestLen = piece.length();
                        bestScore = vocab.score(id);
                    }
                }
            }
            if (bestId != KAILlamaVocab.TOKEN_NULL) {
                out.add(bestId);
                pos += bestLen;
            } else {
                int cp = normalized.codePointAt(pos);
                String s = new String(Character.toChars(cp));
                emitBytes(vocab, s.getBytes(StandardCharsets.UTF_8), out);
                pos += Character.charCount(cp);
            }
        }
    }

    private void tokenizeBpe(KAILlamaVocab vocab, String text, List<Integer> out) {
        Map<String, Integer> ranks = bpeRanks(vocab);
        String pre = TokenizerPreRegistry.pre(vocab);
        Pattern pattern = ("deepseek-r1-qwen".equalsIgnoreCase(pre)
                || "qwen2".equalsIgnoreCase(pre))
                ? QWEN2_PRETOKEN
                : GPT2_PRETOKEN;
        Matcher matcher = pattern.matcher(text);
        int consumed = 0;
        while (matcher.find()) {
            if (matcher.start() > consumed) {
                bpeChunk(vocab, text.substring(consumed, matcher.start()), ranks, out);
            }
            bpeChunk(vocab, matcher.group(), ranks, out);
            consumed = matcher.end();
        }
        if (consumed < text.length()) {
            bpeChunk(vocab, text.substring(consumed), ranks, out);
        }
    }

    private void bpeChunk(KAILlamaVocab vocab, String chunk, Map<String, Integer> ranks, List<Integer> out) {
        byte[] bytes = chunk.getBytes(StandardCharsets.UTF_8);
        List<String> symbols = new ArrayList<>(bytes.length);
        for (byte b : bytes) symbols.add(String.valueOf(BYTE_TO_UNICODE[b & 0xff]));

        while (symbols.size() > 1) {
            int bestIndex = -1;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i + 1 < symbols.size(); i++) {
                String pair = symbols.get(i) + " " + symbols.get(i + 1);
                Integer rank = ranks.get(pair);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIndex = i;
                }
            }
            if (bestIndex < 0) break;
            symbols.set(bestIndex, symbols.get(bestIndex) + symbols.get(bestIndex + 1));
            symbols.remove(bestIndex + 1);
        }

        for (String symbol : symbols) {
            int id = vocab.tokenId(symbol);
            if (id != KAILlamaVocab.TOKEN_NULL) {
                out.add(id);
            } else {
                byte[] raw = decodeByteUnicode(symbol);
                emitBytes(vocab, raw, out);
            }
        }
    }

    private String detokenizeBpe(KAILlamaVocab vocab, int[] tokens, boolean removeSpecial, boolean unparseSpecial) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        StringBuilder text = new StringBuilder();
        for (int token : tokens) {
            if (!vocab.isValidToken(token)) continue;
            KAILlamaTokenType tt = vocab.tokenType(token);
            if (removeSpecial && (tt.isSpecial() || vocab.isEog(token) || token == vocab.bos())) continue;
            if (tt.isSpecial()) {
                flushBytes(text, bytes);
                if (unparseSpecial) text.append(vocab.token(token));
                continue;
            }
            Integer byteValue = byteTokenValue(vocab.token(token), tt);
            if (byteValue != null) {
                bytes.write(byteValue);
            } else {
                byte[] decoded = decodeByteUnicode(vocab.token(token));
                bytes.writeBytes(decoded);
            }
        }
        flushBytes(text, bytes);
        return text.toString();
    }

    private Map<String, Integer> bpeRanks(KAILlamaVocab vocab) {
        // Merges are attached to the synthetic special map by createVocab? No: the vocab
        // intentionally remains llama_vocab-like. For real GGUF, we derive merges lazily
        // through a registry populated by createVocab.
        return BpeMergeRegistry.ranks(vocab);
    }

    private static final class BpeMergeRegistry {
        private static final Map<KAILlamaVocab, Map<String, Integer>> RANKS =
                java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
        static void put(KAILlamaVocab vocab, Object mergesValue) {
            Object[] merges = objectArray(mergesValue);
            Map<String, Integer> ranks = new HashMap<>();
            for (int i = 0; i < merges.length; i++) {
                if (merges[i] != null) ranks.putIfAbsent(merges[i].toString(), i);
            }
            RANKS.put(vocab, ranks);
        }
        static Map<String, Integer> ranks(KAILlamaVocab vocab) {
            return RANKS.getOrDefault(vocab, Map.of());
        }
    }

    private static final class TokenizerPreRegistry {
        private static final Map<KAILlamaVocab, String> PRE =
                java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
        static void put(KAILlamaVocab vocab, String pre) {
            PRE.put(vocab, pre != null ? pre : "");
        }
        static String pre(KAILlamaVocab vocab) {
            return PRE.getOrDefault(vocab, "");
        }
    }

    // Hook after construction: kept in one place so KAILlamaVocab stays data-only.
    private KAILlamaVocab registerBpeMerges(KAILlamaVocab vocab, Object merges) {
        BpeMergeRegistry.put(vocab, merges);
        return vocab;
    }

    private void emitBytes(KAILlamaVocab vocab, byte[] bytes, List<Integer> out) {
        for (byte b : bytes) {
            int value = b & 0xff;
            String hex = String.format(Locale.ROOT, "<0x%02X>", value);
            int id = vocab.tokenId(hex);
            if (id == KAILlamaVocab.TOKEN_NULL) {
                id = vocab.tokenId(String.valueOf(BYTE_TO_UNICODE[value]));
            }
            if (id == KAILlamaVocab.TOKEN_NULL && vocab.unk() != KAILlamaVocab.TOKEN_NULL) {
                id = vocab.unk();
            }
            if (id == KAILlamaVocab.TOKEN_NULL) {
                throw new IllegalArgumentException("Tokenizer cannot encode byte 0x" + String.format(Locale.ROOT, "%02X", value));
            }
            out.add(id);
        }
    }

    private static Integer byteTokenValue(String piece, KAILlamaTokenType type) {
        if (piece != null && piece.length() == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
            try { return Integer.parseInt(piece.substring(3, 5), 16); } catch (NumberFormatException ignored) { }
        }
        if (type.isByte() && piece != null && piece.length() == 1) {
            Integer value = UNICODE_TO_BYTE.get(piece.charAt(0));
            if (value != null) return value;
        }
        return null;
    }

    private static void flushBytes(StringBuilder builder, ByteArrayOutputStream bytes) {
        if (bytes.size() == 0) return;
        builder.append(bytes.toString(StandardCharsets.UTF_8));
        bytes.reset();
    }

    private static byte[] decodeByteUnicode(String piece) {
        if (piece == null || piece.isEmpty()) return new byte[0];
        ByteArrayOutputStream out = new ByteArrayOutputStream(piece.length());
        for (int i = 0; i < piece.length(); i++) {
            char c = piece.charAt(i);
            Integer b = UNICODE_TO_BYTE.get(c);
            if (b == null) return piece.getBytes(StandardCharsets.UTF_8);
            out.write(b);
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

    private static String[] stringArray(Object value) {
        Object[] input = objectArray(value);
        String[] result = new String[input.length];
        for (int i = 0; i < input.length; i++) result[i] = input[i] != null ? input[i].toString() : "";
        return result;
    }

    private static float[] floatArray(Object value, int size) {
        Object[] input = objectArray(value);
        float[] result = new float[size];
        for (int i = 0; i < Math.min(size, input.length); i++) {
            if (input[i] instanceof Number n) result[i] = n.floatValue();
        }
        return result;
    }

    private static KAILlamaTokenType[] tokenTypeArray(Object value, int size) {
        Object[] input = objectArray(value);
        KAILlamaTokenType[] result = new KAILlamaTokenType[size];
        Arrays.fill(result, KAILlamaTokenType.NORMAL);
        for (int i = 0; i < Math.min(size, input.length); i++) {
            if (input[i] instanceof Number n) result[i] = KAILlamaTokenType.fromLlama(n.intValue());
        }
        return result;
    }

    private static Object[] objectArray(Object value) {
        return value instanceof Object[] array ? array : new Object[0];
    }

    private static String stringValue(Object value, String def) { return value != null ? value.toString() : def; }
    private static int intValue(Object value, int def) { return value instanceof Number n ? n.intValue() : def; }
    private static boolean booleanValue(Object value, boolean def) { return value instanceof Boolean b ? b : value instanceof Number n ? n.intValue() != 0 : def; }
    private static void addSpecial(Map<String, Integer> map, String name, int id) { if (id != KAILlamaVocab.TOKEN_NULL) map.put(name, id); }
    private void ensureSupported(KAILlamaVocabType type) { if (!supports(type)) throw new UnsupportedOperationException("Tokenizer not implemented for " + type); }
}
