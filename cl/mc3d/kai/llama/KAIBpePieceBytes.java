package cl.mc3d.kai.llama;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * V6.54.22: decode GPT-2 byte alphabet without corrupting literal Unicode
 * pieces found in some GGUF vocabularies (notably Qwen-derived exports).
 * A complete, valid GPT-2 UTF-8 byte sequence always wins; explicit byte
 * tokens and continued multibyte sequences always retain byte semantics.
 */
final class KAIBpePieceBytes {
    private static final Map<Character, Integer> BYTE_VALUES = makeByteValues();
    private KAIBpePieceBytes() { }

    static byte[] decode(String piece, boolean byteToken, boolean pendingUtf8) {
        if (piece == null || piece.isEmpty()) return new byte[0];
        if (piece.length() == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
            try { return new byte[]{(byte) Integer.parseInt(piece.substring(3, 5), 16)}; }
            catch (NumberFormatException ignored) { }
        }
        ByteArrayOutputStream encoded = new ByteArrayOutputStream(piece.length());
        for (int i = 0; i < piece.length(); i++) {
            Integer b = BYTE_VALUES.get(piece.charAt(i));
            if (b == null) return piece.getBytes(StandardCharsets.UTF_8);
            encoded.write(b);
        }
        byte[] canonical = encoded.toByteArray();
        if (byteToken || pendingUtf8 || strictUtf8(canonical) || !literalLatinAccents(piece)) {
            return canonical;
        }
        // Some GGUF dictionaries already contain readable NFC/NFD accents,
        // while retaining GPT-2 Ġ/Ċ byte markers. Preserve each literal
        // accent as UTF-8, but keep the reversible marker alphabet as bytes.
        ByteArrayOutputStream mixed = new ByteArrayOutputStream(piece.length() * 2);
        for (int i = 0; i < piece.length(); i++) {
            char ch = piece.charAt(i);
            if (ch >= 0xA0 && ch <= 0xFF) {
                mixed.writeBytes(String.valueOf(ch).getBytes(StandardCharsets.UTF_8));
            } else {
                Integer b = BYTE_VALUES.get(ch);
                if (b != null) mixed.write(b);
                else mixed.writeBytes(String.valueOf(ch).getBytes(StandardCharsets.UTF_8));
            }
        }
        return mixed.toByteArray();
    }

    private static boolean literalLatinAccents(String piece) {
        // Ã/Â can represent the first UTF-8 octet of a GPT-2 byte sequence.
        // Do not convert such prefixes when a later token may complete them.
        if (piece.equals("Ã") || piece.equals("Â")) return false;
        for (int i = 0; i < piece.length(); i++) {
            char c = piece.charAt(i);
            if ((c >= 0xA0 && c <= 0xFF) && c != 'Ã' && c != 'Â') return true;
        }
        return false;
    }

    private static boolean strictUtf8(byte[] bytes) {
        try {
            StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes));
            return true;
        } catch (CharacterCodingException invalid) { return false; }
    }

    private static Map<Character, Integer> makeByteValues() {
        java.util.ArrayList<Integer> bs = new java.util.ArrayList<>();
        for (int b=33; b<=126; b++) bs.add(b);
        for (int b=161; b<=172; b++) bs.add(b);
        for (int b=174; b<=255; b++) bs.add(b);
        java.util.ArrayList<Integer> cs = new java.util.ArrayList<>(bs);
        int n=0;
        for (int b=0; b<256; b++) if (!bs.contains(b)) {
            bs.add(b); cs.add(256+n++);
        }
        Map<Character,Integer> values=new HashMap<>();
        for (int i=0; i<bs.size(); i++) values.put((char) cs.get(i).intValue(), bs.get(i));
        return values;
    }
}
