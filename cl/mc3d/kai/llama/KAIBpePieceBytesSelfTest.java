package cl.mc3d.kai.llama;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/** V6.54.22: covers literal Qwen characters and canonical GPT2 split bytes. */
public final class KAIBpePieceBytesSelfTest {
    public static void main(String[] args) {
        check("qué", "qué", false, false);
        check("Ġespañol", " español", false, false);
        check("¡", "¡", false, false);
        check("¿", "¿", false, false);
        check("Ġniño", " niño", false, false);
        check("Ã©", "é", false, false); // canonical GPT-2 encoding
        KAIIncrementalUtf8 utf8=new KAIIncrementalUtf8();
        assertTrue(utf8.accept(KAIBpePieceBytes.decode("Ã", false, false)).isEmpty());
        assertTrue("ñ".equals(utf8.accept(KAIBpePieceBytes.decode("±", false, utf8.hasPending()))));
        assertTrue("¡".equals(new KAIIncrementalUtf8().accept(
                KAIBpePieceBytes.decode("¡", false, false))));
        System.out.println("[KAI-TEST] bpe-utf8-piece-v6.54.22 PASS");
    }
    private static void check(String piece, String expected, boolean isByte, boolean pending) {
        byte[] actual=KAIBpePieceBytes.decode(piece,isByte,pending);
        assertTrue(Arrays.equals(expected.getBytes(StandardCharsets.UTF_8), actual));
    }
    private static void assertTrue(boolean ok) { if(!ok) throw new AssertionError(); }
}
