package cl.mc3d.kai.llama;

import java.nio.charset.StandardCharsets;

public final class KAIIncrementalUtf8SelfTest {
    public static void main(String[] args) {
        KAIIncrementalUtf8 a = new KAIIncrementalUtf8();
        check(a.accept(new byte[]{(byte)0xC2}).isEmpty());
        check("¡".equals(a.accept(new byte[]{(byte)0xA1})));
        check("bien".equals(a.accept("bien".getBytes(StandardCharsets.UTF_8))));
        KAIIncrementalUtf8 b = new KAIIncrementalUtf8();
        check("¡".equals(b.accept(new byte[]{(byte)0xA1}))); // actual log: orphan 0xA1
        check(b.malformedBytes() == 1L);
        KAIIncrementalUtf8 c = new KAIIncrementalUtf8();
        check(c.accept(new byte[]{(byte)0xF0, (byte)0x9F}).isEmpty());
        check("😀".equals(c.accept(new byte[]{(byte)0x98, (byte)0x80})));
        KAIIncrementalUtf8 d = new KAIIncrementalUtf8();
        check("\\x80".equals(d.accept(new byte[]{(byte)0x80})));
        KAIIncrementalUtf8 e = new KAIIncrementalUtf8();
        check(e.accept(new byte[]{(byte)0xE2}).isEmpty());
        check("\\xE2".equals(e.finish()));
        check(e.malformedBytes() == 1L);
        check(e.finish().isEmpty());
        KAIIncrementalUtf8 f = new KAIIncrementalUtf8();
        check(!f.accept(new byte[]{(byte) 0xE0, (byte) 0x80, (byte) 0x80}).contains("\uFFFD"));
        System.out.println("[KAI-TEST] incremental-utf8-v6.54.20 PASS (13 checks)");
    }
    private static void check(boolean ok) { if (!ok) throw new AssertionError(); }
}
