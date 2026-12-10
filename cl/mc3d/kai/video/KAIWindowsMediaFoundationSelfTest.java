package cl.mc3d.kai.video;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.awt.image.BufferedImage;
import java.util.Arrays;

/** Platform-independent contract tests. Native MP4 decoding requires Windows x64. */
public final class KAIWindowsMediaFoundationSelfTest {
    public static void main(String[] args) throws Exception {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment guid = KAIWindowsMediaFoundationDecoder.guid(arena,
                    "48eba18e-f8c9-4687-bf11-0a74c9f96a8f");
            byte[] expected = {(byte)0x8e,(byte)0xa1,(byte)0xeb,0x48,(byte)0xc9,(byte)0xf8,
                    (byte)0x87,0x46,(byte)0xbf,0x11,0x0a,0x74,(byte)0xc9,(byte)0xf9,0x6a,(byte)0x8f};
            require(Arrays.equals(expected, guid.toArray(ValueLayout.JAVA_BYTE)), "Windows GUID layout");
            MemorySegment pixels = arena.allocate(16);
            // Row 0: red, blue. Row 1: green, white. Memory as little-endian RGB32.
            pixels.set(ValueLayout.JAVA_INT_UNALIGNED, 0, 0x00FF0000);
            pixels.set(ValueLayout.JAVA_INT_UNALIGNED, 4, 0x000000FF);
            pixels.set(ValueLayout.JAVA_INT_UNALIGNED, 8, 0x0000FF00);
            pixels.set(ValueLayout.JAVA_INT_UNALIGNED, 12, 0x00FFFFFF);
            BufferedImage up = KAIWindowsMediaFoundationDecoder.rgb32(pixels, 2, 2, 8);
            require(up.getRGB(0,0) == 0xFFFF0000 && up.getRGB(1,0) == 0xFF0000FF
                    && up.getRGB(0,1) == 0xFF00FF00, "positive stride top-down");
            BufferedImage down = KAIWindowsMediaFoundationDecoder.rgb32(pixels, 2, 2, -8);
            require(down.getRGB(0,0) == 0xFF00FF00 && down.getRGB(1,1) == 0xFF0000FF,
                    "negative stride bottom-up");
            boolean invalid = false;
            try { KAIWindowsMediaFoundationDecoder.rgb32(pixels, 4, 2, 8); }
            catch (java.io.IOException e) { invalid = true; }
            require(invalid, "undersized native buffer rejected");
        }
        require(KAIWindowsMediaFoundationDecoder.readError(0x1), "MF read error flag");
        require(!KAIWindowsMediaFoundationDecoder.endOfStream(0x1), "Error must not be EOS");
        require(KAIWindowsMediaFoundationDecoder.endOfStream(0x2), "MF end of stream flag");
        require(!KAIWindowsMediaFoundationDecoder.readError(0x2), "EOS must not be error");
        require(KAIWindowsMediaFoundationDecoder.mediaTypeChanged(0x10), "MF native type change");
        require(KAIWindowsMediaFoundationDecoder.mediaTypeChanged(0x20), "MF output type change");
        require(!KAIWindowsMediaFoundationDecoder.mediaTypeChanged(0x100), "MF stream tick is not a type change");
        System.out.println("[KAI-MF-SELFTEST] GUID=PASS RGB32=PASS STRIDE=PASS BOUNDS=PASS FLAGS=PASS");
    }
    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
