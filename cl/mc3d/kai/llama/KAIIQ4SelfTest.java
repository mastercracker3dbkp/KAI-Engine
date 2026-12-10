package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Pure CPU reference tests for the GGML IQ4_NL and IQ4_XS packed formats.
 * Run on the KAI Java 25 runtime: java cl.mc3d.kai.llama.KAIIQ4SelfTest
 */
public final class KAIIQ4SelfTest {
    private static final int[] LEVELS = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    private KAIIQ4SelfTest() {}

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
    private static void near(float actual, float expected, String what) {
        if (!Float.isFinite(actual) || Math.abs(actual - expected) > 1e-4f * Math.max(1f, Math.abs(expected))) {
            throw new AssertionError(what + ": actual=" + actual + " expected=" + expected);
        }
    }
    private static void verify(KAITensorType type, int elements, int bytes) {
        check(type.blockSize() == elements, type + " block elements");
        check(type.blockBytes() == bytes, type + " block bytes");
        check(type.byteSize(elements * 2L) == bytes * 2L, type + " GGUF bytes");
        check(KAIAllQCodec.blockElements(type) == elements, type + " codec block elements");
        check(KAIAllQCodec.blockBytes(type) == bytes, type + " codec block bytes");
        ByteBuffer bb = ByteBuffer.allocate(bytes * 2).order(ByteOrder.LITTLE_ENDIAN);
        float[] expected = new float[elements * 2];
        float[] vector = new float[elements * 2];
        for (int b = 0; b < 2; b++) {
            int o = b * bytes;
            float d = b == 0 ? 0.125f : -0.25f;
            bb.putShort(o, Float.floatToFloat16(d));
            if (type == KAITensorType.IQ4_XS) {
                int high = 0;
                for (int ib = 0; ib < 8; ib++) {
                    int scale = (ib * 7 + b * 11) & 63;
                    high |= (scale >>> 4) << (2 * ib);
                    int j = o + 4 + ib / 2;
                    int prev = Byte.toUnsignedInt(bb.get(j));
                    bb.put(j, (byte) (prev | ((scale & 15) << ((ib & 1) * 4))));
                }
                bb.putShort(o + 2, (short) high);
            }
            for (int i = 0; i < elements / 2; i++) {
                int low = (i * 3 + b) & 15;
                int high = (i * 5 + 7 + b) & 15;
                bb.put(o + (type == KAITensorType.IQ4_XS ? 8 : 2) + i, (byte)(low | (high << 4)));
            }
            for (int i = 0; i < elements; i++) {
                int nibbleIndex = i % 32;
                int pair = i % 16;
                int packedIndex = type == KAITensorType.IQ4_XS ? (i / 32) * 16 + pair : pair;
                int value = Byte.toUnsignedInt(bb.get(o + (type == KAITensorType.IQ4_XS ? 8 : 2) + packedIndex));
                int index = nibbleIndex < 16 ? value & 15 : value >>> 4;
                int scale = 1;
                if (type == KAITensorType.IQ4_XS) {
                    int sub = i / 32;
                    int low = Byte.toUnsignedInt(bb.get(o + 4 + sub / 2));
                    int high = Short.toUnsignedInt(bb.getShort(o + 2));
                    scale = (((low >>> ((sub & 1) * 4)) & 15) | (((high >>> (sub * 2)) & 3) << 4)) - 32;
                }
                expected[b * elements + i] = d * scale * LEVELS[index];
                vector[b * elements + i] = (float)(Math.cos(i * 0.015 + b) * 0.25);
            }
        }
        MemorySegment packed = MemorySegment.ofArray(bb.array());
        float[] got = new float[elements * 2];
        KAIAllQCodec.dequantizeRow(type, packed, 0, elements * 2, got, 0);
        float expectedDot = 0f;
        for (int i = 0; i < got.length; i++) {
            near(got[i], expected[i], type + " dequant[" + i + "]");
            expectedDot += expected[i] * vector[i];
        }
        near(KAIAllQCodec.dotRow(type, packed, 0, got.length, vector), expectedDot, type + " dot");
        System.out.println("[KAI-IQ4-SELFTEST] type=" + type + " block=" + elements + "/" + bytes + " RESULT=PASS");
    }
    public static void main(String[] args) {
        verify(KAITensorType.IQ4_NL, 32, 18);
        verify(KAITensorType.IQ4_XS, 256, 136);
    }
}
