package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * CPU reference of the interleaved Qwen3.5 multi-axis rotary embedding.
 * Logical positions use the existing KAI tuple [time, width, height, other].
 * The spatial-frequency ordering is T/H/W, matching rope_multi with the
 * qwen35.rope.dimension_sections GGUF array. Positions never refer to physical
 * KV indices, which remain contiguous and are managed by the graph session.
 */
public final class KAIQwen35Mrope {
    private KAIQwen35Mrope() { }

    /**
     * Resolve the exact partial rotary size. GGUF array metadata is returned as
     * Object[] by KAIBasicGGUFLoader, not as an int[] or Number[].
     *
     * A missing array is NOT evidence that a hard-coded geometry is valid.
     */
    public static int rotaryDimensions(Map<String, ?> metadata, int headDim) {
        if (metadata == null || headDim < 2)
            throw new IllegalArgumentException("QWEN35_MROPE_HEAD_DIM_INVALID");
        int[] slices = readSections(metadata);
        int derived = rotarySize(slices);
        Object declared = metadata.get("qwen35.rope.dimension_count");
        if (declared != null) {
            int requested = nonNegativeExactInt(declared);
            if (requested < 2 || (requested & 1) != 0)
                throw new IllegalArgumentException("QWEN35_MROPE_INVALID_DIMENSIONS");
            if (requested > headDim)
                throw new IllegalArgumentException("QWEN35_MROPE_EXCEEDS_HEAD");
            if (requested != derived)
                throw new IllegalArgumentException("QWEN35_MROPE_SECTION_SUM expected="
                        + requested / 2 + " actual=" + derived / 2
                        + " sections=" + Arrays.toString(slices));
        }
        if (derived > (headDim & ~1))
            throw new IllegalArgumentException("QWEN35_MROPE_DERIVED_ROTARY_DIM_INVALID");
        return derived;
    }

    public static int[] sections(Map<String, ?> metadata, int ropeDims) {
        if (metadata == null || ropeDims <= 0 || (ropeDims & 1) != 0)
            throw new IllegalArgumentException("QWEN35_MROPE_INVALID_DIMENSIONS");
        int[] result = readSections(metadata);
        int sum = rotarySize(result) / 2;
        if (sum != ropeDims / 2)
            throw new IllegalArgumentException("QWEN35_MROPE_SECTION_SUM expected=" + ropeDims / 2
                    + " actual=" + sum + " sections=" + Arrays.toString(result));
        return result;
    }

    /**
     * GGUF metadata arrays preserve their scalar types inside Object[]. Also
     * accept primitive Java arrays and Lists used by tests or other loaders.
     * Return a defensive copy, never mutate the GGUF metadata.
     */
    private static int[] readSections(Map<String, ?> metadata) {
        Object raw = metadata.get("qwen35.rope.dimension_sections");
        if (raw == null)
            throw new UnsupportedOperationException("QWEN35_MROPE_GGUF_SECTIONS_REQUIRED key=qwen35.rope.dimension_sections");
        final int length;
        if (raw instanceof int[] value) length = value.length;
        else if (raw instanceof long[] value) length = value.length;
        else if (raw instanceof Object[] value) length = value.length;
        else if (raw instanceof List<?> value) length = value.size();
        else throw new IllegalArgumentException("QWEN35_MROPE_UNSUPPORTED_SECTION_ARRAY type="
                + raw.getClass().getName());
        if (length != 4)
            throw new IllegalArgumentException("QWEN35_MROPE_EXPECTED_FOUR_SECTIONS");
        int[] sections = new int[4];
        for (int i = 0; i < 4; i++) {
            Object item = raw instanceof int[] a ? a[i]
                    : raw instanceof long[] a ? a[i]
                    : raw instanceof Object[] a ? a[i]
                    : ((List<?>)raw).get(i);
            sections[i] = nonNegativeExactInt(item);
        }
        // Time must be represented explicitly; 0-padding of the final axis is
        // valid, but an all-empty or time-less geometry is not.
        if (sections[0] == 0)
            throw new IllegalArgumentException("QWEN35_MROPE_SECTION_TIME_REQUIRED");
        return sections;
    }

    /** Reject lossy Number.intValue() truncation and signed/unsigned overflow. */
    private static int nonNegativeExactInt(Object value) {
        if (!(value instanceof Number number))
            throw new IllegalArgumentException("QWEN35_MROPE_INVALID_SECTION_VALUE");
        if (number instanceof Byte || number instanceof Short
                || number instanceof Integer || number instanceof Long) {
            long v = number.longValue();
            if (v < 0)
                throw new IllegalArgumentException("QWEN35_MROPE_NEGATIVE_SECTION");
            if (v > Integer.MAX_VALUE)
                throw new IllegalArgumentException("QWEN35_MROPE_SECTION_VALUE_OUT_OF_RANGE");
            return (int) v;
        }
        double d = number.doubleValue();
        if (!Double.isFinite(d) || d != Math.rint(d))
            throw new IllegalArgumentException("QWEN35_MROPE_INVALID_SECTION_VALUE");
        if (d < 0)
            throw new IllegalArgumentException("QWEN35_MROPE_NEGATIVE_SECTION");
        if (d > Integer.MAX_VALUE)
            throw new IllegalArgumentException("QWEN35_MROPE_SECTION_VALUE_OUT_OF_RANGE");
        return (int) d;
    }

    private static int rotarySize(int[] sections) {
        long sum = 0;
        for (int section : sections) sum += section;
        if (sum <= 0 || sum > Integer.MAX_VALUE / 2)
            throw new IllegalArgumentException("QWEN35_MROPE_SECTION_SUM_OUT_OF_RANGE");
        return (int) (sum * 2);
    }

    public static void apply(float[] values, int heads, int headDim, int ropeDims,
            int[] positions, int[] sections, float freqBase, boolean neox) {
        if (values == null || heads < 1 || headDim < 1 || values.length != heads*headDim
                || positions == null || positions.length != 4 || sections == null || sections.length != 4
                || ropeDims < 2 || ropeDims > headDim || (ropeDims & 1) != 0
                || !(freqBase>0) || !Float.isFinite(freqBase))
            throw new IllegalArgumentException("QWEN35_MROPE_INVALID_INPUT");
        int[] copy = sections.clone();
        int total=0;
        for (int s:copy) { if (s<0) throw new IllegalArgumentException("QWEN35_MROPE_SECTION_NEGATIVE"); total+=s; }
        if (total != ropeDims/2) throw new IllegalArgumentException("QWEN35_MROPE_SECTION_SUM");
        for (int p:positions) if(p<0) throw new IllegalArgumentException("QWEN35_MROPE_POSITION_NEGATIVE");
        int half=ropeDims/2;
        for(int head=0; head<heads; head++) {
            for(int i=0; i<half; i++) {
                int sector=i%total;
                int axis;
                if (sector%3==1 && sector<3*copy[1]) axis=2; // height
                else if (sector%3==2 && sector<3*copy[2]) axis=1; // width
                else if (sector%3==0 && sector<3*copy[0]) axis=0; // time
                else axis=3; // remaining dimension
                double angle=positions[axis]/Math.pow(freqBase,2.0*i/ropeDims);
                float cos=(float)Math.cos(angle), sin=(float)Math.sin(angle);
                int a=head*headDim+(neox ? i : i*2);
                int b=head*headDim+(neox ? i+half : i*2+1);
                float x=values[a],y=values[b];
                values[a]=x*cos-y*sin;
                values[b]=x*sin+y*cos;
            }
        }
    }
}
