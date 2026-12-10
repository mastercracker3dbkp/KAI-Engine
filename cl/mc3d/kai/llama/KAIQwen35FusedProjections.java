package cl.mc3d.kai.llama;

import java.util.Arrays;
import java.util.Objects;

/**
 * Architecture adapter for GGUF output-concatenated linear projections.
 * Splitting the OUTPUT of a quantized mat-vec is mathematically equivalent to
 * splitting its rows, while leaving IQ4_XS/IQ4_NL blocks and the shared
 * KAILlamaWeightMatrix implementation untouched.
 *
 * Offsets are in output scalars, not packed bytes or GGUF blocks.
 */
public final class KAIQwen35FusedProjections {
    private KAIQwen35FusedProjections() { }

    public static KAIQwen35DeltaLayer.Projection slice(
            KAIQwen35DeltaLayer.Projection combined, int from, int length) {
        Objects.requireNonNull(combined, "combined");
        if (from < 0 || length <= 0 || (long) from + length > combined.output())
            throw new IllegalArgumentException("GGUF_FUSED_PROJECTION_SLICE_INVALID");
        return new KAIQwen35DeltaLayer.Projection(combined.input(), length,
                new KAIQwen35DeltaLayer.BatchOperator() {
                    @Override public float[] apply(float[] input) {
                        return Arrays.copyOfRange(combined.run(input), from, from + length);
                    }
                    @Override public float[][] applyBatch(float[][] input) {
                        float[][] full=combined.runBatch(input);
                        float[][] output=new float[full.length][];
                        for(int i=0;i<full.length;i++)
                            output[i]=Arrays.copyOfRange(full[i],from,from+length);
                        return output;
                    }
                });
    }
}
