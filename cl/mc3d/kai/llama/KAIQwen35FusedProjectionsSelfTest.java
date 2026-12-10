package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Portable independent projection-slice and fused GGUF output-layout tests. */
public final class KAIQwen35FusedProjectionsSelfTest {
    private KAIQwen35FusedProjectionsSelfTest() { }
    public static void main(String[] args) {
        // A stacked projection has [qkv, z]; slices must exactly match
        // independently calculated projections for each row.
        float[] weights = {
                1,2,3, 4,5,6, 7,8,9, 10,11,12,
                13,14,15, 16,17,18
        };
        var combined = KAIQwen35DeltaLayer.Projection.dense(6,3,weights);
        var qkv = KAIQwen35FusedProjections.slice(combined,0,4);
        var z = KAIQwen35FusedProjections.slice(combined,4,2);
        float[] input={2f,-1f,3f};
        float[] expected = combined.run(input);
        assertArrays(Arrays.copyOfRange(expected,0,4),qkv.run(input));
        assertArrays(Arrays.copyOfRange(expected,4,6),z.run(input));
        // Another GGUF layout stores [beta, alpha] with 2 value heads.
        var beta=KAIQwen35FusedProjections.slice(combined,0,2);
        var alpha=KAIQwen35FusedProjections.slice(combined,2,2);
        assertArrays(Arrays.copyOfRange(expected,0,2),beta.run(input));
        assertArrays(Arrays.copyOfRange(expected,2,4),alpha.run(input));
        int failures=0;
        try {KAIQwen35FusedProjections.slice(combined,-1,1);}catch(IllegalArgumentException ok){failures++;}
        try {KAIQwen35FusedProjections.slice(combined,4,3);}catch(IllegalArgumentException ok){failures++;}
        try {KAIQwen35FusedProjections.slice(combined,0,0);}catch(IllegalArgumentException ok){failures++;}
        if(failures!=3)throw new AssertionError("invalid slices accepted: "+failures);
        System.out.println("QWEN35_FUSED_PROJECTIONS PASS qkv+z beta+alpha invalidShape=3; realGGUF=NOT_TESTED");
    }
    private static void assertArrays(float[] a,float[] b){
        if(!Arrays.equals(a,b))throw new AssertionError(Arrays.toString(a)+" != "+Arrays.toString(b));
    }
}
