package cl.mc3d.kai.llama;

import java.util.Map;

/** Pure Java regression for Qwen3.5 interleaved positions; not a GGUF test. */
public final class KAIQwen35MropeSelfTest {
    private KAIQwen35MropeSelfTest() { }
    private static int passed;
    private static void ok(boolean condition,String label) {
        if(!condition)throw new AssertionError(label);
        passed++;
    }
    private static void near(double expected,double actual,String label) {
        ok(Math.abs(expected-actual)<1e-5,label+" expected="+expected+" actual="+actual);
    }
    private static void rejects(Runnable action,String fragment) {
        try { action.run(); throw new AssertionError("expected rejection "+fragment); }
        catch(IllegalArgumentException|UnsupportedOperationException|IllegalStateException expected) {
            ok(expected.getMessage().contains(fragment),"rejection="+fragment);
        }
    }
    public static void main(String[] args) {
        var defaultConfig=Map.<String,Object>of("qwen35.rope.dimension_sections",new long[]{11,11,10,0});
        ok(KAIQwen35Mrope.rotaryDimensions(defaultConfig,256)==64,"partial rotary 64/256");
        ok(java.util.Arrays.equals(KAIQwen35Mrope.sections(defaultConfig,64),new int[]{11,11,10,0}),
                "sections from long[]");
        rejects(()->KAIQwen35Mrope.sections(defaultConfig,256),"SECTION_SUM");
        rejects(()->KAIQwen35Mrope.rotaryDimensions(Map.of(),256),"SECTIONS_REQUIRED");
        // Real KAIBasicGGUFLoader.readArray() materializes metadata as Object[].
        Object[] actualGgufArray = new Object[]{11, 11L, (short)10, (byte)0};
        var ggufConfig = Map.<String,Object>of("qwen35.rope.dimension_sections", actualGgufArray);
        ok(KAIQwen35Mrope.rotaryDimensions(ggufConfig,256)==64,"GGUF Object[] resolved partial 64/256");
        ok(java.util.Arrays.equals(KAIQwen35Mrope.sections(ggufConfig,64),
                new int[]{11,11,10,0}), "GGUF Object[] decoded safely");
        int[] defensive = KAIQwen35Mrope.sections(ggufConfig,64);
        defensive[0] = 77;
        ok(((Number)actualGgufArray[0]).intValue()==11,"GGUF metadata not mutated");
        var counted = Map.<String,Object>of("qwen35.rope.dimension_sections",
                new Object[]{11L,11L,10L,0L},"qwen35.rope.dimension_count",64L);
        ok(KAIQwen35Mrope.rotaryDimensions(counted,256)==64,"GGUF Object[] with explicit count");
        rejects(()->KAIQwen35Mrope.rotaryDimensions(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,0},
                "qwen35.rope.dimension_count",128),256),"SECTION_SUM");
        rejects(()->KAIQwen35Mrope.rotaryDimensions(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,0},
                "qwen35.rope.dimension_count",64.5),256),"INVALID_SECTION_VALUE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10}),64),"FOUR_SECTIONS");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,"0"}),64),"INVALID_SECTION_VALUE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,0.5}),64),"INVALID_SECTION_VALUE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,Double.NaN}),64),"INVALID_SECTION_VALUE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,-10,0}),64),"NEGATIVE_SECTION");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,Long.MAX_VALUE}),64),"OUT_OF_RANGE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{Integer.MAX_VALUE,11,10,0}),64),"SUM_OUT_OF_RANGE");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{0,11,10,0}),42),"TIME_REQUIRED");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,0}),128),"SECTION_SUM");
        rejects(()->KAIQwen35Mrope.rotaryDimensions(Map.of(
                "qwen35.rope.dimension_sections",new Object[]{11,11,10,0}),32),"ROTARY_DIM_INVALID");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new int[]{11,11,10,0}),63),"INVALID_DIMENSIONS");
        rejects(()->KAIQwen35Mrope.sections(Map.of(
                "qwen35.rope.dimension_sections",new double[]{11,11,10,0}),64),"UNSUPPORTED_SECTION_ARRAY");

        var listConfig=Map.<String,Object>of("qwen35.rope.dimension_sections",
                java.util.List.of(1,1,1,0),"qwen35.rope.dimension_count",6);
        ok(KAIQwen35Mrope.rotaryDimensions(listConfig,8)==6,"metadata dims");
        float[] vector={1f,1f,1f,0f,0f,0f,9f,7f};
        KAIQwen35Mrope.apply(vector,1,8,6,new int[]{2,4,3,0},new int[]{1,1,1,0},100f,true);
        near(Math.cos(2),vector[0],"temporal first");
        near(Math.sin(2),vector[3],"temporal second");
        near(Math.cos(3/Math.pow(100,2.0/6)),vector[1],"height first");
        near(Math.cos(4/Math.pow(100,4.0/6)),vector[2],"width first");
        near(9,vector[6],"unrotated tail");
        near(7,vector[7],"unrotated tail 2");
        float[] scalar={1f,1f,1f,0,0,0,0,0};
        KAIQwen35Mrope.apply(scalar,1,8,6,new int[]{5,5,5,5},new int[]{1,1,1,0},100f,true);
        for(int i=0;i<3;i++)near(Math.cos(5/Math.pow(100,2.0*i/6)),scalar[i],"text axis " +i);
        var schedule=new KAIQwen35RopeSchedule();
        ok(java.util.Arrays.equals(schedule.prepare(0,null),new int[]{0,0,0,0}),"initial text");
        ok(java.util.Arrays.equals(schedule.positions(0),new int[]{0,0,0,0}),"position selection");
        schedule.commit(0);
        ok(schedule.nextLogicalPosition()==1,"next text 1");
        schedule.prepare(1,new int[]{1,3,5,0});
        rejects(()->schedule.prepare(2,null),"PENDING_POSITION");
        schedule.commit(1);
        ok(schedule.visualSeen() && schedule.nextLogicalPosition()==6,"visual cursor");
        ok(java.util.Arrays.equals(schedule.prepare(2,null),new int[]{6,6,6,6}),"continuation");
        schedule.abort();schedule.clear();
        ok(!schedule.visualSeen() && schedule.nextLogicalPosition()==0,"reset");
        rejects(()->schedule.prepare(0,new int[]{-1,0,0,0}),"AXES_NEGATIVE");
        System.out.println("KAI_QWEN35_MROPE_REGRESSION PASS checks="+passed);
    }
}
