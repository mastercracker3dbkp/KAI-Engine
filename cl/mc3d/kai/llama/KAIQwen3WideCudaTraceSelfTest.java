package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Standalone CPU test: javac these two Java files and run this class. */
public final class KAIQwen3WideCudaTraceSelfTest {
    private KAIQwen3WideCudaTraceSelfTest() { }
    public static void main(String[] args) {
        check(Arrays.equals(KAIQwen3WideCudaTrace.samplePositions(0), new int[0]));
        check(Arrays.equals(KAIQwen3WideCudaTrace.samplePositions(1), new int[] {0}));
        check(Arrays.equals(KAIQwen3WideCudaTrace.samplePositions(2), new int[] {0,1}));
        check(Arrays.equals(KAIQwen3WideCudaTrace.samplePositions(2203), new int[] {0,1101,2202}));
        check(Arrays.equals(KAIQwen3WideCudaTrace.sampleHeads(8), new int[] {0,3,7}));
        float[] expected={0f,1f,2f,3f,4f,5f,6f,7f};
        float[] actual=expected.clone(); actual[6]=6.00062f;
        var stats=KAIQwen3WideCudaTrace.compare(actual,expected,4);
        check(stats.maxAbsHead()==1 && stats.maxAbsComponent()==2);
        check(stats.above5e4()==1 && stats.above1e3()==0 && stats.nonFinite()==0);
        check(stats.maxAbs()>0.0005 && stats.maxAbs()<0.0008);
        check(KAIQwen3WideCudaTrace.compare(expected,expected,4).maxAbs()==0);
        actual[4]=Float.NaN;
        check(KAIQwen3WideCudaTrace.compare(actual,expected,4).nonFinite()==1);
        check(Arrays.equals(expected, new float[]{0,1,2,3,4,5,6,7}));
        check(!KAIQwen3WideCudaTrace.enabledFor(6));
        System.setProperty("kai.qwen3.wide.trace.enabled","true");
        check(KAIQwen3WideCudaTrace.enabledFor(6) && !KAIQwen3WideCudaTrace.enabledFor(5));
        Object identity=new Object();
        check(KAIQwen3WideCudaTrace.firstGpuKv(identity,6));
        check(!KAIQwen3WideCudaTrace.firstGpuKv(identity,6));
        check(KAIQwen3WideCudaTrace.firstGpuRope(identity,6));
        check(!KAIQwen3WideCudaTrace.firstGpuRope(identity,6));
        System.out.println("PASS v6.54.56 Qwen3 Wide CUDA diagnostic statistics / selectors / idempotency");
    }
    private static void check(boolean ok) { if (!ok) throw new AssertionError("diagnostic trace self test failed"); }
}
