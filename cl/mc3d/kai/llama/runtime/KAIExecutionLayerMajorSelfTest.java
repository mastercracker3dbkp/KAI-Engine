package cl.mc3d.kai.llama.runtime;

import java.util.HashMap;
import java.util.Map;

/** Portable source-level verification: exact token-major/layer-major parity and state safety. */
public final class KAIExecutionLayerMajorSelfTest {
    private static int passed;
    private static void ok(boolean value, String what) {
        if (!value) throw new AssertionError(what);
        passed++;
    }
    private static final class Counter implements KAIExecutionSession.State {
        private final KAIExecutionGraph.StateKind kind;
        int tokens;
        Counter(KAIExecutionGraph.StateKind kind) { this.kind=kind; }
        @Override public KAIExecutionGraph.StateKind kind() { return kind; }
        @Override public long usedTokens() { return tokens; }
        @Override public void clear() { tokens=0; }
    }
    private record Fixture(KAIExecutionGraph graph, KAIExecutionSession session,
            KAIExecutionGraphExecutor.KernelBinding kernel, Counter recurrent, Counter attention) { }
    private static Fixture setup(boolean failOnSecondLayerAtThree) {
        var g=KAIExecutionGraph.builder(4)
                .add("delta",KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,0,
                        KAIExecutionGraph.StateKind.RECURRENT,KAIExecutionGraph.INPUT)
                .add("attention",KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,1,
                        KAIExecutionGraph.StateKind.KV_CACHE,"delta").build();
        var rec=new Counter(KAIExecutionGraph.StateKind.RECURRENT);
        var kv=new Counter(KAIExecutionGraph.StateKind.KV_CACHE);
        KAIExecutionGraphExecutor.KernelBinding binding=new KAIExecutionGraphExecutor.KernelBinding() {
            @Override public boolean supports(KAIExecutionGraph.Node node) {return true;}
            @Override public float[] invoke(KAIExecutionGraph.Node n,float[][] in,int pos) {
                Counter state=n.layer()==0?rec:kv;
                if (state.tokens!=pos) throw new AssertionError("state position mismatch "+pos);
                if (failOnSecondLayerAtThree && n.layer()==1 && pos==3)
                    throw new IllegalStateException("INJECTED_BATCH_FAILURE");
                state.tokens++;
                float[] result=in[0].clone();
                for(int j=0;j<result.length;j++)result[j]+=pos*.02f+(n.layer()+1)*.1f;
                return result;
            }
        };
        Map<String,KAIExecutionSession.State> states=new HashMap<>();
        states.put("delta",rec);states.put("attention",kv);
        return new Fixture(g,new KAIExecutionSession(g,states),binding,rec,kv);
    }
    public static void main(String[] args) {
        for (int n:new int[]{1,2,5,31,203,512}) {
            float[][] rows=new float[n][4];
            for(int i=0;i<n;i++)for(int d=0;d<4;d++)rows[i][d]=(float)Math.sin(i*.03+d);
            Fixture token=setup(false),batch=setup(false);
            float[][] reference=new float[n][];
            for(int i=0;i<n;i++)reference[i]=KAIExecutionGraphExecutor.execute(
                    token.graph,rows[i],i,token.kernel,token.session);
            float[][] actual=KAIExecutionGraphExecutor.executeLayerMajor(
                    batch.graph,rows,0,batch.kernel,batch.session);
            for(int i=0;i<n;i++)for(int j=0;j<4;j++)
                ok(Float.floatToIntBits(reference[i][j])==Float.floatToIntBits(actual[i][j]),
                        "exact parity n="+n+" position="+i+" d="+j);
            ok(batch.session.position()==n,"commit n="+n);
            ok(batch.recurrent.tokens==n && batch.attention.tokens==n,"both memories n="+n);
            int old=batch.session.position();
            var next=new float[][]{{0.1f,0.2f,0.3f,0.4f}};
            KAIExecutionGraphExecutor.executeLayerMajor(batch.graph,next,old,batch.kernel,batch.session);
            ok(batch.session.position()==n+1,"continuation n="+n);
        }
        var fixture=setup(true);
        boolean rejected=false;
        try {
            KAIExecutionGraphExecutor.executeLayerMajor(fixture.graph,new float[5][4],
                    0,fixture.kernel,fixture.session);
        }catch(IllegalStateException e) { rejected=e.getMessage().contains("INJECTED_BATCH_FAILURE"); }
        ok(rejected,"injected failure propagated");
        ok(fixture.session.failed(),"partial state tainted");
        rejected=false;
        try {KAIExecutionGraphExecutor.executeLayerMajor(fixture.graph,new float[1][4],
                0,fixture.kernel,fixture.session);}
        catch(IllegalStateException e){rejected=true;}
        ok(rejected,"no replay after partial state change");
        Fixture invalid=setup(false);
        rejected=false;
        try {KAIExecutionGraphExecutor.executeLayerMajor(invalid.graph,
                new float[][]{{Float.NaN,0,0,0}},0,invalid.kernel,invalid.session);}
        catch(IllegalArgumentException e){rejected=true;}
        ok(rejected && !invalid.session.failed() && invalid.recurrent.tokens==0,
                "invalid input rejected before mutation");
        System.out.println("[KAI-LAYER-MAJOR-TEST] RESULT=PASS checks="+passed);
    }
}
