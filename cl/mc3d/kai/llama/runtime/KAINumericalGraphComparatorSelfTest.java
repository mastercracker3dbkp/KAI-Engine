package cl.mc3d.kai.llama.runtime;

import java.util.Map;

/** Synthetic CPU-vs-independent-provider parity; NOT a GPU probe. */
public final class KAINumericalGraphComparatorSelfTest {
    private KAINumericalGraphComparatorSelfTest() { }
    private static final KAIExecutionGraph GRAPH=KAIExecutionGraph.builder(2)
            .add("layer0", KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,0,
                    KAIExecutionGraph.StateKind.RECURRENT,KAIExecutionGraph.INPUT).build();
    private static final class State implements KAIExecutionSession.State {
        private int tokens;
        public KAIExecutionGraph.StateKind kind(){return KAIExecutionGraph.StateKind.RECURRENT;}
        public long usedTokens(){return tokens;}
        public void clear(){tokens=0;}
    }
    private static KAINumericalGraphComparator.Factory factory(float delta) {
        return graph -> {
            State memory=new State();
            var session=new KAIExecutionSession(graph,Map.of("layer0",memory));
            var kernels=new KAIExecutionGraphExecutor.KernelBinding(){
                public boolean supports(KAIExecutionGraph.Node node){return true;}
                public float[] invoke(KAIExecutionGraph.Node node,float[][] in,int pos){
                    memory.tokens++;
                    return new float[]{in[0][0]+pos+delta,in[0][1]-pos};
                }
            };
            return new KAINumericalGraphComparator.Running(session,kernels);
        };
    }
    public static void main(String[]args){
        float[][] inputs={{1,2},{3,4},{5,6},{7,8}};
        var exact=KAINumericalGraphComparator.compare(GRAPH,inputs,
                factory(0),factory(0),0,0);
        if(!exact.withinTolerance()||exact.tokens()!=4||exact.comparedValues()!=8
                ||exact.maximumAbsolute()!=0)throw new AssertionError("exact parity");
        var different=KAINumericalGraphComparator.compare(GRAPH,inputs,
                factory(0),factory(1e-2f),1e-4,1e-5);
        if(different.withinTolerance()||different.maximumAbsolute()<.009)
            throw new AssertionError("missing numerical mismatch");
        var tolerant=KAINumericalGraphComparator.compare(GRAPH,inputs,
                factory(0),factory(1e-2f),.02,0);
        if(!tolerant.withinTolerance())throw new AssertionError("tolerance rejected");
        boolean rejected=false;
        var f=factory(0);
        var same=f.fresh(GRAPH);
        try{KAINumericalGraphComparator.compare(GRAPH,inputs,
                g->same,g->same,0,0);}catch(IllegalArgumentException ex){
            rejected=ex.getMessage().contains("INDEPENDENT_CONTEXTS_REQUIRED");}
        if(!rejected)throw new AssertionError("shared memory accepted");
        System.out.println("KAI_NUMERICAL_COMPARATOR PASS cases=4 synthetic providers only; NOT CUDA certified");
    }
}
