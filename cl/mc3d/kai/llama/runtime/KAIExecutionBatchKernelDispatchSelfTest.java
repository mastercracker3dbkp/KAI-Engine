package cl.mc3d.kai.llama.runtime;

import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/** Verifies opt-in Batch-N dispatch, graph state, and absence of CUDA mislabeling. */
public final class KAIExecutionBatchKernelDispatchSelfTest {
    public static void main(String[] args) {
        var graph=KAIExecutionGraph.builder(3)
                .add("r",KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,0,
                        KAIExecutionGraph.StateKind.RECURRENT,KAIExecutionGraph.INPUT)
                .add("a",KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,1,
                        KAIExecutionGraph.StateKind.KV_CACHE,"r").build();
        final int[] processed={0,0};
        AtomicInteger batchCalls=new AtomicInteger(),scalarCalls=new AtomicInteger();
        var states=Map.<String,KAIExecutionSession.State>of(
                "r",new KAIExecutionSession.State(){
                    public KAIExecutionGraph.StateKind kind(){return KAIExecutionGraph.StateKind.RECURRENT;}
                    public long usedTokens(){return processed[0];}
                    public void clear(){processed[0]=0;}
                },
                "a",new KAIExecutionSession.State(){
                    public KAIExecutionGraph.StateKind kind(){return KAIExecutionGraph.StateKind.KV_CACHE;}
                    public long usedTokens(){return processed[1];}
                    public void clear(){processed[1]=0;}
                });
        KAIBackendKernelBinding.Kernel kernel=new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node n){return true;}
            public float[] invoke(KAIExecutionGraph.Node n,float[][] args,int position){
                scalarCalls.incrementAndGet();
                if(processed[n.layer()]++!=position)throw new IllegalStateException("bad causal position");
                float[] out=args[0].clone();
                for(int d=0;d<out.length;d++)out[d]+=.1f*(n.layer()+1);
                return out;
            }
            @Override public float[][] invokeBatch(KAIExecutionGraph.Node n,float[][] rows,int start){
                batchCalls.incrementAndGet();
                float[][] out=new float[rows.length][];
                for(int i=0;i<rows.length;i++)out[i]=invoke(n,new float[][]{rows[i]},start+i);
                return out;
            }
        };
        var binding=KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.CPU_ONLY)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,kernel,null,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,kernel,null,false).build();
        if(binding.selected(graph.nodes().get(0))!=KAIBackendKernelBinding.Device.CPU)
            throw new AssertionError("composite must not claim CUDA");
        var session=new KAIExecutionSession(graph,states);
        float[][] input=new float[17][3];
        float[][] out=KAIExecutionGraphExecutor.executeLayerMajor(graph,input,0,binding,session);
        if(out.length!=17 || batchCalls.get()!=2 || scalarCalls.get()!=34 || session.position()!=17)
            throw new AssertionError("Batch dispatch/commit broken");
        for(float[] row:out)for(float x:row)if(Math.abs(x-.3f)>1e-6)
            throw new AssertionError("batch result mismatch");
        System.out.println("[KAI-LAYER-MAJOR-BATCH-DISPATCH] RESULT=PASS calls="+batchCalls
                +" positions="+session.position()+" device=CPU_COMPOSITE");
    }
}
