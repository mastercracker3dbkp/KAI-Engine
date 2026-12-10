package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAIBackendKernelBinding;
import cl.mc3d.kai.llama.runtime.KAIExecutionGraph;
import cl.mc3d.kai.llama.runtime.KAIExecutionGraphExecutor;
import cl.mc3d.kai.llama.runtime.KAIExecutionSession;
import java.util.HashMap;
import java.util.Map;

/**
 * All-four-layer CPU hybrid DAG integration using *synthetic* recurrent and
 * gated-attention weights. Does not establish correctness of production GGUF.
 */
public final class KAIQwen35HybridGraphSelfTest {
    private KAIQwen35HybridGraphSelfTest() {}
    private static KAIQwen35DeltaLayer.Projection p(int out,int in,float magnitude) {
        float[] v=new float[out*in];
        for(int r=0;r<out;r++)for(int c=0;c<in;c++)
            v[r*in+c]=((r*7+c*3)%5-2)*magnitude;
        return KAIQwen35DeltaLayer.Projection.dense(out,in,v);
    }
    private static KAIQwen35HybridBlock.Weights outer() {
        float[] ones={1,1,1,1};
        float[] zeros=new float[16];
        var z=KAIQwen35DeltaLayer.Projection.dense(4,4,zeros);
        return new KAIQwen35HybridBlock.Weights(4,4,1e-5f,ones,ones,z,z,z);
    }
    private static KAIQwen35DeltaLayer.Weights inner() {
        float[] conv=new float[12];
        for(int c=0;c<6;c++)conv[2*c+1]=1;
        return new KAIQwen35DeltaLayer.Weights(4,1,1,2,2,2,1e-5f,
                p(6,4,0.1f),p(2,4,0.1f),p(1,4,0.1f),p(1,4,0.1f),p(4,2,0.1f),
                conv,new float[]{-1},new float[]{0},new float[]{1,1});
    }
    private record Network(KAIExecutionGraph graph,KAIExecutionSession session,
            KAIBackendKernelBinding kernels) { }
    private static Network create() {
        KAIExecutionGraph.Builder gb=KAIExecutionGraph.builder(4);
        String previous=KAIExecutionGraph.INPUT;
        for(int layer=0;layer<4;layer++) {
            boolean delta=layer<3;
            String id="layer."+layer;
            gb.add(id, delta ? KAIExecutionGraph.Operation.GATED_DELTA_BLOCK
                    : KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,
                    layer,delta ? KAIExecutionGraph.StateKind.RECURRENT
                    : KAIExecutionGraph.StateKind.KV_CACHE,previous);
            previous=id;
        }
        KAIExecutionGraph graph=gb.build();
        Map<Integer,KAIQwen35HybridBlock> deltaBlocks=new HashMap<>();
        Map<String,KAIExecutionSession.State> memories=new HashMap<>();
        for(int i=0;i<3;i++) {
            int layer=i;
            KAIQwen35DeltaLayer delta=new KAIQwen35DeltaLayer(inner());
            deltaBlocks.put(layer,new KAIQwen35HybridBlock(outer(),(input,pos)-> {
                if(delta.tokensProcessed()!=pos)throw new IllegalStateException("SYNTH_DELTA_POSITION");
                return delta.step(input);
            }));
            memories.put("layer."+layer,new KAIExecutionSession.State() {
                public KAIExecutionGraph.StateKind kind() {return KAIExecutionGraph.StateKind.RECURRENT;}
                public long usedTokens() {return delta.tokensProcessed();}
                public void clear() {delta.reset();}
            });
        }
        var qg=p(8,4,0.01f);var kv=p(2,4,0.1f);var out=p(4,4,0.1f);
        var fullW=new KAIQwen35GatedAttentionCpu.Weights(4,2,1,2,2,1e-5f,1e5f,true,
                qg,kv,kv,out,new float[]{1,1},new float[]{1,1});
        var state=new KAIQwen35GatedAttentionCpu.KVState(1,2,16);
        memories.put("layer.3",state);
        var fullAttention=new KAIQwen35GatedAttentionCpu(fullW,state);
        var fullBlock=new KAIQwen35HybridBlock(outer(),fullAttention::step);
        KAIBackendKernelBinding.Kernel recurrentKernel=new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) {return deltaBlocks.containsKey(node.layer());}
            public float[] invoke(KAIExecutionGraph.Node node,float[][] x,int pos) {
                return deltaBlocks.get(node.layer()).forward(x[0],pos);
            }
        };
        KAIBackendKernelBinding.Kernel fullKernel=new KAIBackendKernelBinding.Kernel() {
            public boolean supports(KAIExecutionGraph.Node node) {return node.layer()==3;}
            public float[] invoke(KAIExecutionGraph.Node node,float[][] x,int pos) {
                return fullBlock.forward(x[0],pos);
            }
        };
        KAIBackendKernelBinding kernels=KAIBackendKernelBinding.builder(KAIBackendKernelBinding.Policy.CPU_ONLY)
                .register(KAIExecutionGraph.Operation.GATED_DELTA_BLOCK,recurrentKernel,null,false)
                .register(KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,fullKernel,null,false)
                .build();
        return new Network(graph,new KAIExecutionSession(graph,memories),kernels);
    }
    private static float[] token(int i) {
        return new float[]{(float)Math.sin(i+1), (float)Math.cos(i+1),i*.03f, 1};
    }
    public static void main(String[] args) {
        Network a=create(), b=create();
        float[][] expected=new float[6][];
        for(int i=0;i<6;i++) expected[i]=KAIExecutionGraphExecutor.execute(
                a.graph(),token(i),i,a.kernels(),a.session());
        for(int i=0;i<2;i++) KAIExecutionGraphExecutor.execute(
                b.graph(),token(i),i,b.kernels(),b.session());
        for(int i=2;i<6;i++) {
            float[] actual=KAIExecutionGraphExecutor.execute(
                    b.graph(),token(i),i,b.kernels(),b.session());
            for(int j=0;j<actual.length;j++) if(!Float.isFinite(actual[j]) || Math.abs(actual[j]-expected[i][j])>1e-6f)
                throw new AssertionError("Hybrid 2+4 prefill/decode mismatch at "+i+":"+j);
        }
        if(a.session().position()!=6 || b.session().position()!=6)
            throw new AssertionError("token continuation failed");
        b.session().clear();
        for(int i=0;i<6;i++) {
            float[] actual=KAIExecutionGraphExecutor.execute(
                    b.graph(),token(i),i,b.kernels(),b.session());
            for(int j=0;j<actual.length;j++)if(Math.abs(actual[j]-expected[i][j])>1e-6f)
                throw new AssertionError("hybrid reset mismatch");
        }
        System.out.println("QWEN35 HYBRID 3 DELTA + 1 GATED ATTENTION: PASS (synthetic CPU only)");
    }
}
