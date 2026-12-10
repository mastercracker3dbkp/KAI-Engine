package cl.mc3d.kai.llama.runtime;

import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/** Verify opt-in delegation to a shared decoder without changing legacy generation. */
public final class KAITextDecoderBridgeSelfTest {
    private KAITextDecoderBridgeSelfTest() { }
    public static void main(String[] args) {
        KAIExecutionGraph graph=KAIExecutionGraph.builder(3)
                .add("pass",KAIExecutionGraph.Operation.IDENTITY,-1,
                        KAIExecutionGraph.StateKind.NONE,KAIExecutionGraph.INPUT)
                .build();
        KAIExecutionSession session=new KAIExecutionSession(graph,Map.of());
        KAIExecutionGraphExecutor.KernelBinding kernels=new KAIExecutionGraphExecutor.KernelBinding() {
            @Override public boolean supports(KAIExecutionGraph.Node node) {return true;}
            @Override public float[] invoke(KAIExecutionGraph.Node node,float[][] inputs,int pos) {return inputs[0].clone();}
        };
        KAITextGenerationRuntime.ModelOutput model=new KAITextGenerationRuntime.ModelOutput() {
            @Override public int vocabularySize() {return 4;}
            @Override public float[] embedding(int tokenId) {return new float[]{tokenId,1,0};}
            @Override public float[] logits(float[] h) {return new float[]{0,0,3,1};}
        };
        AtomicInteger calls=new AtomicInteger();
        var result=KAITextGenerationRuntime.generate(graph,session,kernels,model,
                logits->2,token->false,new int[]{1,1},2,4,
                (g,input,position,operator,sequence)-> {
                    calls.incrementAndGet();
                    return KAIExecutionGraphExecutor.execute(g,input,position,operator,sequence);
                });
        if(calls.get()!=3 || session.position()!=3 || result.generatedTokens().length!=2
                || result.generatedTokens()[0]!=2 || result.generatedTokens()[1]!=2)
            throw new AssertionError("KAI_SHARED_DECODER_BRIDGE_FAILED");
        System.out.println("[KAI-SHARED-DECODER-BRIDGE] PASS 5 checks");
    }
}
