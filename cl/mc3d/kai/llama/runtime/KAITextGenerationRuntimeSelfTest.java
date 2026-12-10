package cl.mc3d.kai.llama.runtime;

import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/** Tests the orchestration contract, NOT real model output. */
public final class KAITextGenerationRuntimeSelfTest {
    private KAITextGenerationRuntimeSelfTest() { }
    private static int passed;
    private static void ok(boolean condition, String msg) {
        if (!condition) throw new AssertionError(msg);
        System.out.println("PASS TEXT " + ++passed + " " + msg);
    }
    private static void fails(String part, Runnable f) {
        try { f.run(); } catch (RuntimeException e) {
            if (e.getMessage() != null && e.getMessage().contains(part)) return;
            throw new AssertionError("Expected " + part, e);
        }
        throw new AssertionError("No failure " + part);
    }
    private static final KAIExecutionGraph GRAPH = KAIExecutionGraph.builder(2)
            .add("identity", KAIExecutionGraph.Operation.IDENTITY, -1,
                    KAIExecutionGraph.StateKind.NONE, KAIExecutionGraph.INPUT).build();
    private static final KAIExecutionGraphExecutor.KernelBinding KERNEL =
            new KAIExecutionGraphExecutor.KernelBinding() {
                public boolean supports(KAIExecutionGraph.Node n) { return true; }
                public float[] invoke(KAIExecutionGraph.Node n, float[][] x, int pos) {
                    return x[0].clone();
                }
            };
    private static final class Model implements KAITextGenerationRuntime.ModelOutput {
        public int vocabularySize() { return 7; }
        public float[] embedding(int t) { return new float[]{t, 1}; }
        public float[] logits(float[] hidden) {
            float[] logits = new float[vocabularySize()];
            Arrays.fill(logits, -10);
            logits[((int) hidden[0] + 1) % logits.length] = 10;
            return logits;
        }
    }
    private static final class Greedy implements KAITextGenerationRuntime.Sampler {
        int accepted;
        public int select(float[] logits) {
            int best=0;
            for(int i=1;i<logits.length;i++) if(logits[i]>logits[best])best=i;
            return best;
        }
        public void accept(int token) { accepted++; }
    }
    private static KAIExecutionSession session() { return new KAIExecutionSession(GRAPH, Map.of()); }
    public static void main(String[] args) {
        Model model = new Model();
        Greedy greedy = new Greedy();
        var session = session();
        var result = KAITextGenerationRuntime.generate(GRAPH, session, KERNEL,
                model, greedy, token -> false, new int[]{1,2}, 3, 4);
        ok(Arrays.equals(result.generatedTokens(), new int[]{3,4,5}), "prompt + autoregressive continuation");
        ok(result.evaluatedTokens()==4 && session.position()==4 && greedy.accepted==3,
                "evaluated token vs sampled token semantics");
        int[] copy=result.generatedTokens(); copy[0]=-1;
        ok(result.generatedTokens()[0]==3, "defensive result copy");
        var stopSession=session();
        var stop=KAITextGenerationRuntime.generate(GRAPH, stopSession, KERNEL,
                model,new Greedy(),token->token==4,new int[]{1,2},5,6);
        ok(Arrays.equals(stop.generatedTokens(), new int[]{3,4})
                && stop.endedByStopToken() && stopSession.position()==3,"EOS stops without extra decode");
        var budgetSession=session();
        fails("GRAPH_GENERATION_CONTEXT_EXCEEDED",()->KAITextGenerationRuntime.generate(
                GRAPH,budgetSession,KERNEL,model,new Greedy(),t->false,new int[]{1,2},3,3));
        ok(budgetSession.position()==0 && !budgetSession.failed(),"budget rejects before state mutation");
        fails("GRAPH_GENERATION_TOKEN_OUT_OF_VOCAB",()->KAITextGenerationRuntime.generate(
                GRAPH,session(),KERNEL,model,new Greedy(),t->false,new int[]{8},1,3));
        ok(true,"prompt token-id preflight");
        var badLogits=new KAITextGenerationRuntime.ModelOutput() {
            public int vocabularySize(){return 7;}
            public float[] embedding(int t){return model.embedding(t);}
            public float[] logits(float[] hidden){return new float[]{Float.NaN};}
        };
        var failed=session();
        fails("LOGITS_WIDTH_MISMATCH",()->KAITextGenerationRuntime.generate(
                GRAPH,failed,KERNEL,badLogits,new Greedy(),t->false,new int[]{1},1,2));
        ok(failed.failed() && failed.position()==1,"failed output stage taints committed session");
        failed.clear();
        ok(!failed.failed() && failed.position()==0,"new sequence reset");
        var badSampler=new KAITextGenerationRuntime.Sampler(){
            public int select(float[] logits){return 99;}
        };
        var sampledFailed=session();
        fails("GRAPH_GENERATION_TOKEN_OUT_OF_VOCAB",()->KAITextGenerationRuntime.generate(
                GRAPH,sampledFailed,KERNEL,model,badSampler,t->false,new int[]{1},1,2));
        ok(sampledFailed.failed(),"invalid generated token taints session");
        var zeroSession=session();
        var zero=KAITextGenerationRuntime.generate(GRAPH,zeroSession,KERNEL,model,new Greedy(),
                t->false,new int[]{1},0,1);
        ok(zero.generatedTokens().length==0 && zeroSession.position()==0,"zero-budget no execution");
        System.out.println("KAI_TEXT_GENERATION_RUNTIME PASS checks="+passed+" synthetic model only");
    }
}
