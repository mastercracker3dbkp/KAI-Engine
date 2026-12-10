package cl.mc3d.kai.llama.runtime;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/** Static prefill/position tests; no actual vision encoder. */
public final class KAIMultimodalInputPlanSelfTest {
    private KAIMultimodalInputPlanSelfTest() { }
    private static int passed;
    private static void ok(boolean yes,String what) {
        if(!yes)throw new AssertionError(what);
        System.out.println("PASS MEDIA "+(++passed)+" "+what);
    }
    private static void fails(String msg,Runnable test) {
        try{test.run();}catch(RuntimeException ex){
            if(ex.getMessage()!=null && ex.getMessage().contains(msg))return;
            throw new AssertionError("Expected "+msg,ex);
        }
        throw new AssertionError("No failure "+msg);
    }
    private static KAIMultimodalInputPlan.ProjectedVision frame(long timestamp, int frame) {
        return new KAIMultimodalInputPlan.ProjectedVision(
                KAIMultimodalInputPlan.VisualKind.VIDEO_FRAME,"video","projector:v1",
                "model:v1",timestamp,new float[][]{{frame,0},{frame,1}},
                new KAIMultimodalInputPlan.Position[]{
                        new KAIMultimodalInputPlan.Position(frame,0,0),
                        new KAIMultimodalInputPlan.Position(frame,0,1)});
    }
    public static void main(String[] args){
        float[][] image={{2,3}};
        var picture=new KAIMultimodalInputPlan.ProjectedVision(
                KAIMultimodalInputPlan.VisualKind.IMAGE,"image","projector:v1","model:v1",
                0,image,new KAIMultimodalInputPlan.Position[]{
                        new KAIMultimodalInputPlan.Position(0,0,0)});
        image[0][0]=999;
        ok(picture.embeddings()[0][0]==2,"projected image copied defensively");
        var plan=new KAIMultimodalInputPlan("model:v1",2,List.of(
                new KAIMultimodalInputPlan.Text(new int[]{1,2}),
                picture,frame(1000,0),frame(2000,1)),7);
        ok(plan.totalTokens()==7 && plan.requiresMultiaxisPositions(),"text/image/video token ordering");
        fails("MEDIA_VIDEO_PTS_NOT_ASCENDING",()->new KAIMultimodalInputPlan(
                "model:v1",2,List.of(frame(2000,0),frame(1000,1)),10));
        ok(true,"nonascending PTS rejected");
        fails("MEDIA_VIDEO_PTS_NOT_ASCENDING",()->new KAIMultimodalInputPlan(
                "model:v1",2,List.of(frame(2000,0),
                        new KAIMultimodalInputPlan.ProjectedVision(
                            KAIMultimodalInputPlan.VisualKind.IMAGE,"image2","projector:v1","model:v1",
                            0,new float[][]{{1,2}},new KAIMultimodalInputPlan.Position[]{
                                new KAIMultimodalInputPlan.Position(0,0,0)}),frame(1000,1)),10));
        ok(true,"nonadjacent video PTS regression rejected");
        fails("MEDIA_MODEL_ID_MISMATCH",()->new KAIMultimodalInputPlan(
                "other",2,List.of(picture),10));
        fails("MEDIA_PREFILL_BUDGET_EXCEEDED",()->new KAIMultimodalInputPlan(
                "model:v1",2,List.of(frame(1000,0)),1));
        ok(true,"identity and token budgets preflight");
        AtomicInteger invoked=new AtomicInteger();
        var kernel=new KAIMultimodalPrefillRuntime.Kernel(){
            public boolean acceptsModel(String id){return "model:v1".equals(id);}
            public boolean supportsMultiaxisPositions(){return false;}
            public boolean acceptsProjector(String model,String projector){return true;}
            public void abortPartialSequence() { }
            public float[] embedText(int token){return new float[]{token,0};}
            public float[] evaluate(float[] embedding,int pos,KAIMultimodalInputPlan.Position axes){
                invoked.incrementAndGet();return embedding;
            }
        };
        fails("MEDIA_MULTIAxis_POSITION_KERNEL_REQUIRED",()->
                KAIMultimodalPrefillRuntime.prefill(plan,kernel));
        ok(invoked.get()==0,"unsafe single-axis visual path rejected BEFORE side effects");
        var aware=new KAIMultimodalPrefillRuntime.Kernel(){
            public boolean acceptsModel(String id){return "model:v1".equals(id);}
            public boolean supportsMultiaxisPositions(){return true;}
            public boolean acceptsProjector(String model,String projector){return "projector:v1".equals(projector);}
            public void abortPartialSequence() { }
            public float[] embedText(int token){return new float[]{token,0};}
            public float[] evaluate(float[] embedding,int pos,KAIMultimodalInputPlan.Position axes){
                if(pos>=2 && axes==null)throw new AssertionError("missing visual coordinates");
                return new float[]{embedding[0], pos};
            }
        };
        var result=KAIMultimodalPrefillRuntime.prefill(plan,aware);
        ok(result.evaluatedTokens()==7 && result.finalHidden()[1]==6,"opt-in positional dispatch with 7 tokens");
        var mismatch=new KAIMultimodalPrefillRuntime.Kernel(){
            public boolean acceptsModel(String id){return true;}
            public boolean supportsMultiaxisPositions(){return true;}
            public boolean acceptsProjector(String model,String projector){return false;}
            public void abortPartialSequence() { }
            public float[] embedText(int token){return new float[]{token,0};}
            public float[] evaluate(float[] embedding,int pos,KAIMultimodalInputPlan.Position axes){
                invoked.incrementAndGet();return embedding;}
        };
        fails("MEDIA_PROJECTOR_NOT_BOUND",()->KAIMultimodalPrefillRuntime.prefill(plan,mismatch));
        ok(invoked.get()==0,"mismatched projector rejected before execution");
        AtomicInteger aborted = new AtomicInteger();
        var faulty=new KAIMultimodalPrefillRuntime.Kernel(){
            public boolean acceptsModel(String id){return true;}
            public boolean supportsMultiaxisPositions(){return true;}
            public boolean acceptsProjector(String m,String p){return true;}
            public void abortPartialSequence(){aborted.incrementAndGet();}
            public float[] embedText(int token){return new float[]{token,0};}
            public float[] evaluate(float[] embedding,int pos,KAIMultimodalInputPlan.Position axes){
                if(pos==1) throw new IllegalStateException("SYNTHETIC_MEDIA_FAILURE");
                return embedding;
            }
        };
        fails("SYNTHETIC_MEDIA_FAILURE",()->KAIMultimodalPrefillRuntime.prefill(plan,faulty));
        ok(aborted.get()==1,"partially mutated prefill invalidates state");
        System.out.println("KAI_MULTIMODAL_PLAN PASS checks="+passed+" synthetic embeddings only");
    }
}
