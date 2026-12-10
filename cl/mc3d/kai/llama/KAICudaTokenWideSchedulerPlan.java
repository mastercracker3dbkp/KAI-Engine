package cl.mc3d.kai.llama;

import java.util.Arrays;

/** V6.32.0 immutable planning surface for the eventual one-token GPU schedule. */
public final class KAICudaTokenWideSchedulerPlan {
    public record LayerPlan(int layer, int qHeads, int kvHeads, int headDim, int embedding, int ffnRows) { }
    private final LayerPlan[] layers;
    private KAICudaTokenWideSchedulerPlan(LayerPlan[] layers){this.layers=layers;}
    public static KAICudaTokenWideSchedulerPlan from(KAILlamaDecoderWeights w){
        LayerPlan[] p=new LayerPlan[w.layerCount()];
        for(int i=0;i<p.length;i++){
            KAILlamaTransformerBlockWeights b=w.layer(i);
            p[i]=new LayerPlan(i,b.headCount(),b.kvHeadCount(),b.headDim(),w.embeddingSize(),b.ffnGate().rows());
        }
        return new KAICudaTokenWideSchedulerPlan(p);
    }
    public int layerCount(){return layers.length;}
    public LayerPlan layer(int i){return layers[i];}
    public int[] fenceCandidates(){return KAICudaExecutionPolicy.fenceAutotuneCandidates();}
    public String authority(){return "PLAN_READY_NOT_PRODUCTION_SCHEDULER_V6.32.0";}
    @Override public String toString(){return "layers="+layers.length+",fences="+Arrays.toString(fenceCandidates());}
}
