package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.reflect.Proxy;
import java.nio.ByteOrder;
import java.util.Map;

/** Standalone MoE CPU numerical and Q4_K/Q6_K expert layout regression. */
public final class KAIMoEExecutionSelfTest {
    private KAIMoEExecutionSelfTest() { }
    public static void main(String[] args) {
        System.setProperty("kai.moe.cuda.experts.enabled", "false");
        KAIMoEConfig cfg = KAIMoEConfig.fromMetadata("llama", Map.of(
                "llama.expert_count", 3, "llama.expert_used_count", 2,
                "llama.expert_feed_forward_length", 4), 1, 4);
        float[] routing = new float[] {0.9f, 0, 0, 0, -0.5f, 0, 0, 0, 0.4f, 0, 0, 0};
        KAILlamaWeightMatrix routerWeights = KAILlamaWeightMatrix.f32("router",3,4,routing);
        KAIExpertTensorView gate = tensor("gate",3,4,4,(expert,row,col)->row==col ? 0.7f+0.1f*expert : 0);
        KAIExpertTensorView up = tensor("up",3,4,4,(expert,row,col)->row==col ? 1f+expert : 0);
        KAIExpertTensorView down = tensor("down",3,4,4,(expert,row,col)->row==col ? 1f : 0);
        KAIMoEWeights weights = new KAIMoEWeights(0,cfg,routerWeights,gate,up,down);
        PhoenixGpuCompute gpu = (PhoenixGpuCompute) Proxy.newProxyInstance(
                PhoenixGpuCompute.class.getClassLoader(), new Class[]{PhoenixGpuCompute.class},
                (proxy,method,params)-> { throw new UnsupportedOperationException(method.getName()); });
        KAITensorExecutionRouter router = new KAITensorExecutionRouter(gpu);
        float[] first = {1f,.5f,-.25f,1f};
        float[] second = {.2f,1f,0f,-.5f};
        float[][] inputs = {first,second,first};
        float[][] batched = KAIMoEExecutor.executeBatch(router,weights,inputs);
        for (int t = 0; t < inputs.length; t++) {
            float[] actual = KAIMoEExecutor.execute(router,weights,inputs[t]);
            for (int i = 0; i < actual.length; i++) close(actual[i], batched[t][i],1e-6f);
            check(Float.isFinite(actual[0]),"finite output");
        }
        float[] single = KAIMoEExecutor.execute(router,weights,first);
        KAIMoERouter.Selection selection = KAIMoERouter.select(new float[]{.9f,-.5f,.4f},2);
        for (int i = 0; i < 4; i++) {
            double ref = 0;
            for (int e = 0; e < 2; e++) {
                int id = selection.expertIds()[e];
                double g = first[i] * (.7 + .1 * id);
                double u = first[i] * (1+id);
                ref += selection.weights()[e] * (g / (1+Math.exp(-g)) * u);
            }
            close(single[i],(float)ref,1e-6f);
        }
        // Test packed, per-expert MMAP slices by calling exactly the MoE projection.
        for (KAITensorType type : new KAITensorType[]{KAITensorType.Q4_K,KAITensorType.Q6_K}) {
            int cols=256,rows=2,experts=3;
            long plane=type.byteSize((long)cols*rows);
            KAITensor descriptor=new KAIGGUFTensor("moe."+type,type,
                    new long[]{cols,rows,experts},plane*experts,0,0,KAITensorLocation.MMAP);
            KAIExpertTensorView view=new KAIExpertTensorView(descriptor,MemorySegment.ofArray(new byte[(int)(plane*experts)]));
            KAILlamaWeightMatrix matrix=KAILlamaWeightMatrix.fromExpertView(view,1);
            float[] result=new float[rows];
            matrix.moeMatVecInto(router,new float[cols],result);
            check(result[0]==0 && result[1]==0,"zero quantized "+type);
            check(matrix.packedSegmentForCuda().byteSize()==plane,"zero-copy "+type);
        }
        check(weights.gate(1)==weights.gate(1),"lazy matrix is cached");
        System.out.println("PASS MoE V6.54.12-15 CPU token/batch routing, SwiGLU and Q4_K/Q6_K expert views");
    }
    private interface WeightFn { float value(int e,int row,int col); }
    private static KAIExpertTensorView tensor(String name,int experts,int cols,int rows,WeightFn weight) {
        long count=(long)experts*rows*cols;
        byte[] bytes=new byte[(int)(count*4)];
        MemorySegment mem=MemorySegment.ofArray(bytes);
        var f32=ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
        for(int e=0;e<experts;e++) for(int row=0;row<rows;row++) for(int col=0;col<cols;col++)
            mem.set(f32,((long)e*rows*cols+row*cols+col)*4,weight.value(e,row,col));
        KAITensor desc=new KAIGGUFTensor(name,KAITensorType.F32,new long[]{cols,rows,experts},bytes.length,0,0,KAITensorLocation.MMAP);
        return new KAIExpertTensorView(desc,mem);
    }
    private static void check(boolean ok,String reason){if(!ok)throw new AssertionError(reason);}
    private static void close(float a,float b,float tol){if(!Float.isFinite(a)||Math.abs(a-b)>tol)
        throw new AssertionError("value "+a+" expected "+b);}
}
