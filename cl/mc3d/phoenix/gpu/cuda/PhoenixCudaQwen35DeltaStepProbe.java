package cl.mc3d.phoenix.gpu.cuda;

import cl.mc3d.kai.llama.KAIQwen35GatedDeltaCore;
import java.util.Random;

/**
 * Opt-in numerical GPU/CPU experiment. Requires Java 25 and NVIDIA CUDA Driver;
 * independent from production model loading or any KAI certification switch.
 */
public final class PhoenixCudaQwen35DeltaStepProbe {
    public static void main(String[] args) {
        int keyHeads=2, valueHeads=4, keyDim=5, valueDim=7;
        Random random=new Random(0x350035L);
        KAIQwen35GatedDeltaCore cpu=new KAIQwen35GatedDeltaCore(keyHeads,valueHeads,keyDim,valueDim);
        double maxAbs=0d,maxRel=0d;
        try(PhoenixCudaF32MatVec matvec=PhoenixCudaF32MatVec.open();
                PhoenixCudaQwen35DeltaStep cuda=PhoenixCudaQwen35DeltaStep.open(
                        matvec,keyHeads,valueHeads,keyDim,valueDim)) {
            for(int token=0;token<80;token++) {
                float[] q=values(random,keyHeads*keyDim);
                float[] k=values(random,keyHeads*keyDim);
                float[] v=values(random,valueHeads*valueDim);
                float[] g=new float[valueHeads],b=new float[valueHeads];
                for(int h=0;h<valueHeads;h++) {
                    g[h]=-0.01f-random.nextFloat();
                    b[h]=random.nextFloat();
                }
                float[] expected=cpu.step(q,k,v,g,b);
                float[] actual=cuda.step(q,k,v,g,b);
                for(int d=0;d<actual.length;d++) {
                    double difference=Math.abs(expected[d]-actual[d]);
                    maxAbs=Math.max(maxAbs,difference);
                    maxRel=Math.max(maxRel,difference/Math.max(1e-5,Math.abs(expected[d])));
                }
            }
            float[] stateCpu=cpu.copyState(),stateGpu=cuda.copyState();
            double stateAbs=0d;
            for(int i=0;i<stateCpu.length;i++)
                stateAbs=Math.max(stateAbs,Math.abs(stateCpu[i]-stateGpu[i]));
            if(cuda.tokensProcessed()!=80 || maxAbs>1e-3 || stateAbs>1e-3)
                throw new AssertionError("QWEN35_CUDA_DELTA_MISMATCH maxAbs="+maxAbs
                        +" stateAbs="+stateAbs);
            System.out.printf("QWEN35_CUDA_DELTA_PROBE PASS tokens=80 maxAbs=%.8g "
                    +"maxRel=%.8g stateAbs=%.8g (NOT a full Qwen3.5 decoder)%n",
                    maxAbs,maxRel,stateAbs);
        } catch(Throwable error) {
            System.err.println("QWEN35_CUDA_DELTA_PROBE FAIL/UNAVAILABLE: "+error);
            error.printStackTrace();
            System.exit(2);
        }
    }
    private static float[] values(Random rnd,int size){
        float[] result=new float[size];
        for(int i=0;i<size;i++)result[i]=rnd.nextFloat()*2-1;
        return result;
    }
    private PhoenixCudaQwen35DeltaStepProbe() { }
}
