package cl.mc3d.kai.llama;

import java.util.Random;

/** Standalone Java 21+ deterministic reference tests. No GGUF or CUDA needed. */
public final class KAIQwen35GatedDeltaCoreSelfTest {
    public static void main(String[] args) {
        testRecurrence();
        testConv();
        testGuards();
        System.out.println("QWEN35_GATED_DELTA_CORE PASS (CPU mathematical core only; NOT full decoder)");
    }
    static void close(float a, float b) {
        if (Math.abs(a-b) > 1e-5f*Math.max(1f,Math.abs(b)))
            throw new AssertionError(a + " != " + b);
    }
    private static void testRecurrence() {
        Random rnd = new Random(3509);
        int kh=2, vh=4, kd=5, vd=3;
        var core = new KAIQwen35GatedDeltaCore(kh,vh,kd,vd);
        double[][][] ref = new double[vh][kd][vd];
        for (int t=0; t<60; t++) {
            float[] q = random(rnd, kh*kd), k=random(rnd,kh*kd), v=random(rnd,vh*vd);
            float[] logDecay=new float[vh], beta=new float[vh];
            for (int h=0; h<vh; h++) { logDecay[h]=-.03f-rnd.nextFloat(); beta[h]=rnd.nextFloat(); }
            float[] out=core.step(q,k,v,logDecay,beta);
            for (int h=0;h<vh;h++) {
                int hk=h/(vh/kh);
                double qs=1e-6,ks=1e-6;
                for(int d=0;d<kd;d++) {qs+=q[hk*kd+d]*q[hk*kd+d];ks+=k[hk*kd+d]*k[hk*kd+d];}
                qs=1/Math.sqrt(qs*kd); ks=1/Math.sqrt(ks);
                for(int d=0;d<vd;d++) {
                    double prediction=0;
                    for(int j=0;j<kd;j++) {ref[h][j][d]*=Math.exp(logDecay[h]);prediction+=ref[h][j][d]*k[hk*kd+j]*ks;}
                    double correction=(v[h*vd+d]-prediction)*beta[h];
                    double expected=0;
                    for(int j=0;j<kd;j++) {ref[h][j][d]+=k[hk*kd+j]*ks*correction;expected+=ref[h][j][d]*q[hk*kd+j]*qs;}
                    close(out[h*vd+d],(float)expected);
                }
            }
        }
        if(core.tokensProcessed()!=60)throw new AssertionError();
        core.reset();
        if(core.tokensProcessed()!=0)throw new AssertionError();
        for (float v : core.copyState()) close(v,0);
    }
    private static void testConv() {
        int channels=3, k=4;
        float[] w=new float[channels*k];
        for(int i=0;i<w.length;i++) w[i]=(i%k+1)*0.1f;
        var c=new KAIQwen35GatedDeltaCore.CausalConvolution(channels,k,w,null);
        float[][] sequence = new float[20][channels];
        for(int t=0;t<20;t++) {
            for(int j=0;j<channels;j++)sequence[t][j]=t+j;
            float[] got=c.step(sequence[t]);
            for(int j=0;j<channels;j++) {
                double sum=0;
                for(int tap=0;tap<k;tap++) {
                    int ix=t-(k-1-tap);
                    if(ix>=0)sum+=sequence[ix][j]*w[j*k+tap];
                }
                close(got[j],(float)sum);
            }
        }
        c.reset();
        if(c.tokensProcessed()!=0)throw new AssertionError();
    }
    private static void testGuards() {
        try { new KAIQwen35GatedDeltaCore(3,4,8,8); throw new AssertionError(); }
        catch(IllegalArgumentException expected) { /* good */ }
        try { new KAIQwen35GatedDeltaCore(1,1,2,2).step(new float[2],new float[2],new float[2],new float[]{1},new float[]{.5f});throw new AssertionError();}
        catch(IllegalArgumentException expected) { /* good */ }
    }
    private static float[] random(Random rnd,int length) {
        float[] out=new float[length];
        for(int i=0;i<length;i++)out[i]=rnd.nextFloat()*2-1;
        return out;
    }
}
