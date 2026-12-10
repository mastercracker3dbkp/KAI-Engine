package cl.mc3d.kai.llama;

/**
 * CPU-only check of the warp-lane/head-major indexing, causal mask and
 * online softmax equations used by kai_f16_flash_gqa_warp. It is NOT a PTX/JIT
 * or actual CUDA-performance certification.
 */
public final class KAICudaFlashWarpMathSelfTest {
    private KAICudaFlashWarpMathSelfTest() { }

    public static void main(String[] args) {
        int tests = 0;
        for (int[] geometry : new int[][]{
                {0,1,16,8,2},{0,8,32,8,2},{17,1,32,32,8},
                {29,4,64,32,8},{71,1,96,32,8},{128,16,192,32,8},
                {255,1,320,8,8}}) {
            certify(geometry[0],geometry[1],geometry[2],geometry[3],geometry[4],false);
            tests++;
            certify(geometry[0],geometry[1],geometry[2],geometry[3],geometry[4],true);
            tests++;
        }
        System.out.println("KAICudaFlashWarpMathSelfTest PASS cases=" + tests);
    }

    private static void certify(int start,int batch,int capacity,int qh,int kvh,boolean largeLogits) {
        final int dim = 128, fill = start + batch;
        float magnitude = largeLogits ? 3.0f : 0.22f;
        float[] q = new float[batch*qh*dim],k = new float[fill*kvh*dim],v = new float[k.length];
        for (int i=0;i<q.length;i++) q[i] = (float)Math.sin((i+5)*0.037)*magnitude;
        for (int i=0;i<k.length;i++) {
            k[i] = (float)Math.cos((i+7)*0.041)*magnitude;
            v[i] = (float)Math.sin((i+3)*0.023)*0.43f;
        }
        short[] keys = new short[kvh*capacity*dim],values = new short[keys.length];
        KAICudaAttentionReference.append(keys,values,k,v,0,fill,capacity,kvh,dim);
        float[] expected = KAICudaAttentionReference.attentionFp16Online(q,keys,values,
                start,batch,capacity,qh,kvh,dim);
        float[] got = simulatedWarp(q,keys,values,start,batch,capacity,qh,kvh);
        double max = 0.0;
        for(int i=0;i<got.length;i++) {
            if (!Float.isFinite(got[i])) throw new AssertionError("nonfinite warp emulation " + i);
            max = Math.max(max,Math.abs((double)got[i]-expected[i]));
        }
        if (max > 0.003) throw new AssertionError("warp math mismatch="+max+" geometry="+start+"/"+batch+"/"+capacity);
    }

    private static float[] simulatedWarp(float[] q,short[] k,short[] v,int start,int batch,
            int capacity,int qh,int kvh) {
        final int dim=128;
        float[] out=new float[q.length];
        for (int row=0;row<batch*qh;row++) {
            int b=row/qh,head=row%qh,kh=head/(qh/kvh);
            float[] accum=new float[dim];
            float denom=0.0f,max=-Float.MAX_VALUE;
            for(int token=0;token<=start+b;token++) {
                int cacheBase=(kh*capacity+token)*dim,queryBase=row*dim;
                // 32 lanes, each lane computing a contiguous warp-strided
                // tile of four dot-product components.
                float[] lanePartial=new float[32];
                for(int lane=0;lane<32;lane++) {
                    float score=0;
                    for(int tile=0;tile<4;tile++) {
                        int d=lane+32*tile;
                        score=Math.fma(q[queryBase+d],Float.float16ToFloat(k[cacheBase+d]),score);
                    }
                    lanePartial[lane]=score;
                }
                for(int span=16;span>=1;span/=2) {
                    float[] shuffled=lanePartial.clone();
                    for(int lane=0;lane<32;lane++)
                        shuffled[lane]+=lanePartial[lane^span];
                    lanePartial=shuffled;
                }
                float logit=lanePartial[0]/(float)Math.sqrt(dim);
                float nextMax=Math.max(max,logit);
                float alpha=(float)Math.exp(max-nextMax);
                float beta=(float)Math.exp(logit-nextMax);
                denom=denom*alpha+beta;
                for(int d=0;d<dim;d++)
                    accum[d]=Math.fma(beta,Float.float16ToFloat(v[cacheBase+d]),accum[d]*alpha);
                max=nextMax;
            }
            for(int d=0;d<dim;d++) out[row*dim+d]=accum[d]/denom;
        }
        return out;
    }
}
