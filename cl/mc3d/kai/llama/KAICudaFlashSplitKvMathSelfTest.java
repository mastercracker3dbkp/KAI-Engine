package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaSplitKvSizing;
import java.util.Locale;

/** Pure CPU numerical reference for the Split-KV PTX partial/merge formulas. */
public final class KAICudaFlashSplitKvMathSelfTest {
    private KAICudaFlashSplitKvMathSelfTest() { }

    public static void main(String[] args) {
        int passed=0;
        for(int[] shape:new int[][]{
                {511,640,8,2},{512,640,8,2},{1023,1152,32,8},
                {1535,2048,32,8},{2047,2304,32,8}}) {
            int start=shape[0], capacity=shape[1], qh=shape[2], kh=shape[3];
            int dim=128, total=start+1;
            float[] k=new float[total*kh*dim], v=new float[k.length], q=new float[qh*dim];
            for(int i=0;i<k.length;i++){
                k[i]=(float)Math.sin((i+7)*.023)*.23f;
                v[i]=(float)Math.cos((i+13)*.017)*.19f;
            }
            for(int i=0;i<q.length;i++)q[i]=(float)Math.sin((i+11)*.041)*.21f;
            short[] hk=new short[capacity*kh*dim],hv=new short[hk.length];
            KAICudaAttentionReference.append(hk,hv,k,v,0,total,capacity,kh,dim);
            float[] expected=KAICudaAttentionReference.attentionFp16Online(q,hk,hv,start,1,capacity,qh,kh,dim);
            for(int splits:new int[]{2,4,8,16}) {
                float[] got=splitReference(q,hk,hv,start,capacity,qh,kh,dim,splits);
                double err=0;
                for(int i=0;i<expected.length;i++) {
                    if(!Float.isFinite(got[i]))throw new AssertionError("NaN at " + i);
                    err=Math.max(err,Math.abs(expected[i]-got[i]));
                }
                if(err>0.003)throw new AssertionError("split parity start="+start+" splits="+splits+" error="+err);
                if(PhoenixCudaSplitKvSizing.scratchFloats(qh,splits)!=qh*splits*130)
                    throw new AssertionError("scratch count");
                System.out.printf(Locale.ROOT,"[KAI-FLASH-SPLIT-CPU] PASS start=%d qh=%d kvh=%d parts=%d maxAbs=%.8g%n",start,qh,kh,splits,err);
                passed++;
            }
        }
        if(!PhoenixCudaSplitKvSizing.eligibleDecode(1023,1,1152,32,8,128,8))
            throw new AssertionError("split decode threshold");
        passed++;
        for(int[] bad:new int[][]{{1022,1,1152,32,8,128,8},
                {1023,2,1152,32,8,128,8},{1152,1,1152,32,8,128,8},
                {1023,1,1152,30,8,128,8},{1023,1,1152,32,8,64,8}}){
            if(PhoenixCudaSplitKvSizing.eligibleDecode(bad[0],bad[1],bad[2],bad[3],bad[4],bad[5],bad[6]))
                throw new AssertionError("unsafe decode geometry accepted");
            passed++;
        }
        for(int[] invalid:new int[][]{{0,4},{32,1},{32,17}}){
            try {PhoenixCudaSplitKvSizing.scratchFloats(invalid[0],invalid[1]);throw new AssertionError("invalid accepted");}
            catch(IllegalArgumentException expected) {passed++;}
        }
        try{PhoenixCudaSplitKvSizing.scratchFloats(Integer.MAX_VALUE,16);throw new AssertionError("overflow");}
        catch(ArithmeticException expected){passed++;}
        System.out.println("KAICudaFlashSplitKvMathSelfTest PASS cases="+passed);
    }

    private static float[] splitReference(float[] q,short[] hk,short[] hv,int position,int capacity,
            int qHeads,int kvHeads,int dim,int splits){
        int group=qHeads/kvHeads,chunk=(position+1+splits-1)/splits;
        float[] output=new float[qHeads*dim];
        for(int h=0;h<qHeads;h++){
            float[] localMax=new float[splits],localDen=new float[splits];
            double[][] numer=new double[splits][dim];
            for(int part=0;part<splits;part++){
                int from=part*chunk,to=Math.min(position+1,from+chunk);
                if(from>=to)throw new AssertionError("empty partition");
                double max= -Double.MAX_VALUE,den=0;
                double[] acc=numer[part];
                for(int t=from;t<to;t++){
                    double dot=0;
                    int qBase=h*dim, kvBase=((h/group)*capacity+t)*dim;
                    for(int d=0;d<dim;d++)dot+=(double)q[qBase+d]*Float.float16ToFloat(hk[kvBase+d]);
                    double logit=dot/Math.sqrt(dim);
                    double m=Math.max(max,logit);
                    double old=Math.exp(max-m), now=Math.exp(logit-m);
                    den=den*old+now;
                    for(int d=0;d<dim;d++)acc[d]=acc[d]*old+now*Float.float16ToFloat(hv[kvBase+d]);
                    max=m;
                }
                localMax[part]=(float)max;localDen[part]=(float)den;
            }
            double max= -Double.MAX_VALUE,den=0;
            for(float x:localMax)max=Math.max(max,x);
            double[] acc=new double[dim];
            for(int part=0;part<splits;part++){
                double weight=Math.exp(localMax[part]-max);
                den+=localDen[part]*weight;
                for(int d=0;d<dim;d++)acc[d]+=numer[part][d]*weight;
            }
            for(int d=0;d<dim;d++)output[h*dim+d]=(float)(acc[d]/den);
        }
        return output;
    }
}
