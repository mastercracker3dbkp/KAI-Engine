package cl.mc3d.kai.llama;

/**
 * CPU numerical oracle for the optional FP16 KV/Flash Attention experiment.
 * Not a production inference route; intended for repeatable numerical gates.
 * Layout: q=[batch][qHeads][dim], KV=[kvHeads][capacity][dim].
 */
public final class KAICudaAttentionReference {
    private KAICudaAttentionReference() {}

    static short[] pack(float[] values) {
        short[] h = new short[values.length];
        for(int i=0;i<values.length;i++)h[i] = Float.floatToFloat16(values[i]);
        return h;
    }
    static float[] unpack(short[] values) {
        float[] f = new float[values.length];
        for(int i=0;i<values.length;i++)f[i] = Float.float16ToFloat(values[i]);
        return f;
    }
    static void append(short[] keys,short[] values,float[] keyBatch,float[] valueBatch,
            int start,int batch,int capacity,int kvHeads,int dim) {
        checkGeometry(start,batch,capacity,kvHeads,dim);
        int size=Math.multiplyExact(Math.multiplyExact(kvHeads,capacity),dim);
        int batchSize=Math.multiplyExact(Math.multiplyExact(batch,kvHeads),dim);
        if(keys.length!=size||values.length!=size||keyBatch.length!=batchSize||valueBatch.length!=batchSize)
            throw new IllegalArgumentException("KV append shape");
        for(int b=0;b<batch;b++)for(int h=0;h<kvHeads;h++){
            int source=(b*kvHeads+h)*dim;
            int target=(h*capacity+start+b)*dim;
            for(int d=0;d<dim;d++){
                keys[target+d]=Float.floatToFloat16(keyBatch[source+d]);
                values[target+d]=Float.floatToFloat16(valueBatch[source+d]);
            }
        }
    }
    static float[] attentionF32(float[] query,float[] keys,float[] values,int start,int batch,
            int capacity,int qHeads,int kvHeads,int dim) {
        checkQuery(query,start,batch,capacity,qHeads,kvHeads,dim);
        int cacheLength=Math.multiplyExact(Math.multiplyExact(kvHeads,capacity),dim);
        if(keys.length!=cacheLength||values.length!=cacheLength)throw new IllegalArgumentException("F32 KV shape");
        float[] out=new float[Math.multiplyExact(Math.multiplyExact(batch,qHeads),dim)];
        double scale=1.0/Math.sqrt(dim);
        for(int b=0;b<batch;b++)for(int h=0;h<qHeads;h++){
            int kh=h/(qHeads/kvHeads),row=(b*qHeads+h)*dim,seq=start+b+1;
            double max=Double.NEGATIVE_INFINITY;
            double[] scores=new double[seq];
            for(int p=0;p<seq;p++){
                int kBase=(kh*capacity+p)*dim;
                double dot=0;
                for(int d=0;d<dim;d++)dot+=(double)query[row+d]*keys[kBase+d];
                scores[p]=dot*scale;
                max=Math.max(max,scores[p]);
            }
            double sum=0;for(int p=0;p<seq;p++)sum+=Math.exp(scores[p]-max);
            for(int d=0;d<dim;d++){
                double result=0;
                for(int p=0;p<seq;p++)result+=Math.exp(scores[p]-max)/sum*values[(kh*capacity+p)*dim+d];
                out[row+d]=(float)result;
            }
        }
        return out;
    }
    static float[] attentionFp16Online(float[] query,short[] keys,short[] values,int start,int batch,
            int capacity,int qHeads,int kvHeads,int dim) {
        checkQuery(query,start,batch,capacity,qHeads,kvHeads,dim);
        int cacheLength=Math.multiplyExact(Math.multiplyExact(kvHeads,capacity),dim);
        if(keys.length!=cacheLength||values.length!=cacheLength)throw new IllegalArgumentException("FP16 KV shape");
        float[] out=new float[Math.multiplyExact(Math.multiplyExact(batch,qHeads),dim)];
        double scale=1.0/Math.sqrt(dim);
        for(int b=0;b<batch;b++)for(int h=0;h<qHeads;h++){
            int kh=h/(qHeads/kvHeads),row=(b*qHeads+h)*dim,seq=start+b+1;
            double max=Double.NEGATIVE_INFINITY,sum=0;
            double[] acc=new double[dim];
            for(int p=0;p<seq;p++){
                int base=(kh*capacity+p)*dim;
                double dot=0;
                for(int d=0;d<dim;d++)dot+=(double)query[row+d]*Float.float16ToFloat(keys[base+d]);
                double score=dot*scale;
                double nextMax=Math.max(max,score);
                double alpha=max==Double.NEGATIVE_INFINITY?0:Math.exp(max-nextMax);
                double beta=Math.exp(score-nextMax);
                sum=sum*alpha+beta;
                for(int d=0;d<dim;d++)acc[d]=acc[d]*alpha+beta*Float.float16ToFloat(values[base+d]);
                max=nextMax;
            }
            for(int d=0;d<dim;d++)out[row+d]=(float)(acc[d]/sum);
        }
        return out;
    }
    private static void checkGeometry(int start,int batch,int capacity,int kvHeads,int dim) {
        if(start<0||batch<=0||capacity<start+batch||kvHeads<=0||dim<=0)throw new IllegalArgumentException("KV geometry");
    }
    private static void checkQuery(float[] q,int start,int batch,int capacity,int qHeads,int kvHeads,int dim) {
        checkGeometry(start,batch,capacity,kvHeads,dim);
        if(qHeads<=0||qHeads%kvHeads!=0||q.length!=Math.multiplyExact(Math.multiplyExact(batch,qHeads),dim))
            throw new IllegalArgumentException("GQA query geometry");
    }
}
