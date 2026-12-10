package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaFp16KvExperimental;

/**
 * Independent GPU FP16 head-major KV cache, intentionally NOT registered in
 * KAICudaAttentionGqaRuntime. The legacy production F32 state remains intact.
 * A future promotion gate must validate an entire prefill + decode sequence.
 */
public final class KAICudaFp16KvCacheExperimental implements AutoCloseable {
    private final PhoenixCudaF32Primitives cuda;
    private final PhoenixCudaFp16KvExperimental half;
    private final int kvHeads,headDim;
    private PhoenixCudaF32Primitives.Buffer keys,values;
    private int capacity,used;
    private boolean closed;

    public KAICudaFp16KvCacheExperimental(PhoenixCudaF32Primitives cuda,
            PhoenixCudaFp16KvExperimental half,int capacity,int kvHeads,int headDim){
        if(cuda==null||half==null||capacity<=0||kvHeads<=0||headDim<=0)
            throw new IllegalArgumentException("FP16 KV cache geometry");
        this.cuda=cuda;this.half=half;this.capacity=capacity;
        this.kvHeads=kvHeads;this.headDim=headDim;
        PhoenixCudaF32Primitives.Buffer k=null,v=null;
        try{
            k=half.allocateKvHalf(kvHeads,capacity,headDim);
            v=half.allocateKvHalf(kvHeads,capacity,headDim);
            this.keys=k;this.values=v;
        }catch(Throwable failure){if(k!=null)k.close();if(v!=null)v.close();throw failure;}
    }
    public int capacity(){return capacity;}
    public int usedPositions(){return used;}
    public long deviceBytes(){return keys.byteSize()+values.byteSize();}
    public PhoenixCudaF32Primitives.Buffer keys(){ensureOpen();return keys;}
    public PhoenixCudaF32Primitives.Buffer values(){ensureOpen();return values;}

    public void append(PhoenixCudaF32Primitives.Buffer keyBatch,PhoenixCudaF32Primitives.Buffer valueBatch,
            int start,int count){
        ensureOpen();
        if(start!=used||count<=0)throw new IllegalArgumentException("non-contiguous FP16 KV append");
        int required=Math.addExact(start,count);
        if(required>capacity)grow(required);
        half.appendBatch(keyBatch,valueBatch,keys,values,start,count,capacity,kvHeads,headDim);
        used=required;
    }
    /** Preserve each KV head and past position while changing the head-major stride. */
    public void grow(int needed){
        ensureOpen();
        if(needed<=capacity)return;
        int next=KAICudaPrefillKvCapacity.choose(needed,capacity,true);
        if(next<needed)throw new IllegalStateException("new capacity below required");
        PhoenixCudaF32Primitives.Buffer newK=null,newV=null;
        try{
            newK=half.allocateKvHalf(kvHeads,next,headDim);
            newV=half.allocateKvHalf(kvHeads,next,headDim);
            long perHead=(long)used*headDim*Short.BYTES;
            for(int h=0;h<kvHeads;h++){
                long oldOffset=(long)h*capacity*headDim*Short.BYTES;
                long newOffset=(long)h*next*headDim*Short.BYTES;
                cuda.copyDeviceToDeviceAsyncBytes(keys,oldOffset,newK,newOffset,perHead);
                cuda.copyDeviceToDeviceAsyncBytes(values,oldOffset,newV,newOffset,perHead);
            }
            // Release old pointers only after pending asynchronous D2D work.
            cuda.synchronize();
            keys.close();values.close();keys=newK;values=newV;
            capacity=next;
        }catch(Throwable failure){
            cuda.synchronize();
            if(newK!=null)newK.close();if(newV!=null)newV.close();
            throw failure;
        }
    }
    private void ensureOpen(){if(closed)throw new IllegalStateException("FP16 KV cache closed");}
    @Override public void close(){
        if(closed)return;
        closed=true;
        cuda.synchronize();
        keys.close();values.close();
    }
}
