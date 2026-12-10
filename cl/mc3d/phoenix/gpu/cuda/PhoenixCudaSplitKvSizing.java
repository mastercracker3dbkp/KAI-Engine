package cl.mc3d.phoenix.gpu.cuda;

/** Pure Java sizing and validity policy shared by CUDA and portable tests. */
public final class PhoenixCudaSplitKvSizing {
    private PhoenixCudaSplitKvSizing() { }

    public static int scratchFloats(int qHeads,int splits) {
        if(qHeads<=0 || splits<2 || splits>16)throw new IllegalArgumentException("Split-KV scratch geometry");
        return Math.multiplyExact(Math.multiplyExact(qHeads,splits),130);
    }

    /** Decode split is intended only for long enough prefixes. */
    public static boolean eligibleDecode(int start,int batch,int capacity,int qHeads,int kvHeads,int dim,int splits){
        return batch==1 && start>=1023 && start<capacity && qHeads>0 && kvHeads>0
                && qHeads%kvHeads==0 && dim==128 && splits>=2 && splits<=16
                && (long)(start+1)>=(long)splits*splits;
    }
}
