package cl.mc3d.kai.llama;

/**
 * v6.54.45: conservative experimental microbatch budget for the FP16 matrix
 * A/B probe. No production hooks (automatic selection is iteration 5).
 */
public final class KAICudaFp16BatchSizing {
    private KAICudaFp16BatchSizing(){}
    public static int choose(int remainingTokens,int qHeads,int capacity,long freeVramBytes,
            long workspaceBudgetBytes,int maxBatch){
        if(remainingTokens<=0||qHeads<=0||capacity<=0||maxBatch<=0)
            throw new IllegalArgumentException("FP16 microbatch geometry");
        long bytesPerRow=Math.multiplyExact((long)qHeads,capacity)*Float.BYTES*2L;
        long budget=Math.min(Math.max(0,freeVramBytes),Math.max(0,workspaceBudgetBytes));
        // The two separate QK and probability matrices both count in budget.
        long permitted=Math.max(1,budget/bytesPerRow);
        int ceiling=(int)Math.min(Math.min((long)maxBatch,remainingTokens),permitted);
        // Prefer a small power-of-two tile, never exceed memory headroom.
        return Math.max(1,Integer.highestOneBit(ceiling));
    }
    public static long workspaceBytes(int batch,int qHeads,int capacity){
        if(batch<=0||qHeads<=0||capacity<=0)throw new IllegalArgumentException("workspace geometry");
        return Math.multiplyExact(Math.multiplyExact((long)batch,qHeads),capacity)*Float.BYTES*2L;
    }
}
