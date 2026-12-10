package cl.mc3d.kai.llama;

/** V6.32.0 planner for resident decode/checkpoint allocations and KV contexts. */
final class KAICudaVramPlanner {
    private KAICudaVramPlanner() { }
    static long tokenKvStagingBytes(int layers, int kvHeads, int headDim) {
        return Math.multiplyExact(Math.multiplyExact(Math.multiplyExact((long)layers, kvHeads), headDim), 2L * Float.BYTES);
    }
    static long tokenKvHostDoubleBufferBytes(int layers, int kvHeads, int headDim) {
        return Math.multiplyExact(tokenKvStagingBytes(layers, kvHeads, headDim), 2L);
    }
    static long kvContextBytes(int layers, int kvHeads, int headDim, int contextTokens) {
        return Math.multiplyExact(tokenKvStagingBytes(layers, kvHeads, headDim), (long)Math.max(0, contextTokens));
    }
    static long plannedBytes(long residentWeights, int layers, int kvHeads, int headDim, int contextTokens) {
        return Math.addExact(Math.max(0L,residentWeights), Math.addExact(kvContextBytes(layers,kvHeads,headDim,contextTokens),
                tokenKvHostDoubleBufferBytes(layers,kvHeads,headDim)));
    }
    static boolean admissionAllowed(long residentWeights, long configuredLimitBytes,
            int layers, int kvHeads, int headDim, int contextTokens) {
        if (configuredLimitBytes <= 0L) return true;
        long headroom=(long)(configuredLimitBytes*0.90d);
        return plannedBytes(residentWeights,layers,kvHeads,headDim,contextTokens) <= headroom;
    }
    static String admissionPolicy(){return "WEIGHTS_PLUS_KV_PLUS_CHECKPOINT_LE_90PCT_CONFIGURED_LIMIT_V6.32.0";}

    static String contextPlan(int layers, int kvHeads, int headDim) {
        int[] sizes = {1024, 2048, 4096, 8192, 16384};
        StringBuilder b = new StringBuilder();
        for (int i=0;i<sizes.length;i++) {
            if (i>0) b.append(',');
            b.append(sizes[i]).append(':').append(kvContextBytes(layers,kvHeads,headDim,sizes[i]));
        }
        return b.toString();
    }
}
