package cl.mc3d.kai.llama;

/**
 * v6.54.55 standard-text BatchN RoPE geometry; independent of CUDA/FFM.
 * The four equal physical positions intentionally make IM-RoPE's table
 * generator equivalent to ordinary RoPE frequencies. The GPU kernel still
 * receives the actual model's normal/NeoX pairing flag.
 */
public final class KAICudaTextBatchRopePlan {
    private KAICudaTextBatchRopePlan() { }

    public static boolean eligible(int batch, int headDim, int ropeDims, float freqBase) {
        int minimum = Math.min(128, Math.max(8,
                Integer.getInteger("kai.cuda.prefill.textGqa.batch.minTokens", 32)));
        return batch >= minimum && headDim > 0 && ropeDims > 0
                && (ropeDims & 1) == 0 && ropeDims <= headDim
                && Float.isFinite(freqBase) && freqBase > 0f;
    }

    public static int[][] positions(int start, int batch) {
        if (start < 0 || batch < 1) throw new IllegalArgumentException("invalid text prefill bounds");
        int[][] positions = new int[batch][4];
        Math.addExact(start, batch);
        for (int t = 0; t < batch; t++)
            java.util.Arrays.fill(positions[t], start + t);
        return positions;
    }

    public static int[] sections(int ropeDims) {
        if (ropeDims <= 0 || (ropeDims & 1) != 0)
            throw new IllegalArgumentException("invalid standard RoPE dimensions");
        return new int[] {ropeDims/2, 0, 0, 0};
    }

    /** F32 CPU oracle for both pair layouts; only used by numerical gates. */
    public static void rotate(float[] values, int heads, int headDim,
            int ropeDims, int position, float freqBase, boolean neox) {
        if (values == null || heads <= 0 || values.length != Math.multiplyExact(heads, headDim)
                || ropeDims <= 0 || ropeDims > headDim || (ropeDims & 1) != 0 || position < 0
                || !Float.isFinite(freqBase) || freqBase <= 0)
            throw new IllegalArgumentException("invalid text RoPE input");
        int half=ropeDims/2;
        for(int h=0;h<heads;h++){
            int base=h*headDim;
            for(int p=0;p<half;p++){
                int a=base+(neox?p:2*p),b=base+(neox?half+p:2*p+1);
                double angle=position*Math.pow((double)freqBase,-2.0d*p/ropeDims);
                double c=Math.cos(angle),sn=Math.sin(angle);
                float x=values[a],y=values[b];
                values[a]=(float)(x*c-y*sn);
                values[b]=(float)(x*sn+y*c);
            }
        }
    }
}
