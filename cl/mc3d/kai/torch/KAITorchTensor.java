package cl.mc3d.kai.torch;

import java.util.Arrays;

/** Immutable contiguous FP32 tensor materialized from a safe PyTorch checkpoint. */
public final class KAITorchTensor {
    private final String name;
    private final int[] shape;
    private final float[] data;

    public KAITorchTensor(String name, int[] shape, float[] data) {
        this.name = name == null ? "" : name;
        this.shape = shape == null ? new int[0] : shape.clone();
        this.data = data == null ? new float[0] : data;
        long n = 1;
        for (int d : this.shape) {
            if (d < 0) throw new IllegalArgumentException("negative dim");
            n = Math.multiplyExact(n, d);
        }
        if (n != this.data.length) throw new IllegalArgumentException("tensor " + this.name + " shape=" + Arrays.toString(this.shape) + " elements=" + n + " data=" + this.data.length);
    }
    public String name(){ return name; }
    public int rank(){ return shape.length; }
    public int dim(int i){ return shape[i]; }
    public int[] shape(){ return shape.clone(); }
    public int size(){ return data.length; }
    public float[] data(){ return data; }
    public float get(int i){ return data[i]; }
    @Override public String toString(){ return name + Arrays.toString(shape); }
}
