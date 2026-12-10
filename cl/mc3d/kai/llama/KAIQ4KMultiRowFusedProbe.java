package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/** V6.32.0 certification for 2-row/4-row fused Q4_K FMA2 MATVEC decode. */
public final class KAIQ4KMultiRowFusedProbe {

    public Result certify() {
        final int rows = 52;
        final int cols = 1024;
        ByteBuffer packed = makeQ4(rows, cols, 0x62020L);
        float[] vector = vector(cols);
        float[] baseline = new float[rows];
        float[] fused2 = new float[rows];
        float[] fused4 = new float[rows];
        for (int row = 0; row < rows; row++) {
            baseline[row] = KAIQ4_KCodec.dotRowDecodeFma2(packed, row, cols, vector);
        }
        KAIQ4_KCodec.DecodeMode original = KAIQ4_KCodec.activeDecodeMode();
        try {
            KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.FUSED2);
            KAIQ4_KCodec.dotRowsDecodeFused(packed, 0, rows, cols, vector, fused2);
            KAIQ4_KCodec.setBenchmarkDecodeMode(KAIQ4_KCodec.DecodeMode.FUSED4);
            KAIQ4_KCodec.dotRowsDecodeFused(packed, 0, rows, cols, vector, fused4);
        } finally {
            KAIQ4_KCodec.setBenchmarkDecodeMode(original);
        }

        double max2 = 0.0, max4 = 0.0;
        boolean exact2 = true, exact4 = true;
        for (int i = 0; i < rows; i++) {
            max2 = Math.max(max2, Math.abs((double) fused2[i] - baseline[i]));
            max4 = Math.max(max4, Math.abs((double) fused4[i] - baseline[i]));
            exact2 &= Float.floatToIntBits(fused2[i]) == Float.floatToIntBits(baseline[i]);
            exact4 &= Float.floatToIntBits(fused4[i]) == Float.floatToIntBits(baseline[i]);
        }

        String f2 = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED2);
        String f4 = KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FUSED4);
        boolean roundTrip = f2.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(f2))
                && f4.equals(KAICpuThreadAutotuner.q4ModeNameRoundTripForProbe(f4));
        String tieWinner = KAICpuThreadAutotuner.q4FusedCandidateForProbe(100.0, 98.5, 99.0, 0.03);
        String clear2 = KAICpuThreadAutotuner.q4FusedCandidateForProbe(100.0, 94.0, 101.0, 0.03);
        String clear4 = KAICpuThreadAutotuner.q4FusedCandidateForProbe(100.0, 98.0, 93.0, 0.03);
        boolean tie = KAICpuThreadAutotuner.q4FusedNearTieForProbe(100.0, 98.5, 99.0, 0.03);
        boolean policy = tie
                && KAIQ4_KCodec.modeName(KAIQ4_KCodec.DecodeMode.FMA2).equals(tieWinner)
                && f2.equals(clear2) && f4.equals(clear4);

        final int benchRows = 192, benchCols = 3584;
        ByteBuffer bench = makeQ4(benchRows, benchCols, 0x420L);
        float[] bx = vector(benchCols);
        float[] out = new float[benchRows];
        for (int warm = 0; warm < 8; warm++) {
            timeSingle(bench, benchRows, benchCols, bx, out);
            timeFused(bench, benchRows, benchCols, bx, out, KAIQ4_KCodec.DecodeMode.FUSED2);
            timeFused(bench, benchRows, benchCols, bx, out, KAIQ4_KCodec.DecodeMode.FUSED4);
        }
        long[] single = new long[5], two = new long[5], four = new long[5];
        for (int i = 0; i < 5; i++) {
            int rot = i % 3;
            for (int step = 0; step < 3; step++) {
                int which = (step + rot) % 3;
                if (which == 0) single[i] = timeSingle(bench, benchRows, benchCols, bx, out);
                else if (which == 1) two[i] = timeFused(bench, benchRows, benchCols, bx, out, KAIQ4_KCodec.DecodeMode.FUSED2);
                else four[i] = timeFused(bench, benchRows, benchCols, bx, out, KAIQ4_KCodec.DecodeMode.FUSED4);
            }
        }
        long s = median(single), t = median(two), f = median(four);
        boolean certified = max2 <= 1.0e-3 && max4 <= 1.0e-3 && roundTrip && policy;
        String detail = String.format(Locale.ROOT,
                "max2=%.9g max4=%.9g exact2=%s exact4=%s roundTrip=%s policy=%s "
                + "synthetic=%.3f/%.3f/%.3fms speedup2=%.3fx speedup4=%.3fx",
                max2, max4, exact2, exact4, roundTrip, policy,
                s/1e6, t/1e6, f/1e6, t>0?(double)s/t:0.0, f>0?(double)s/f:0.0);
        return new Result(certified, max2, max4, exact2, exact4, roundTrip, policy,
                tieWinner, clear2, clear4, s, t, f, detail);
    }

    private static long timeSingle(ByteBuffer p, int rows, int cols, float[] x, float[] out) {
        long st=System.nanoTime();
        for(int r=0;r<rows;r++) out[r]=KAIQ4_KCodec.dotRowDecodeFma2(p,r,cols,x);
        return System.nanoTime()-st;
    }
    private static long timeFused(ByteBuffer p,int rows,int cols,float[] x,float[] out,KAIQ4_KCodec.DecodeMode mode){
        KAIQ4_KCodec.DecodeMode original=KAIQ4_KCodec.activeDecodeMode();
        long st;
        try { KAIQ4_KCodec.setBenchmarkDecodeMode(mode); st=System.nanoTime();
            KAIQ4_KCodec.dotRowsDecodeFused(p,0,rows,cols,x,out); return System.nanoTime()-st;
        } finally { KAIQ4_KCodec.setBenchmarkDecodeMode(original); }
    }
    private static long median(long[] a){ long[] c=a.clone(); Arrays.sort(c); return c[c.length>>>1]; }
    private static float[] vector(int cols){ float[] x=new float[cols]; for(int i=0;i<cols;i++) x[i]=(float)(Math.sin(i*.013)*.79+Math.cos(i*.0041)*.17); return x; }
    private static ByteBuffer makeQ4(int rows,int cols,long seed){
        int rb=Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        ByteBuffer b=ByteBuffer.allocate(rows*rb).order(ByteOrder.LITTLE_ENDIAN); Random r=new Random(seed);
        for(int row=0;row<rows;row++){ int base=row*rb; for(int blk=0;blk<cols/KAIQ4_KCodec.BLOCK_ELEMENTS;blk++){
            int off=base+blk*KAIQ4_KCodec.BLOCK_BYTES;
            b.putShort(off,Float.floatToFloat16(.0025f+r.nextFloat()*.03f));
            b.putShort(off+2,Float.floatToFloat16(.0025f+r.nextFloat()*.03f));
            for(int i=0;i<12;i++) b.put(off+4+i,(byte)r.nextInt(256));
            for(int i=0;i<128;i++) b.put(off+16+i,(byte)r.nextInt(256));
        }} return b;
    }

    public record Result(boolean certified,double fused2MaxAbs,double fused4MaxAbs,
            boolean fused2BitExact,boolean fused4BitExact,boolean profileRoundTrip,
            boolean nearTiePolicy,String nearTieWinner,String clearFused2Winner,
            String clearFused4Winner,long singleNanos,long fused2Nanos,long fused4Nanos,String detail){
        public double singleMillis(){return singleNanos/1e6;} public double fused2Millis(){return fused2Nanos/1e6;} public double fused4Millis(){return fused4Nanos/1e6;}
        public double fused2Speedup(){return fused2Nanos>0?(double)singleNanos/fused2Nanos:0;} public double fused4Speedup(){return fused4Nanos>0?(double)singleNanos/fused4Nanos:0;}
    }
}
