package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * V6.32.0 scalar correctness/failover codec for every pure GGML Q* format
 * declared by KAITensorType. Existing optimized Q4_K/Q5_K/Q6_K codecs remain
 * authoritative for their established CPU paths; this class fills the missing
 * classic/K-quant formats and provides a uniform reference for CUDA gates.
 */
final class KAIAllQCodec {
    // GGML kvalues_iq4nl from ggml-common.h; fixed format lookup table.
    private static final int[] IQ4_VALUES = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    private static final ValueLayout.OfByte B = ValueLayout.JAVA_BYTE;
    private static final ValueLayout.OfShort LE16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt LE32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private KAIAllQCodec() {}

    static boolean supports(KAITensorType t) {
        return switch (t) {
            case Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q8_1,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K,IQ4_NL,IQ4_XS -> true;
            default -> false;
        };
    }

    static int blockElements(KAITensorType t) {
        return switch (t) {
            case Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q8_1,IQ4_NL -> 32;
            case Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K,IQ4_XS -> 256;
            default -> throw new IllegalArgumentException("Not a pure Q* type: " + t);
        };
    }

    static int blockBytes(KAITensorType t) {
        return switch (t) {
            case Q4_0 -> 18; case Q4_1 -> 20; case Q5_0 -> 22; case Q5_1 -> 24;
            case Q8_0 -> 34; case Q8_1 -> 36; case Q2_K -> 84; case Q3_K -> 110;
            case Q4_K -> 144; case Q5_K -> 176; case Q6_K -> 210; case Q8_K -> 292;
            case IQ4_NL -> 18; case IQ4_XS -> 136;
            default -> throw new IllegalArgumentException("Not a pure Q* type: " + t);
        };
    }

    static long rowBytes(KAITensorType t, int cols) {
        int be = blockElements(t); if (cols <= 0 || cols % be != 0) throw new IllegalArgumentException(t+" cols alignment: "+cols);
        return (long)(cols/be) * blockBytes(t);
    }

    static void dotRows(KAITensorType t, MemorySegment src, int from, int to, int cols, float[] x, float[] y) {
        if (!supports(t) || src == null || x == null || x.length != cols || y == null || y.length < to) throw new IllegalArgumentException("invalid all-Q dotRows");
        for (int r=from;r<to;r++) y[r]=dotRow(t,src,r,cols,x);
    }

    static float dotRow(KAITensorType t, MemorySegment src, int row, int cols, float[] x) {
        if (t == KAITensorType.Q4_K) {
            float[] tmp = new float[cols]; KAIQ4_KCodec.dequantizeRow(src,row,cols,tmp,0); return dot(tmp,x);
        }
        if (t == KAITensorType.Q5_K) return KAIQ5_KCodec.dotRow(src,row,cols,x);
        if (t == KAITensorType.Q6_K) {
            float[] tmp = new float[cols]; KAIQ6_KCodec.dequantizeRow(src,row,cols,tmp,0); return dot(tmp,x);
        }
        long rb=rowBytes(t,cols), base=(long)row*rb; int be=blockElements(t), bb=blockBytes(t); float sum=0f;
        for(int c=0;c<cols;c++) sum += weight(t,src,base+(long)(c/be)*bb,c%be)*x[c];
        return sum;
    }

    static void dequantizeRow(KAITensorType t, MemorySegment src, int row, int cols, float[] out, int off) {
        if (t==KAITensorType.Q4_K){KAIQ4_KCodec.dequantizeRow(src,row,cols,out,off);return;}
        if (t==KAITensorType.Q5_K){KAIQ5_KCodec.dequantizeRow(src,row,cols,out,off);return;}
        if (t==KAITensorType.Q6_K){KAIQ6_KCodec.dequantizeRow(src,row,cols,out,off);return;}
        long rb=rowBytes(t,cols), base=(long)row*rb; int be=blockElements(t), bb=blockBytes(t);
        for(int c=0;c<cols;c++) out[off+c]=weight(t,src,base+(long)(c/be)*bb,c%be);
    }

    private static float weight(KAITensorType t, MemorySegment s, long o, int i) {
        return switch (t) {
            case Q4_0 -> {
                float d=h(s,o); int p=u8(s,o+2+(i&15)); int q=(i<16?p&15:p>>>4)-8; yield d*q;
            }
            case Q4_1 -> {
                float d=h(s,o), m=h(s,o+2); int p=u8(s,o+4+(i&15)); int q=i<16?p&15:p>>>4; yield d*q+m;
            }
            case Q5_0 -> {
                float d=h(s,o); int qh=s.get(LE32,o+2); int p=u8(s,o+6+(i&15)); int q=(i<16?p&15:p>>>4)|(((qh>>>i)&1)<<4); yield d*(q-16);
            }
            case Q5_1 -> {
                float d=h(s,o), m=h(s,o+2); int qh=s.get(LE32,o+4); int p=u8(s,o+8+(i&15)); int q=(i<16?p&15:p>>>4)|(((qh>>>i)&1)<<4); yield d*q+m;
            }
            case Q8_0 -> h(s,o) * s.get(B,o+2+i);
            case Q8_1 -> h(s,o) * s.get(B,o+4+i); // stored sum is dot-product metadata, not needed for dequant
            case IQ4_NL -> {
                int q=u8(s,o+2+(i&15));
                yield h(s,o)*IQ4_VALUES[i<16 ? (q&15) : (q>>>4)];
            }
            case IQ4_XS -> {
                int ib=i>>>5, j=i&31;
                int lo=u8(s,o+4+(ib>>>1));
                int hi=u8(s,o+2)+(u8(s,o+3)<<8);
                int ls=((lo >>> (4*(ib&1)))&15)|(((hi >>> (2*ib))&3)<<4);
                int q=u8(s,o+8+ib*16+(j&15));
                yield h(s,o)*(ls-32)*IQ4_VALUES[j<16 ? (q&15) : (q>>>4)];
            }
            case Q2_K -> q2(s,o,i);
            case Q3_K -> q3(s,o,i);
            case Q8_K -> s.get(LE32,o) == 0 ? 0f : Float.intBitsToFloat(s.get(LE32,o)) * s.get(B,o+4+i);
            default -> throw new IllegalArgumentException("weight() not used for " + t);
        };
    }

    private static float q2(MemorySegment s,long o,int i){
        float d=h(s,o+80), dm=h(s,o+82); int n=i>>>7, w=i&127, j=w>>>5, half=(w>>>4)&1, lane=w&15;
        int qb=u8(s,o+16+n*32+half*16+lane), q=(qb>>>(2*j))&3; int sc=u8(s,o+n*8+j*2+half);
        return d*(sc&15)*q - dm*(sc>>>4);
    }

    private static float q3(MemorySegment s,long o,int i){
        float d=h(s,o+108); int n=i>>>7,w=i&127,j=w>>>5,half=(w>>>4)&1,lane=w&15;
        int qb=u8(s,o+32+n*32+half*16+lane), q=(qb>>>(2*j))&3;
        int hm=u8(s,o+half*16+lane), bit=1<<(n*4+j); if((hm&bit)==0) q-=4;
        int si=n*8+j*2+half; int g=si&3, band=si>>>2; int a=u8(s,o+96+g), b=u8(s,o+100+g), x=u8(s,o+104+g); int lo,hi;
        switch(band){case 0->{lo=a&15;hi=x&3;}case 1->{lo=b&15;hi=(x>>>2)&3;}case 2->{lo=(a>>>4)&15;hi=(x>>>4)&3;}default->{lo=(b>>>4)&15;hi=(x>>>6)&3;}}
        int sc=(lo|(hi<<4))-32; return d*sc*q;
    }

    private static int u8(MemorySegment s,long o){return s.get(B,o)&255;}
    private static float h(MemorySegment s,long o){return Float.float16ToFloat(s.get(LE16,o));}
    private static float dot(float[] a,float[] b){float v=0;for(int i=0;i<a.length;i++)v+=a[i]*b[i];return v;}
}
