package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.EnumMap;

/**
 * V6.32.0 accelerated physical Q3_K FFN-down geometry tournament candidates.
 *
 * The proven V1_64 kernel remains in {@link PhoenixCudaQ3KDown}; this module
 * contributes alternate CTA geometries only.  Each candidate is compiled into
 * the exact shared CUDA context and is allowed to become production authority
 * only after the caller performs a fresh numerical gate and fair A/B timing.
 */
public final class PhoenixCudaQ3KDownV2 implements AutoCloseable {
    public enum Variant {
        V2A_32(32, 5, new int[]{0,32,64,96,128,160,192,224}),
        V2B_128(128, 7, new int[]{0,128}),
        V2C_64_VEC4(64, 6, new int[0]),
        V3A_32_VEC4(32, 5, new int[0]);
        final int block, shift;
        final int[] xOffsets;
        Variant(int block, int shift, int[] xOffsets) {
            this.block=block; this.shift=shift; this.xOffsets=xOffsets;
        }
    }

    private final PhoenixCudaDriver cuda;
    private final MemorySegment context;
    private final Arena arena = Arena.ofShared();
    private final Params params = new Params(arena);
    private final EnumMap<Variant,MemorySegment> modules = new EnumMap<>(Variant.class);
    private final EnumMap<Variant,MemorySegment> functions = new EnumMap<>(Variant.class);
    private boolean closed;

    private PhoenixCudaQ3KDownV2(PhoenixCudaF32MatVec peer) throws Throwable {
        this.cuda=peer.sharedDriver(); this.context=peer.sharedContext();
        PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q3down-v2-open)");
        for (Variant v: Variant.values()) load(v);
    }

    public static PhoenixCudaQ3KDownV2 openShared(PhoenixCudaF32MatVec peer) {
        if(peer==null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        try{return new PhoenixCudaQ3KDownV2(peer);}catch(Throwable x){throw new IllegalStateException("CUDA Q3_K down V2 candidates unavailable",x);}
    }

    public synchronized void launchNoSync(Variant v, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) {
        ensureOpen();
        if(v==null) throw new IllegalArgumentException("Q3 down V2 variant is null");
        if(matrix==null||vector==null||output==null||!matrix.resident()||!vector.resident()||!output.resident())
            throw new IllegalArgumentException("Q3 down V2 resident buffer unavailable");
        if(rows<=0||cols<=0||(cols&255)!=0||vector.byteSize()<(long)cols*Float.BYTES||output.byteSize()<(long)rows*Float.BYTES)
            throw new IllegalArgumentException("Q3 down V2 shape/buffer mismatch "+rows+"x"+cols);
        params.set(matrix.address(),vector.address(),output.address(),rows,cols);
        int grid=(rows+v.block-1)/v.block;
        try{
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(functions.get(v),grid,1,1,v.block,1,1,0,
                    MemorySegment.NULL,params.params,MemorySegment.NULL),operation==null?"cuLaunchKernel(q3down-"+v.name()+")":operation);
        }catch(Throwable x){throw propagate(x);}
    }

    private void load(Variant v) throws Throwable {
        String entry="kai_matvec_q3k_down_"+v.name().toLowerCase();
        String ptx=ptxFor(v,entry)+"\0";
        try(Arena call=Arena.ofConfined()){
            byte[] bytes=ptx.getBytes(StandardCharsets.US_ASCII);
            MemorySegment src=call.allocate(bytes.length,1); MemorySegment.copy(bytes,0,src,ValueLayout.JAVA_BYTE,0,bytes.length);
            MemorySegment mout=call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)cuda.cuModuleLoadData.invokeExact(mout,src),"cuModuleLoadData(q3down-"+v.name()+")");
            MemorySegment mod=mout.get(ValueLayout.ADDRESS,0); modules.put(v,mod);
            byte[] nb=(entry+"\0").getBytes(StandardCharsets.US_ASCII); MemorySegment name=call.allocate(nb.length,1); MemorySegment.copy(nb,0,name,ValueLayout.JAVA_BYTE,0,nb.length);
            MemorySegment fout=call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)cuda.cuModuleGetFunction.invokeExact(fout,mod,name),"cuModuleGetFunction(q3down-"+v.name()+")");
            functions.put(v,fout.get(ValueLayout.ADDRESS,0));
        }
    }

    /** Derive candidates from the already numerically proven V1 PTX. */
    static String ptxFor(Variant v,String entry) {
        String p=PhoenixCudaQ3KDown.PTX
                .replace("kai_matvec_q3k_down_shared",entry)
                .replace("shl.b32 %r5,%r3,6;","shl.b32 %r5,%r3,"+v.shift+";");
        String begin="    add.u32 %r11,%r10,%r4;\n";
        String end="    bar.sync 0;";
        int a=p.indexOf(begin), b=a<0?-1:p.indexOf(end,a);
        if(a<0||b<0) throw new IllegalStateException("Q3 V1 PTX activation-load template not found");
        if(v==Variant.V2C_64_VEC4 || v==Variant.V3A_32_VEC4){
            String loads="    shl.b32 %r12,%r4,2;\n"
                    +"    add.u32 %r11,%r10,%r12;\n"
                    +"    mul.wide.u32 %rd10,%r11,4;\n"
                    +"    add.u64 %rd11,%rd2,%rd10;\n"
                    +"    ld.global.v4.f32 {%f10,%f11,%f12,%f13},[%rd11];\n"
                    +"    mul.wide.u32 %rd12,%r12,4;\n"
                    +"    add.u64 %rd13,%rd30,%rd12;\n"
                    +"    st.shared.v4.f32 [%rd13],{%f10,%f11,%f12,%f13};\n";
            if(v==Variant.V3A_32_VEC4){
                loads += "    add.u32 %r12,%r12,128;\n"
                        +"    add.u32 %r11,%r10,%r12;\n"
                        +"    mul.wide.u32 %rd10,%r11,4;\n"
                        +"    add.u64 %rd11,%rd2,%rd10;\n"
                        +"    ld.global.v4.f32 {%f10,%f11,%f12,%f13},[%rd11];\n"
                        +"    mul.wide.u32 %rd12,%r12,4;\n"
                        +"    add.u64 %rd13,%rd30,%rd12;\n"
                        +"    st.shared.v4.f32 [%rd13],{%f10,%f11,%f12,%f13};\n";
            }
            loads += "\n";
            p=p.replace(".shared .align 4 .b8 kai_q3down_x[1024];",".shared .align 16 .b8 kai_q3down_x[1024];");
            return p.substring(0,a)+loads+p.substring(b);
        }
        StringBuilder loads=new StringBuilder();
        for(int off:v.xOffsets){
            if(off==0){
                loads.append("    add.u32 %r11,%r10,%r4;\n");
                loads.append("    mul.wide.u32 %rd10,%r11,4;\n");
                loads.append("    add.u64 %rd11,%rd2,%rd10;\n");
                loads.append("    ld.global.f32 %f10,[%rd11];\n");
                loads.append("    mul.wide.u32 %rd12,%r4,4;\n");
                loads.append("    add.u64 %rd13,%rd30,%rd12;\n");
                loads.append("    st.shared.f32 [%rd13],%f10;\n\n");
            }else{
                loads.append("    add.u32 %r12,%r4,").append(off).append(";\n");
                loads.append("    add.u32 %r11,%r10,%r12;\n");
                loads.append("    mul.wide.u32 %rd10,%r11,4;\n");
                loads.append("    add.u64 %rd11,%rd2,%rd10;\n");
                loads.append("    ld.global.f32 %f10,[%rd11];\n");
                loads.append("    mul.wide.u32 %rd12,%r12,4;\n");
                loads.append("    add.u64 %rd13,%rd30,%rd12;\n");
                loads.append("    st.shared.f32 [%rd13],%f10;\n\n");
            }
        }
        return p.substring(0,a)+loads+p.substring(b);
    }

    private void ensureOpen(){if(closed)throw new IllegalStateException("Q3 down V2 module closed");try{PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q3down-v2)");}catch(Throwable x){throw propagate(x);}}
    private static RuntimeException propagate(Throwable x){return x instanceof RuntimeException r?r:new IllegalStateException(x);}

    private static final class Params{
        final MemorySegment matrix,vector,output,rows,cols,params;
        Params(Arena a){matrix=a.allocate(ValueLayout.JAVA_LONG);vector=a.allocate(ValueLayout.JAVA_LONG);output=a.allocate(ValueLayout.JAVA_LONG);rows=a.allocate(ValueLayout.JAVA_INT);cols=a.allocate(ValueLayout.JAVA_INT);params=a.allocate(5L*ValueLayout.ADDRESS.byteSize(),ValueLayout.ADDRESS.byteAlignment());params.setAtIndex(ValueLayout.ADDRESS,0,matrix);params.setAtIndex(ValueLayout.ADDRESS,1,vector);params.setAtIndex(ValueLayout.ADDRESS,2,output);params.setAtIndex(ValueLayout.ADDRESS,3,rows);params.setAtIndex(ValueLayout.ADDRESS,4,cols);}
        void set(long m,long v,long o,int r,int c){matrix.set(ValueLayout.JAVA_LONG,0,m);vector.set(ValueLayout.JAVA_LONG,0,v);output.set(ValueLayout.JAVA_LONG,0,o);rows.set(ValueLayout.JAVA_INT,0,r);cols.set(ValueLayout.JAVA_INT,0,c);}
    }

    @Override public synchronized void close(){if(closed)return;closed=true;try{PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q3down-v2-close)");for(MemorySegment m:modules.values())if(m!=null&&m!=MemorySegment.NULL)try{cuda.cuModuleUnload.invokeExact(m);}catch(Throwable ignored){}}catch(Throwable ignored){}try{arena.close();}catch(Throwable ignored){}}
}
