package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * Optional Split-KV Flash-Decoding for GQA (Q=F32, head-major KV=FP16, dim=128).
 * Partition CTAs compute local online softmax then a second warp reduces the
 * log-sum-exp state. Isolated from the certified matrix and Flash warp modules.
 * Only single-token decode with sufficient KV length is eligible.
 */
public final class PhoenixCudaFlashSplitKv implements AutoCloseable {
    private static final String PTX = """


    .version 6.5
    .target sm_70
    .address_size 64

    // One warp/CTA per (query token, query head). Four head-dimension lanes per
    // CUDA thread. Online softmax in FP32 with a causal physical-KV bound.
    // Q is FP32; head-major K/V are packed FP16. RoPE/M-RoPE applied upstream.
    .visible .entry kai_f16_flash_gqa_split_part(
        .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_out,
        .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
        .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim,
        .param .f32 p_scale, .param .u32 p_splits)
    {
        .reg .pred %p<4>;
        .reg .b32 %r<40>;
        .reg .b64 %rd<32>;
        .reg .b16 %h<5>;
        .reg .f32 %f<32>;
        ld.param.u64 %rd1,[p_q];
        ld.param.u64 %rd2,[p_k];
        ld.param.u64 %rd3,[p_v];
        ld.param.u64 %rd4,[p_out];
        ld.param.u32 %r1,[p_start];
        ld.param.u32 %r2,[p_batch];
        ld.param.u32 %r3,[p_capacity];
        ld.param.u32 %r4,[p_qheads];
        ld.param.u32 %r5,[p_kvheads];
        ld.param.u32 %r6,[p_dim];
        ld.param.f32 %f28,[p_scale];
        mov.u32 %r24,%ctaid.x; // CTA over (queryRow, partition)
        ld.param.u32 %r25,[p_splits];
        div.u32 %r7,%r24,%r25; // logical query row
        rem.u32 %r26,%r24,%r25; // KV partition
        mov.u32 %r8,%tid.x;
        div.u32 %r9,%r7,%r4;
        rem.u32 %r10,%r7,%r4;
        div.u32 %r11,%r4,%r5;
        div.u32 %r12,%r10,%r11;
        add.u32 %r13,%r1,%r9;  // last visible KV index, inclusive
        // Split the visible causal prefix into disjoint contiguous ranges.
        add.u32 %r27,%r13,1;
        add.u32 %r28,%r27,%r25;
        sub.u32 %r28,%r28,1;
        div.u32 %r29,%r28,%r25; // ceil(prefix / partitions)
        mul.lo.u32 %r14,%r26,%r29; // first KV index
        add.u32 %r30,%r14,%r29;
        sub.u32 %r30,%r30,1;
        min.u32 %r13,%r13,%r30; // last KV index, inclusive
        mad.lo.u32 %r15,%r7,%r6,%r8;
        mul.wide.u32 %rd5,%r15,4;
        add.u64 %rd6,%rd1,%rd5;
        ld.global.f32 %f1,[%rd6];
        ld.global.f32 %f2,[%rd6+128];
        ld.global.f32 %f3,[%rd6+256];
        ld.global.f32 %f4,[%rd6+384];
        mov.f32 %f5,0f00000000;
        mov.f32 %f6,0f00000000;
        mov.f32 %f7,0f00000000;
        mov.f32 %f8,0f00000000;
        mov.f32 %f9,0f00000000; // denominator
        mov.f32 %f10,0fFF7FFFFF; // max = -FLT_MAX
    FLASHW_LOOP:
        setp.gt.u32 %p1,%r14,%r13;
        @%p1 bra FLASHW_DONE;
        mad.lo.u32 %r16,%r12,%r3,%r14;
        mad.lo.u32 %r16,%r16,%r6,%r8;
        mul.wide.u32 %rd7,%r16,2;
        add.u64 %rd8,%rd2,%rd7;
        ld.global.b16 %h1,[%rd8];
        ld.global.b16 %h2,[%rd8+64];
        ld.global.b16 %h3,[%rd8+128];
        ld.global.b16 %h4,[%rd8+192];
        cvt.f32.f16 %f19,%h1;
        cvt.f32.f16 %f20,%h2;
        cvt.f32.f16 %f21,%h3;
        cvt.f32.f16 %f22,%h4;
        mul.f32 %f11,%f1,%f19;
        fma.rn.f32 %f11,%f2,%f20,%f11;
        fma.rn.f32 %f11,%f3,%f21,%f11;
        fma.rn.f32 %f11,%f4,%f22,%f11;
        mov.b32 %r20,%f11;
        shfl.sync.bfly.b32 %r21,%r20,16,31,0xffffffff;
        mov.b32 %f12,%r21;
        add.f32 %f11,%f11,%f12;
        mov.b32 %r20,%f11;
        shfl.sync.bfly.b32 %r21,%r20,8,31,0xffffffff;
        mov.b32 %f12,%r21;
        add.f32 %f11,%f11,%f12;
        mov.b32 %r20,%f11;
        shfl.sync.bfly.b32 %r21,%r20,4,31,0xffffffff;
        mov.b32 %f12,%r21;
        add.f32 %f11,%f11,%f12;
        mov.b32 %r20,%f11;
        shfl.sync.bfly.b32 %r21,%r20,2,31,0xffffffff;
        mov.b32 %f12,%r21;
        add.f32 %f11,%f11,%f12;
        mov.b32 %r20,%f11;
        shfl.sync.bfly.b32 %r21,%r20,1,31,0xffffffff;
        mov.b32 %f12,%r21;
        add.f32 %f11,%f11,%f12;
        mul.f32 %f13,%f11,%f28;
        max.f32 %f14,%f10,%f13;
        sub.f32 %f17,%f10,%f14;
        mul.f32 %f17,%f17,0f3FB8AA3B; // log2(e)
        ex2.approx.f32 %f15,%f17;       // previous softmax mass
        sub.f32 %f17,%f13,%f14;
        mul.f32 %f17,%f17,0f3FB8AA3B;
        ex2.approx.f32 %f16,%f17;       // current KV weight
        mul.f32 %f9,%f9,%f15;
        add.f32 %f9,%f9,%f16;
        add.u64 %rd9,%rd3,%rd7;
        ld.global.b16 %h1,[%rd9];
        ld.global.b16 %h2,[%rd9+64];
        ld.global.b16 %h3,[%rd9+128];
        ld.global.b16 %h4,[%rd9+192];
        cvt.f32.f16 %f23,%h1;
        cvt.f32.f16 %f24,%h2;
        cvt.f32.f16 %f25,%h3;
        cvt.f32.f16 %f26,%h4;
        mul.f32 %f5,%f5,%f15;
        fma.rn.f32 %f5,%f16,%f23,%f5;
        mul.f32 %f6,%f6,%f15;
        fma.rn.f32 %f6,%f16,%f24,%f6;
        mul.f32 %f7,%f7,%f15;
        fma.rn.f32 %f7,%f16,%f25,%f7;
        mul.f32 %f8,%f8,%f15;
        fma.rn.f32 %f8,%f16,%f26,%f8;
        mov.f32 %f10,%f14;
        add.u32 %r14,%r14,1;
        bra FLASHW_LOOP;
    FLASHW_DONE:
        // Write *unnormalized* numerators, max and partition denominator.
        // Layout for each row/partition: 128 floats output, m, l.
        mul.lo.u32 %r32,%r24,130;
        add.u32 %r32,%r32,%r8;
        mul.wide.u32 %rd10,%r32,4;
        add.u64 %rd10,%rd4,%rd10;
        st.global.f32 [%rd10],%f5;
        st.global.f32 [%rd10+128],%f6;
        st.global.f32 [%rd10+256],%f7;
        st.global.f32 [%rd10+384],%f8;
        setp.eq.u32 %p2,%r8,0;
        @%p2 st.global.f32 [%rd10+512],%f10;
        @%p2 st.global.f32 [%rd10+516],%f9;
        ret;
    }


    // One warp per query row. Online-softmax partitions are combined using
    // the exact log-sum-exp identity; no CPU readback or host synchronization.
    .visible .entry kai_f16_flash_gqa_split_merge(
        .param .u64 p_partial, .param .u64 p_out,
        .param .u32 p_splits)
    {
        .reg .pred %p<2>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<16>;
        .reg .f32 %f<24>;
        ld.param.u64 %rd1,[p_partial];
        ld.param.u64 %rd2,[p_out];
        ld.param.u32 %r1,[p_splits];
        mov.u32 %r2,%ctaid.x;
        mov.u32 %r3,%tid.x;
        mul.lo.u32 %r4,%r2,%r1; // first partition of this query row
        mov.f32 %f1,0fFF7FFFFF; // global max
        mov.u32 %r5,0;
    MERGE_MAX:
        setp.ge.u32 %p1,%r5,%r1;
        @%p1 bra MERGE_MAX_DONE;
        add.u32 %r6,%r4,%r5;
        mad.lo.u32 %r7,%r6,130,128;
        mul.wide.u32 %rd3,%r7,4;
        add.u64 %rd4,%rd1,%rd3;
        ld.global.f32 %f2,[%rd4];
        max.f32 %f1,%f1,%f2;
        add.u32 %r5,%r5,1;
        bra MERGE_MAX;
    MERGE_MAX_DONE:
        mov.f32 %f3,0f00000000; // global denominator
        mov.f32 %f4,0f00000000;
        mov.f32 %f5,0f00000000;
        mov.f32 %f6,0f00000000;
        mov.f32 %f7,0f00000000;
        mov.u32 %r5,0;
    MERGE_SUM:
        setp.ge.u32 %p1,%r5,%r1;
        @%p1 bra MERGE_DONE;
        add.u32 %r6,%r4,%r5;
        mul.lo.u32 %r7,%r6,130;
        mul.wide.u32 %rd3,%r7,4;
        add.u64 %rd4,%rd1,%rd3;
        ld.global.f32 %f8,[%rd4+512]; // local max
        ld.global.f32 %f9,[%rd4+516]; // local denominator
        sub.f32 %f10,%f8,%f1;
        mul.f32 %f10,%f10,0f3FB8AA3B;
        ex2.approx.f32 %f11,%f10;
        fma.rn.f32 %f3,%f9,%f11,%f3;
        mul.wide.u32 %rd5,%r3,4;
        add.u64 %rd6,%rd4,%rd5;
        ld.global.f32 %f12,[%rd6];
        ld.global.f32 %f13,[%rd6+128];
        ld.global.f32 %f14,[%rd6+256];
        ld.global.f32 %f15,[%rd6+384];
        fma.rn.f32 %f4,%f12,%f11,%f4;
        fma.rn.f32 %f5,%f13,%f11,%f5;
        fma.rn.f32 %f6,%f14,%f11,%f6;
        fma.rn.f32 %f7,%f15,%f11,%f7;
        add.u32 %r5,%r5,1;
        bra MERGE_SUM;
    MERGE_DONE:
        mad.lo.u32 %r8,%r2,128,%r3;
        mul.wide.u32 %rd7,%r8,4;
        add.u64 %rd8,%rd2,%rd7;
        div.rn.f32 %f16,%f4,%f3;
        div.rn.f32 %f17,%f5,%f3;
        div.rn.f32 %f18,%f6,%f3;
        div.rn.f32 %f19,%f7,%f3;
        st.global.f32 [%rd8],%f16;
        st.global.f32 [%rd8+128],%f17;
        st.global.f32 [%rd8+256],%f18;
        st.global.f32 [%rd8+384],%f19;
        ret;
    }
""";

    private final PhoenixCudaDriver driver;
    private final MemorySegment context, module, partKernel, mergeKernel;
    private boolean closed;

    public static PhoenixCudaFlashSplitKv open(PhoenixCudaF32Primitives owner) {
        return new PhoenixCudaFlashSplitKv(owner);
    }

    private PhoenixCudaFlashSplitKv(PhoenixCudaF32Primitives owner) {
        if (owner == null) throw new IllegalArgumentException("CUDA owner");
        driver = owner.experimentalDriver();
        context = owner.experimentalContext();
        MemorySegment loaded = MemorySegment.NULL, part = MemorySegment.NULL, merge = MemorySegment.NULL;
        try (Arena a = Arena.ofConfined()) {
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(split-kv)");
            byte[] bytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment data = a.allocate(bytes.length,1);
            MemorySegment.copy(bytes,0,data,ValueLayout.JAVA_BYTE,0,bytes.length);
            MemorySegment ptr = a.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)driver.cuModuleLoadData.invokeExact(ptr,data),"cuModuleLoadData(split-kv)");
            loaded = ptr.get(ValueLayout.ADDRESS,0);
            part = function(a,driver,loaded,"kai_f16_flash_gqa_split_part");
            merge = function(a,driver,loaded,"kai_f16_flash_gqa_split_merge");
        } catch(Throwable error) {
            if (!loaded.equals(MemorySegment.NULL)) try {
                PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(split-cleanup)");
                PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(loaded),"cuModuleUnload(split-cleanup)");
            } catch(Throwable ignored) { }
            throw new IllegalStateException("Optional Split-KV Flash PTX unavailable; matrix preserved",error);
        }
        module = loaded; partKernel = part; mergeKernel = merge;
    }

    private static MemorySegment function(Arena a,PhoenixCudaDriver d,MemorySegment module,String symbol) throws Throwable {
        byte[] name = (symbol+"\0").getBytes(StandardCharsets.US_ASCII);
        MemorySegment key=a.allocate(name.length,1), out=a.allocate(ValueLayout.ADDRESS);
        MemorySegment.copy(name,0,key,ValueLayout.JAVA_BYTE,0,name.length);
        PhoenixCudaDriver.check((int)d.cuModuleGetFunction.invokeExact(out,module,key),"cuModuleGetFunction("+symbol+")");
        return out.get(ValueLayout.ADDRESS,0);
    }

    /** Required persistent FP32 scratch float count: qHeads * splits * (128 + m + l). */
    public static int scratchFloats(int qHeads,int splits) {
        return PhoenixCudaSplitKvSizing.scratchFloats(qHeads,splits);
    }

    public void causalGqa(PhoenixCudaF32Primitives.Buffer query,
            PhoenixCudaF32Primitives.Buffer keys, PhoenixCudaF32Primitives.Buffer values,
            PhoenixCudaF32Primitives.Buffer output, PhoenixCudaF32Primitives.Buffer scratch,
            int start,int batch,int capacity,int qHeads,int kvHeads,int headDim,int splits) {
        if(closed || !PhoenixCudaSplitKvSizing.eligibleDecode(start,batch,capacity,qHeads,kvHeads,headDim,splits))
            throw new IllegalArgumentException("Split-KV requires eligible 1-token decode and dim=128");
        long rowBytes = Math.multiplyExact((long)qHeads*headDim, Float.BYTES);
        long kvBytes = Math.multiplyExact((long)kvHeads*capacity*headDim,Short.BYTES);
        if (query.byteSize()<rowBytes || output.byteSize()<rowBytes || keys.byteSize()<kvBytes ||
                values.byteSize()<kvBytes || scratch.byteSize() < (long)scratchFloats(qHeads,splits)*Float.BYTES)
            throw new IllegalArgumentException("Split-KV buffer geometry");
        try (Arena a=Arena.ofConfined()) {
            MemorySegment p=a.allocate(ValueLayout.ADDRESS.byteSize()*12L,ValueLayout.ADDRESS.byteAlignment());
            p.setAtIndex(ValueLayout.ADDRESS,0,u64(a,query.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,1,u64(a,keys.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,2,u64(a,values.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,3,u64(a,scratch.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,4,u32(a,start));
            p.setAtIndex(ValueLayout.ADDRESS,5,u32(a,batch));
            p.setAtIndex(ValueLayout.ADDRESS,6,u32(a,capacity));
            p.setAtIndex(ValueLayout.ADDRESS,7,u32(a,qHeads));
            p.setAtIndex(ValueLayout.ADDRESS,8,u32(a,kvHeads));
            p.setAtIndex(ValueLayout.ADDRESS,9,u32(a,headDim));
            p.setAtIndex(ValueLayout.ADDRESS,10,f32(a,(float)(1.0/Math.sqrt(headDim))));
            p.setAtIndex(ValueLayout.ADDRESS,11,u32(a,splits));
            MemorySegment m=a.allocate(ValueLayout.ADDRESS.byteSize()*3L,ValueLayout.ADDRESS.byteAlignment());
            m.setAtIndex(ValueLayout.ADDRESS,0,u64(a,scratch.deviceAddress()));
            m.setAtIndex(ValueLayout.ADDRESS,1,u64(a,output.deviceAddress()));
            m.setAtIndex(ValueLayout.ADDRESS,2,u32(a,splits));
            try {
                PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(split-dispatch)");
                PhoenixCudaDriver.check((int)driver.cuLaunchKernel.invokeExact(partKernel,qHeads*splits,1,1,32,1,1,
                        0,MemorySegment.NULL,p,MemorySegment.NULL),"cuLaunchKernel(split-part)");
                PhoenixCudaDriver.check((int)driver.cuLaunchKernel.invokeExact(mergeKernel,qHeads,1,1,32,1,1,
                        0,MemorySegment.NULL,m,MemorySegment.NULL),"cuLaunchKernel(split-merge)");
            } catch (Throwable error) {
                throw new IllegalStateException("Split-KV Flash CUDA launch failed; caller must recover",error);
            }
        }
    }

    private static MemorySegment u64(Arena a,long v){MemorySegment b=a.allocate(ValueLayout.JAVA_LONG);b.set(ValueLayout.JAVA_LONG,0,v);return b;}
    private static MemorySegment u32(Arena a,int v){MemorySegment b=a.allocate(ValueLayout.JAVA_INT);b.set(ValueLayout.JAVA_INT,0,v);return b;}
    private static MemorySegment f32(Arena a,float v){MemorySegment b=a.allocate(ValueLayout.JAVA_FLOAT);b.set(ValueLayout.JAVA_FLOAT,0,v);return b;}

    @Override public void close() {
        if(closed)return;
        closed=true;
        try {
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(split-close)");
            PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(module),"cuModuleUnload(split-close)");
        } catch(Throwable error) { throw new IllegalStateException("Split-KV Flash unload failed",error); }
    }
}
