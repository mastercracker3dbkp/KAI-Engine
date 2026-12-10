package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * Isolated optional Flash GQA warp kernel. A separate CUDA module ensures that
 * a PTX/JIT failure cannot stop the existing certified FP16 matrix module.
 * One warp/CTA, 4 dimensions/thread for headDim=128; FP32 online softmax.
 * No Tensor Cores or external CUDA toolkit dependency.
 */
public final class PhoenixCudaFlashWarp implements AutoCloseable {
    private static final String PTX = """

    .version 6.5
    .target sm_70
    .address_size 64

    // One warp/CTA per (query token, query head). Four head-dimension lanes per
    // CUDA thread. Online softmax in FP32 with a causal physical-KV bound.
    // Q is FP32; head-major K/V are packed FP16. RoPE/M-RoPE applied upstream.
    .visible .entry kai_f16_flash_gqa_warp(
        .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_out,
        .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
        .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim,
        .param .f32 p_scale)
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
        mov.u32 %r7,%ctaid.x;
        mov.u32 %r8,%tid.x;
        div.u32 %r9,%r7,%r4;
        rem.u32 %r10,%r7,%r4;
        div.u32 %r11,%r4,%r5;
        div.u32 %r12,%r10,%r11;
        add.u32 %r13,%r1,%r9;  // last visible KV index, inclusive
        mov.u32 %r14,0;         // current KV index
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
        add.u64 %rd10,%rd4,%rd5;
        div.rn.f32 %f27,%f5,%f9;
        st.global.f32 [%rd10],%f27;
        div.rn.f32 %f27,%f6,%f9;
        st.global.f32 [%rd10+128],%f27;
        div.rn.f32 %f27,%f7,%f9;
        st.global.f32 [%rd10+256],%f27;
        div.rn.f32 %f27,%f8,%f9;
        st.global.f32 [%rd10+384],%f27;
        ret;
    }
""";
    private final PhoenixCudaDriver driver;
    private final MemorySegment context, module, kernel;
    private boolean closed;

    public static PhoenixCudaFlashWarp open(PhoenixCudaF32Primitives owner) {
        return new PhoenixCudaFlashWarp(owner);
    }

    private PhoenixCudaFlashWarp(PhoenixCudaF32Primitives owner) {
        if (owner == null) throw new IllegalArgumentException("CUDA owner");
        driver = owner.experimentalDriver();
        context = owner.experimentalContext();
        MemorySegment loaded = MemorySegment.NULL;
        MemorySegment entry;
        try (Arena arena = Arena.ofConfined()) {
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(flash-warp)");
            byte[] bytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment src = arena.allocate(bytes.length, 1);
            MemorySegment.copy(bytes, 0, src, ValueLayout.JAVA_BYTE, 0, bytes.length);
            MemorySegment ptr = arena.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)driver.cuModuleLoadData.invokeExact(ptr, src), "cuModuleLoadData(flash-warp)");
            loaded = ptr.get(ValueLayout.ADDRESS, 0);
            byte[] symbol = "kai_f16_flash_gqa_warp\0".getBytes(StandardCharsets.US_ASCII);
            MemorySegment name = arena.allocate(symbol.length, 1);
            MemorySegment.copy(symbol, 0, name, ValueLayout.JAVA_BYTE, 0, symbol.length);
            PhoenixCudaDriver.check((int)driver.cuModuleGetFunction.invokeExact(ptr, loaded, name), "cuModuleGetFunction(flash-warp)");
            entry = ptr.get(ValueLayout.ADDRESS, 0);
        } catch (Throwable error) {
            if (!loaded.equals(MemorySegment.NULL)) try {
                PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(flash-warp-open-cleanup)");
                PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(loaded), "cuModuleUnload(flash-warp-open-cleanup)");
            } catch (Throwable ignored) { }
            throw new IllegalStateException("Optional Flash warp PTX unavailable; matrix FP16 preserved", error);
        }
        module = loaded;
        kernel = entry;
    }

    public void causalGqa(PhoenixCudaF32Primitives.Buffer query,
            PhoenixCudaF32Primitives.Buffer keys, PhoenixCudaF32Primitives.Buffer values,
            PhoenixCudaF32Primitives.Buffer output, int start, int batch, int capacity,
            int qHeads, int kvHeads, int headDim) {
        if (closed || start < 0 || batch <= 0 || (long)start + batch > capacity ||
                qHeads <= 0 || kvHeads <= 0 || qHeads % kvHeads != 0 || headDim != 128)
            throw new IllegalArgumentException("Flash warp: causal GQA requires headDim=128");
        long rows = Math.multiplyExact((long)batch, qHeads);
        long queryBytes = Math.multiplyExact(rows, headDim) * Float.BYTES;
        long cacheBytes = Math.multiplyExact(Math.multiplyExact((long)kvHeads, capacity), headDim) * Short.BYTES;
        if (query.byteSize() < queryBytes || output.byteSize() < queryBytes ||
                keys.byteSize() < cacheBytes || values.byteSize() < cacheBytes || rows > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Flash warp: buffer geometry");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment params = arena.allocate(ValueLayout.ADDRESS.byteSize() * 11L, ValueLayout.ADDRESS.byteAlignment());
            params.setAtIndex(ValueLayout.ADDRESS, 0, u64(arena, query.deviceAddress()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, u64(arena, keys.deviceAddress()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, u64(arena, values.deviceAddress()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, u64(arena, output.deviceAddress()));
            params.setAtIndex(ValueLayout.ADDRESS, 4, u32(arena, start));
            params.setAtIndex(ValueLayout.ADDRESS, 5, u32(arena, batch));
            params.setAtIndex(ValueLayout.ADDRESS, 6, u32(arena, capacity));
            params.setAtIndex(ValueLayout.ADDRESS, 7, u32(arena, qHeads));
            params.setAtIndex(ValueLayout.ADDRESS, 8, u32(arena, kvHeads));
            params.setAtIndex(ValueLayout.ADDRESS, 9, u32(arena, headDim));
            params.setAtIndex(ValueLayout.ADDRESS, 10, f32(arena, (float)(1.0 / Math.sqrt(headDim))));
            try {
                PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(flash-warp-dispatch)");
                PhoenixCudaDriver.check((int)driver.cuLaunchKernel.invokeExact(kernel,(int)rows,1,1,32,1,1,
                        0,MemorySegment.NULL,params,MemorySegment.NULL), "cuLaunchKernel(flash-warp)");
            } catch (Throwable failure) {
                throw new IllegalStateException("Flash warp CUDA launch failed", failure);
            }
        }
    }

    private static MemorySegment u64(Arena a,long n){MemorySegment m=a.allocate(ValueLayout.JAVA_LONG);m.set(ValueLayout.JAVA_LONG,0,n);return m;}
    private static MemorySegment u32(Arena a,int n){MemorySegment m=a.allocate(ValueLayout.JAVA_INT);m.set(ValueLayout.JAVA_INT,0,n);return m;}
    private static MemorySegment f32(Arena a,float n){MemorySegment m=a.allocate(ValueLayout.JAVA_FLOAT);m.set(ValueLayout.JAVA_FLOAT,0,n);return m;}

    @Override public void close() {
        if (closed) return;
        closed = true;
        try {
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(flash-warp-close)");
            PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(module), "cuModuleUnload(flash-warp)");
        } catch (Throwable error) { throw new IllegalStateException("Flash warp module unload failed", error); }
    }
}
