package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * V6.32.0 isolated Q2_K dual-matvec specialization.
 *
 * The module is loaded into the exact PhoenixCudaF32MatVec production context
 * but owns only its PTX module. A load/certification failure therefore cannot
 * invalidate the generic PhoenixCudaAllQ module or the production CUDA context.
 */
public final class PhoenixCudaQ2KPair implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_matvec_q2k_pair(
    .param .u64 p_matrix_a, .param .u64 p_matrix_b, .param .u64 p_vector,
    .param .u64 p_output_a, .param .u64 p_output_b,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<8>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<48>;
    .reg .f32 %f<24>;
    ld.param.u64 %rd1,[p_matrix_a]; ld.param.u64 %rd2,[p_matrix_b];
    ld.param.u64 %rd3,[p_vector]; ld.param.u64 %rd4,[p_output_a]; ld.param.u64 %rd5,[p_output_b];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q2k_pair_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd6,%r6,%r8;
    add.u64 %rd7,%rd1,%rd6; add.u64 %rd8,%rd2,%rd6;
    mov.f32 %f1,0f00000000; mov.f32 %f2,0f00000000; mov.u32 %r9,0;
kai_matvec_q2k_pair_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q2k_pair_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd9,%r10,84;
    add.u64 %rd10,%rd7,%rd9; add.u64 %rd11,%rd8,%rd9;
    ld.global.u16 %h1,[%rd10+80]; ld.global.u16 %h2,[%rd10+82];
    ld.global.u16 %h3,[%rd11+80]; ld.global.u16 %h4,[%rd11+82];
    cvt.f32.f16 %f3,%h1; cvt.f32.f16 %f4,%h2; cvt.f32.f16 %f5,%h3; cvt.f32.f16 %f6,%h4;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16;
    cvt.u64.u32 %rd12,%r17; add.u64 %rd13,%rd10,%rd12; add.u64 %rd14,%rd11,%rd12;
    ld.global.u8 %r19,[%rd13+16]; ld.global.u8 %r27,[%rd14+16];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shr.u32 %r27,%r27,%r20; and.b32 %r27,%r27,3;
    shl.b32 %r21,%r12,3; shl.b32 %r22,%r14,1; add.u32 %r21,%r21,%r22; add.u32 %r21,%r21,%r15;
    cvt.u64.u32 %rd15,%r21; add.u64 %rd16,%rd10,%rd15; add.u64 %rd17,%rd11,%rd15;
    ld.global.u8 %r23,[%rd16]; ld.global.u8 %r28,[%rd17];
    and.b32 %r24,%r23,15; shr.u32 %r25,%r23,4;
    and.b32 %r29,%r28,15; shr.u32 %r30,%r28,4;
    cvt.rn.f32.u32 %f7,%r24; cvt.rn.f32.u32 %f8,%r25; cvt.rn.f32.u32 %f9,%r19;
    cvt.rn.f32.u32 %f11,%r29; cvt.rn.f32.u32 %f12,%r30; cvt.rn.f32.u32 %f13,%r27;
    mul.f32 %f10,%f3,%f7; mul.f32 %f16,%f4,%f8; neg.f32 %f16,%f16; fma.rn.f32 %f17,%f10,%f9,%f16;
    mul.f32 %f14,%f5,%f11; mul.f32 %f18,%f6,%f12; neg.f32 %f18,%f18; fma.rn.f32 %f19,%f14,%f13,%f18;
    mul.wide.u32 %rd30,%r9,4; add.u64 %rd31,%rd3,%rd30; ld.global.f32 %f15,[%rd31];
    fma.rn.f32 %f1,%f17,%f15,%f1; fma.rn.f32 %f2,%f19,%f15,%f2;
    add.u32 %r9,%r9,1; bra kai_matvec_q2k_pair_LOOP;
kai_matvec_q2k_pair_STORE:
    mul.wide.u32 %rd32,%r6,4; add.u64 %rd33,%rd4,%rd32; add.u64 %rd34,%rd5,%rd32;
    st.global.f32 [%rd33],%f1; st.global.f32 [%rd34],%f2;
kai_matvec_q2k_pair_DONE: ret;
}
""";

    private final PhoenixCudaDriver cuda;
    private final MemorySegment context;
    private final Arena arena = Arena.ofShared();
    private final Params params = new Params(arena);
    private MemorySegment module;
    private MemorySegment function;
    private boolean closed;

    private PhoenixCudaQ2KPair(PhoenixCudaF32MatVec peer) throws Throwable {
        this.cuda = peer.sharedDriver();
        this.context = peer.sharedContext();
        PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q2pair-open)");
        try (Arena call = Arena.ofConfined()) {
            byte[] ptx = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptxMem = call.allocate(ptx.length, 1);
            MemorySegment.copy(ptx, 0, ptxMem, ValueLayout.JAVA_BYTE, 0, ptx.length);
            MemorySegment moduleOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(moduleOut, ptxMem), "cuModuleLoadData(q2pair)");
            module = moduleOut.get(ValueLayout.ADDRESS, 0);
            byte[] nameBytes = "kai_matvec_q2k_pair\0".getBytes(StandardCharsets.US_ASCII);
            MemorySegment name = call.allocate(nameBytes.length, 1);
            MemorySegment.copy(nameBytes, 0, name, ValueLayout.JAVA_BYTE, 0, nameBytes.length);
            MemorySegment fnOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(fnOut, module, name), "cuModuleGetFunction(q2pair)");
            function = fnOut.get(ValueLayout.ADDRESS, 0);
        }
    }

    public static PhoenixCudaQ2KPair openShared(PhoenixCudaF32MatVec peer) {
        if (peer == null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        try { return new PhoenixCudaQ2KPair(peer); }
        catch (Throwable failure) { throw new IllegalStateException("CUDA Q2_K pair specialization unavailable", failure); }
    }

    public synchronized void launchNoSync(PhoenixCudaBuffer matrixA, PhoenixCudaBuffer matrixB,
            int rows, int cols, PhoenixCudaBuffer vector,
            PhoenixCudaBuffer outputA, PhoenixCudaBuffer outputB, String operation) {
        ensureOpen();
        validate(matrixA, rows, cols, vector, outputA);
        validate(matrixB, rows, cols, vector, outputB);
        params.set(matrixA.address(), matrixB.address(), vector.address(), outputA.address(), outputB.address(), rows, cols);
        int block = 128, grid = (rows + block - 1) / block;
        try {
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(function, grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, params.params, MemorySegment.NULL),
                    operation == null ? "cuLaunchKernel(q2pair)" : operation);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private static void validate(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        if (matrix == null || vector == null || output == null || !matrix.resident() || !vector.resident() || !output.resident())
            throw new IllegalArgumentException("Q2 pair resident buffer unavailable");
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0
                || vector.byteSize() < (long) cols * Float.BYTES
                || output.byteSize() < (long) rows * Float.BYTES)
            throw new IllegalArgumentException("Q2 pair shape/buffer mismatch " + rows + "x" + cols);
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Q2 pair module closed");
        try { PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q2pair)"); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    private static RuntimeException propagate(Throwable failure) {
        return failure instanceof RuntimeException r ? r : new IllegalStateException(failure);
    }

    private static final class Params {
        final MemorySegment matrixA, matrixB, vector, outputA, outputB, rows, cols, params;
        Params(Arena a) {
            matrixA=a.allocate(ValueLayout.JAVA_LONG); matrixB=a.allocate(ValueLayout.JAVA_LONG); vector=a.allocate(ValueLayout.JAVA_LONG);
            outputA=a.allocate(ValueLayout.JAVA_LONG); outputB=a.allocate(ValueLayout.JAVA_LONG);
            rows=a.allocate(ValueLayout.JAVA_INT); cols=a.allocate(ValueLayout.JAVA_INT);
            params=a.allocate(7L * ValueLayout.ADDRESS.byteSize(), ValueLayout.ADDRESS.byteAlignment());
            params.setAtIndex(ValueLayout.ADDRESS,0,matrixA); params.setAtIndex(ValueLayout.ADDRESS,1,matrixB); params.setAtIndex(ValueLayout.ADDRESS,2,vector);
            params.setAtIndex(ValueLayout.ADDRESS,3,outputA); params.setAtIndex(ValueLayout.ADDRESS,4,outputB);
            params.setAtIndex(ValueLayout.ADDRESS,5,rows); params.setAtIndex(ValueLayout.ADDRESS,6,cols);
        }
        void set(long a,long b,long v,long oa,long ob,int r,int c) {
            matrixA.set(ValueLayout.JAVA_LONG,0,a); matrixB.set(ValueLayout.JAVA_LONG,0,b); vector.set(ValueLayout.JAVA_LONG,0,v);
            outputA.set(ValueLayout.JAVA_LONG,0,oa); outputB.set(ValueLayout.JAVA_LONG,0,ob);
            rows.set(ValueLayout.JAVA_INT,0,r); cols.set(ValueLayout.JAVA_INT,0,c);
        }
    }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        try {
            if (module != null && module != MemorySegment.NULL) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q2pair-close)");
                cuda.cuModuleUnload.invokeExact(module);
            }
        } catch (Throwable ignored) { }
        try { arena.close(); } catch (Throwable ignored) { }
    }
}
