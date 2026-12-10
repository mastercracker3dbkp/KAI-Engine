package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * V6.32.0 isolated Q3_K FFN-down specialization.
 *
 * One CTA owns 64 output rows.  For every 256-column Q3_K super-block the
 * activation tile is copied once to shared memory and reused by all 64 rows.
 * This specifically targets the tall FFN-down geometry (hidden x ffn) where
 * the generic All-Q kernel otherwise reloads the same activation stream per row.
 * The module shares the production CUDA context but owns only its PTX module;
 * any load/runtime failure can therefore fall back to the generic Q3_K kernel.
 */
public final class PhoenixCudaQ3KDown implements AutoCloseable {
    static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.shared .align 4 .b8 kai_q3down_x[1024];

.visible .entry kai_matvec_q3k_down_shared(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<16>;
    .reg .b16 %h<4>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<48>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1,[p_matrix];
    ld.param.u64 %rd2,[p_vector];
    ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows];
    ld.param.u32 %r2,[p_cols];

    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%tid.x;
    shl.b32 %r5,%r3,6;
    add.u32 %r6,%r5,%r4;
    setp.lt.u32 %p1,%r6,%r1;

    shr.u32 %r7,%r2,8;
    mul.lo.u32 %r8,%r7,110;
    mul.wide.u32 %rd4,%r6,%r8;
    add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000;
    mov.u32 %r9,0;
    mov.u64 %rd30,kai_q3down_x;

kai_q3down_TILE:
    setp.ge.u32 %p2,%r9,%r7;
    @%p2 bra kai_q3down_STORE;

    shl.b32 %r10,%r9,8;

    add.u32 %r11,%r10,%r4;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r4,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;

    add.u32 %r12,%r4,64;
    add.u32 %r11,%r10,%r12;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r12,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;

    add.u32 %r12,%r4,128;
    add.u32 %r11,%r10,%r12;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r12,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;

    add.u32 %r12,%r4,192;
    add.u32 %r11,%r10,%r12;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r12,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;

    bar.sync 0;
    @!%p1 bra kai_q3down_AFTER_COMPUTE;

    mul.wide.u32 %rd14,%r9,110;
    add.u64 %rd15,%rd5,%rd14;
    ld.global.u16 %h1,[%rd15+108];
    cvt.f32.f16 %f2,%h1;
    mov.u32 %r13,0;

kai_q3down_INNER:
    setp.ge.u32 %p3,%r13,256;
    @%p3 bra kai_q3down_AFTER_COMPUTE;

    shr.u32 %r14,%r13,7;
    and.b32 %r15,%r13,127;
    shr.u32 %r16,%r15,5;
    shr.u32 %r17,%r15,4;
    and.b32 %r17,%r17,1;
    and.b32 %r18,%r15,15;

    shl.b32 %r19,%r14,5;
    shl.b32 %r20,%r17,4;
    add.u32 %r19,%r19,%r20;
    add.u32 %r19,%r19,%r18;
    cvt.u64.u32 %rd16,%r19;
    add.u64 %rd17,%rd15,%rd16;
    ld.global.u8 %r21,[%rd17+32];
    shl.b32 %r22,%r16,1;
    shr.u32 %r21,%r21,%r22;
    and.b32 %r21,%r21,3;

    shl.b32 %r23,%r14,2;
    add.u32 %r23,%r23,%r16;
    mov.u32 %r24,1;
    shl.b32 %r24,%r24,%r23;
    shl.b32 %r25,%r17,4;
    add.u32 %r25,%r25,%r18;
    cvt.u64.u32 %rd18,%r25;
    add.u64 %rd19,%rd15,%rd18;
    ld.global.u8 %r26,[%rd19];
    and.b32 %r26,%r26,%r24;
    setp.eq.u32 %p4,%r26,0;
    @%p4 sub.s32 %r21,%r21,4;

    shl.b32 %r27,%r14,3;
    shl.b32 %r28,%r16,1;
    add.u32 %r27,%r27,%r28;
    add.u32 %r27,%r27,%r17;
    and.b32 %r29,%r27,3;
    shr.u32 %r30,%r27,2;
    and.b32 %r30,%r30,3;
    cvt.u64.u32 %rd20,%r29;
    add.u64 %rd21,%rd15,%rd20;
    ld.global.u8 %r31,[%rd21+96];
    add.u64 %rd22,%rd21,4;
    ld.global.u8 %r32,[%rd22+96];
    add.u64 %rd23,%rd21,8;
    ld.global.u8 %r33,[%rd23+96];

    setp.eq.u32 %p5,%r30,0;
    @%p5 bra kai_q3down_S0;
    setp.eq.u32 %p6,%r30,1;
    @%p6 bra kai_q3down_S1;
    setp.eq.u32 %p7,%r30,2;
    @%p7 bra kai_q3down_S2;
    shr.u32 %r34,%r32,4;
    and.b32 %r34,%r34,15;
    shr.u32 %r35,%r33,6;
    and.b32 %r35,%r35,3;
    bra kai_q3down_SR;
kai_q3down_S0:
    and.b32 %r34,%r31,15;
    and.b32 %r35,%r33,3;
    bra kai_q3down_SR;
kai_q3down_S1:
    and.b32 %r34,%r32,15;
    shr.u32 %r35,%r33,2;
    and.b32 %r35,%r35,3;
    bra kai_q3down_SR;
kai_q3down_S2:
    shr.u32 %r34,%r31,4;
    and.b32 %r34,%r34,15;
    shr.u32 %r35,%r33,4;
    and.b32 %r35,%r35,3;
kai_q3down_SR:
    shl.b32 %r35,%r35,4;
    or.b32 %r34,%r34,%r35;
    sub.s32 %r34,%r34,32;
    cvt.rn.f32.s32 %f3,%r34;
    cvt.rn.f32.s32 %f4,%r21;
    mul.f32 %f5,%f2,%f3;
    mul.f32 %f6,%f5,%f4;

    mul.wide.u32 %rd24,%r13,4;
    add.u64 %rd25,%rd30,%rd24;
    ld.shared.f32 %f7,[%rd25];
    fma.rn.f32 %f1,%f6,%f7,%f1;

    add.u32 %r13,%r13,1;
    bra kai_q3down_INNER;

kai_q3down_AFTER_COMPUTE:
    bar.sync 0;
    add.u32 %r9,%r9,1;
    bra kai_q3down_TILE;

kai_q3down_STORE:
    @!%p1 bra kai_q3down_DONE;
    mul.wide.u32 %rd26,%r6,4;
    add.u64 %rd27,%rd3,%rd26;
    st.global.f32 [%rd27],%f1;
kai_q3down_DONE:
    ret;
}
""";

    private final PhoenixCudaDriver cuda;
    private final MemorySegment context;
    private final Arena arena = Arena.ofShared();
    private final Params params = new Params(arena);
    private MemorySegment module;
    private MemorySegment function;
    private boolean closed;

    private PhoenixCudaQ3KDown(PhoenixCudaF32MatVec peer) throws Throwable {
        this.cuda = peer.sharedDriver();
        this.context = peer.sharedContext();
        PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q3down-open)");
        try (Arena call = Arena.ofConfined()) {
            byte[] ptx = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptxMem = call.allocate(ptx.length, 1);
            MemorySegment.copy(ptx, 0, ptxMem, ValueLayout.JAVA_BYTE, 0, ptx.length);
            MemorySegment moduleOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(moduleOut, ptxMem), "cuModuleLoadData(q3down)");
            module = moduleOut.get(ValueLayout.ADDRESS, 0);
            byte[] nameBytes = "kai_matvec_q3k_down_shared\0".getBytes(StandardCharsets.US_ASCII);
            MemorySegment name = call.allocate(nameBytes.length, 1);
            MemorySegment.copy(nameBytes, 0, name, ValueLayout.JAVA_BYTE, 0, nameBytes.length);
            MemorySegment fnOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(fnOut, module, name), "cuModuleGetFunction(q3down)");
            function = fnOut.get(ValueLayout.ADDRESS, 0);
        }
    }

    public static PhoenixCudaQ3KDown openShared(PhoenixCudaF32MatVec peer) {
        if (peer == null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        try { return new PhoenixCudaQ3KDown(peer); }
        catch (Throwable failure) { throw new IllegalStateException("CUDA Q3_K down specialization unavailable", failure); }
    }

    public synchronized void launchNoSync(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) {
        ensureOpen();
        if (matrix == null || vector == null || output == null || !matrix.resident() || !vector.resident() || !output.resident())
            throw new IllegalArgumentException("Q3 down resident buffer unavailable");
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0
                || vector.byteSize() < (long) cols * Float.BYTES
                || output.byteSize() < (long) rows * Float.BYTES)
            throw new IllegalArgumentException("Q3 down shape/buffer mismatch " + rows + "x" + cols);
        params.set(matrix.address(), vector.address(), output.address(), rows, cols);
        int block = 64, grid = (rows + block - 1) / block;
        try {
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(function, grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, params.params, MemorySegment.NULL),
                    operation == null ? "cuLaunchKernel(q3down)" : operation);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Q3 down module closed");
        try { PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q3down)"); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    private static RuntimeException propagate(Throwable failure) {
        return failure instanceof RuntimeException r ? r : new IllegalStateException(failure);
    }

    private static final class Params {
        final MemorySegment matrix, vector, output, rows, cols, params;
        Params(Arena a) {
            matrix=a.allocate(ValueLayout.JAVA_LONG); vector=a.allocate(ValueLayout.JAVA_LONG); output=a.allocate(ValueLayout.JAVA_LONG);
            rows=a.allocate(ValueLayout.JAVA_INT); cols=a.allocate(ValueLayout.JAVA_INT);
            params=a.allocate(5L * ValueLayout.ADDRESS.byteSize(), ValueLayout.ADDRESS.byteAlignment());
            params.setAtIndex(ValueLayout.ADDRESS,0,matrix); params.setAtIndex(ValueLayout.ADDRESS,1,vector);
            params.setAtIndex(ValueLayout.ADDRESS,2,output); params.setAtIndex(ValueLayout.ADDRESS,3,rows); params.setAtIndex(ValueLayout.ADDRESS,4,cols);
        }
        void set(long m,long v,long o,int r,int c) {
            matrix.set(ValueLayout.JAVA_LONG,0,m); vector.set(ValueLayout.JAVA_LONG,0,v); output.set(ValueLayout.JAVA_LONG,0,o);
            rows.set(ValueLayout.JAVA_INT,0,r); cols.set(ValueLayout.JAVA_INT,0,c);
        }
    }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        try {
            if (module != null && module != MemorySegment.NULL) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(q3down-close)");
                cuda.cuModuleUnload.invokeExact(module);
            }
        } catch (Throwable ignored) { }
        try { arena.close(); } catch (Throwable ignored) { }
    }
}
