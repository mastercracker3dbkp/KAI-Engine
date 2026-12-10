package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * CUDA/FFM backend for F32 plus packed GGUF K-quants. Matrices are uploaded
 * once to persistent CUdeviceptr allocations; no texture and no Phoenix native
 * DLL is involved. V6.32.0 keeps direct block_q4_K/block_q6_K execution, the isolated tall Q4_K
 * Gate/Up candidate and adds true Q4_K Batched-N prefill weight reuse, while preserving resident-logits
 * greedy argmax kernel so output.weight can return only a token id instead of a
 * full vocabulary D2H transfer.
 * Every candidate remains behind real-tensor numerical/performance gates.
 */
public final class PhoenixCudaF32MatVec implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_matvec_f32(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    cvt.u64.u32 %rd4, %r6;
    cvt.u64.u32 %rd5, %r2;
    mul.lo.u64 %rd6, %rd4, %rd5;
    mul.lo.u64 %rd7, %rd6, 4;
    add.u64 %rd8, %rd1, %rd7;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r7, 0;
LOOP:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra STORE;
    cvt.u64.u32 %rd9, %r7;
    mul.lo.u64 %rd10, %rd9, 4;
    add.u64 %rd11, %rd8, %rd10;
    add.u64 %rd12, %rd2, %rd10;
    ld.global.f32 %f2, [%rd11];
    ld.global.f32 %f3, [%rd12];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r7, %r7, 1;
    bra LOOP;
STORE:
    mul.lo.u64 %rd13, %rd4, 4;
    add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f1;
DONE:
    ret;
}

// V6.32.0 experimental: true batched F32 GEMM for the Qwen3-VL vision path.
// Grid X spans output rows; grid Y spans activation rows/tokens.
.visible .entry kai_matvec_f32_batch(
    .param .u64 p_matrix,
    .param .u64 p_input,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1,[p_matrix];
    ld.param.u64 %rd2,[p_input];
    ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows];
    ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r3,[p_batch];
    mov.u32 %r4,%ctaid.x;
    mov.u32 %r5,%ntid.x;
    mov.u32 %r6,%tid.x;
    mad.lo.s32 %r7,%r4,%r5,%r6;
    mov.u32 %r8,%ctaid.y;
    setp.ge.u32 %p1,%r7,%r1;
    @%p1 bra F32B_DONE;
    setp.ge.u32 %p2,%r8,%r3;
    @%p2 bra F32B_DONE;

    mul.lo.u32 %r9,%r7,%r2;
    mul.wide.u32 %rd4,%r9,4;
    add.u64 %rd5,%rd1,%rd4;
    mul.lo.u32 %r10,%r8,%r2;
    mul.wide.u32 %rd6,%r10,4;
    add.u64 %rd7,%rd2,%rd6;
    mov.f32 %f1,0f00000000;
    mov.u32 %r11,0;
F32B_LOOP:
    setp.ge.u32 %p3,%r11,%r2;
    @%p3 bra F32B_STORE;
    mul.wide.u32 %rd8,%r11,4;
    add.u64 %rd9,%rd5,%rd8;
    add.u64 %rd10,%rd7,%rd8;
    ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1;
    add.u32 %r11,%r11,1;
    bra F32B_LOOP;
F32B_STORE:
    mul.lo.u32 %r9,%r8,%r1;
    add.u32 %r9,%r9,%r7;
    mul.wide.u32 %rd11,%r9,4;
    add.u64 %rd12,%rd3,%rd11;
    st.global.f32 [%rd12],%f1;
F32B_DONE:
    ret;
}


// V6.32.0: warp-cooperative F32 Batch GEMM for vision.
// One warp computes one output row for one token; lanes stride K and reduce
// with warp shuffles.  Four rows are computed per 128-thread CTA.
.visible .entry kai_matvec_f32_batch_warp(
    .param .u64 p_matrix,
    .param .u64 p_input,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch)
{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1,[p_matrix];
    ld.param.u64 %rd2,[p_input];
    ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows];
    ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r3,[p_batch];

    mov.u32 %r4,%tid.x;
    and.b32 %r5,%r4,31;        // lane
    shr.u32 %r6,%r4,5;         // warp id in block
    mov.u32 %r7,%ntid.x;
    shr.u32 %r8,%r7,5;         // warps per block
    mov.u32 %r9,%ctaid.x;
    mad.lo.s32 %r10,%r9,%r8,%r6; // output row
    mov.u32 %r11,%ctaid.y;        // token
    setp.ge.u32 %p1,%r10,%r1;
    @%p1 bra F32W_DONE;
    setp.ge.u32 %p2,%r11,%r3;
    @%p2 bra F32W_DONE;

    mul.lo.u32 %r12,%r10,%r2;
    mul.wide.u32 %rd4,%r12,4;
    add.u64 %rd5,%rd1,%rd4;
    mul.lo.u32 %r13,%r11,%r2;
    mul.wide.u32 %rd6,%r13,4;
    add.u64 %rd7,%rd2,%rd6;

    mov.f32 %f1,0f00000000;
    mov.u32 %r14,%r5;
F32W_K:
    setp.ge.u32 %p3,%r14,%r2;
    @%p3 bra F32W_REDUCE;
    mul.wide.u32 %rd8,%r14,4;
    add.u64 %rd9,%rd5,%rd8;
    add.u64 %rd10,%rd7,%rd8;
    ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1;
    add.u32 %r14,%r14,32;
    bra F32W_K;

F32W_REDUCE:
    mov.b32 %r15,%f1;
    shfl.sync.down.b32 %r16,%r15,16,31,0xffffffff; mov.b32 %f4,%r16; add.f32 %f1,%f1,%f4;
    mov.b32 %r15,%f1;
    shfl.sync.down.b32 %r16,%r15,8,31,0xffffffff; mov.b32 %f4,%r16; add.f32 %f1,%f1,%f4;
    mov.b32 %r15,%f1;
    shfl.sync.down.b32 %r16,%r15,4,31,0xffffffff; mov.b32 %f4,%r16; add.f32 %f1,%f1,%f4;
    mov.b32 %r15,%f1;
    shfl.sync.down.b32 %r16,%r15,2,31,0xffffffff; mov.b32 %f4,%r16; add.f32 %f1,%f1,%f4;
    mov.b32 %r15,%f1;
    shfl.sync.down.b32 %r16,%r15,1,31,0xffffffff; mov.b32 %f4,%r16; add.f32 %f1,%f1,%f4;

    setp.ne.u32 %p4,%r5,0;
    @%p4 bra F32W_DONE;
    mul.lo.u32 %r17,%r11,%r1;
    add.u32 %r17,%r17,%r10;
    mul.wide.u32 %rd11,%r17,4;
    add.u64 %rd12,%rd3,%rd11;
    st.global.f32 [%rd12],%f1;
F32W_DONE:
    ret;
}

.visible .entry kai_matvec_q4k(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<8>;
    .reg .b16 %h<3>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q4_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 144;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
Q4_BLOCK:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra Q4_STORE;
    mul.wide.u32 %rd6, %r9, 144;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7];
    ld.global.u16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    add.u64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd7, 16;
    mov.u32 %r10, 0;
Q4_SUB:
    setp.ge.u32 %p3, %r10, 8;
    @%p3 bra Q4_NEXT_BLOCK;
    setp.lt.u32 %p4, %r10, 4;
    @%p4 bra Q4_SCALE_LOW;
    sub.u32 %r11, %r10, 4;
    cvt.u64.u32 %rd10, %r11;
    add.u64 %rd11, %rd8, %rd10;
    add.u64 %rd12, %rd11, 8;
    ld.global.u8 %r12, [%rd12];
    ld.global.u8 %r13, [%rd11];
    and.b32 %r14, %r12, 15;
    shr.u32 %r15, %r13, 2;
    and.b32 %r15, %r15, 48;
    or.b32 %r16, %r14, %r15;
    add.u64 %rd13, %rd11, 4;
    ld.global.u8 %r17, [%rd13];
    shr.u32 %r18, %r12, 4;
    and.b32 %r18, %r18, 15;
    shr.u32 %r19, %r17, 2;
    and.b32 %r19, %r19, 48;
    or.b32 %r20, %r18, %r19;
    bra Q4_SCALE_READY;
Q4_SCALE_LOW:
    cvt.u64.u32 %rd10, %r10;
    add.u64 %rd11, %rd8, %rd10;
    ld.global.u8 %r16, [%rd11];
    and.b32 %r16, %r16, 63;
    add.u64 %rd13, %rd11, 4;
    ld.global.u8 %r20, [%rd13];
    and.b32 %r20, %r20, 63;
Q4_SCALE_READY:
    cvt.rn.f32.u32 %f4, %r16;
    cvt.rn.f32.u32 %f5, %r20;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f3, %f5;
    shr.u32 %r21, %r10, 1;
    mul.wide.u32 %rd14, %r21, 32;
    add.u64 %rd15, %rd9, %rd14;
    and.b32 %r22, %r10, 1;
    shl.b32 %r22, %r22, 2;
    mov.u32 %r23, 0;
Q4_I:
    setp.ge.u32 %p5, %r23, 32;
    @%p5 bra Q4_NEXT_SUB;
    cvt.u64.u32 %rd16, %r23;
    add.u64 %rd17, %rd15, %rd16;
    ld.global.u8 %r11, [%rd17];
    shr.u32 %r11, %r11, %r22;
    and.b32 %r11, %r11, 15;
    cvt.rn.f32.u32 %f8, %r11;
    neg.f32 %f11, %f7;
    fma.rn.f32 %f9, %f6, %f8, %f11;
    shl.b32 %r12, %r9, 8;
    shl.b32 %r13, %r10, 5;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r23;
    mul.wide.u32 %rd18, %r12, 4;
    add.u64 %rd19, %rd2, %rd18;
    ld.global.f32 %f10, [%rd19];
    fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u32 %r23, %r23, 1;
    bra Q4_I;
Q4_NEXT_SUB:
    add.u32 %r10, %r10, 1;
    bra Q4_SUB;
Q4_NEXT_BLOCK:
    add.u32 %r9, %r9, 1;
    bra Q4_BLOCK;
Q4_STORE:
    mul.wide.u32 %rd20, %r6, 4;
    add.u64 %rd21, %rd3, %rd20;
    st.global.f32 [%rd21], %f1;
Q4_DONE:
    ret;
}


.shared .align 4 .b8 q4t_vector[14336];

.visible .entry kai_matvec_q4k_tall(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<10>;
    .reg .b16 %h<3>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    // V6.32.0 tall-matrix path: the whole 3584-float activation is loaded
    // cooperatively once per CTA and reused by 128 independent output rows.
    mov.u32 %r24, %tid.x;
    // q4t_vector is a .shared symbol. mov returns its non-generic shared-space
    // address, which is the address form required by ld.shared/st.shared.
    mov.u64 %rd22, q4t_vector;
Q4T_LOAD_X:
    setp.ge.u32 %p6, %r24, %r2;
    @%p6 bra Q4T_LOAD_DONE;
    mul.wide.u32 %rd23, %r24, 4;
    add.u64 %rd24, %rd2, %rd23;
    ld.global.f32 %f10, [%rd24];
    add.u64 %rd25, %rd22, %rd23;
    st.shared.f32 [%rd25], %f10;
    add.u32 %r24, %r24, 128;
    bra Q4T_LOAD_X;
Q4T_LOAD_DONE:
    bar.sync 0;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q4T_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 144;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
Q4T_BLOCK:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra Q4T_STORE;
    mul.wide.u32 %rd6, %r9, 144;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7];
    ld.global.u16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    add.u64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd7, 16;
    mov.u32 %r10, 0;
Q4T_SUB:
    setp.ge.u32 %p3, %r10, 8;
    @%p3 bra Q4T_NEXT_BLOCK;
    setp.lt.u32 %p4, %r10, 4;
    @%p4 bra Q4T_SCALE_LOW;
    sub.u32 %r11, %r10, 4;
    cvt.u64.u32 %rd10, %r11;
    add.u64 %rd11, %rd8, %rd10;
    add.u64 %rd12, %rd11, 8;
    ld.global.u8 %r12, [%rd12];
    ld.global.u8 %r13, [%rd11];
    and.b32 %r14, %r12, 15;
    shr.u32 %r15, %r13, 2;
    and.b32 %r15, %r15, 48;
    or.b32 %r16, %r14, %r15;
    add.u64 %rd13, %rd11, 4;
    ld.global.u8 %r17, [%rd13];
    shr.u32 %r18, %r12, 4;
    and.b32 %r18, %r18, 15;
    shr.u32 %r19, %r17, 2;
    and.b32 %r19, %r19, 48;
    or.b32 %r20, %r18, %r19;
    bra Q4T_SCALE_READY;
Q4T_SCALE_LOW:
    cvt.u64.u32 %rd10, %r10;
    add.u64 %rd11, %rd8, %rd10;
    ld.global.u8 %r16, [%rd11];
    and.b32 %r16, %r16, 63;
    add.u64 %rd13, %rd11, 4;
    ld.global.u8 %r20, [%rd13];
    and.b32 %r20, %r20, 63;
Q4T_SCALE_READY:
    cvt.rn.f32.u32 %f4, %r16;
    cvt.rn.f32.u32 %f5, %r20;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f3, %f5;
    shr.u32 %r21, %r10, 1;
    mul.wide.u32 %rd14, %r21, 32;
    add.u64 %rd15, %rd9, %rd14;
    and.b32 %r22, %r10, 1;
    shl.b32 %r22, %r22, 2;
    mov.u32 %r23, 0;
Q4T_I:
    setp.ge.u32 %p5, %r23, 32;
    @%p5 bra Q4T_NEXT_SUB;
    cvt.u64.u32 %rd16, %r23;
    add.u64 %rd17, %rd15, %rd16;
    ld.global.u8 %r11, [%rd17];
    shr.u32 %r11, %r11, %r22;
    and.b32 %r11, %r11, 15;
    cvt.rn.f32.u32 %f8, %r11;
    neg.f32 %f11, %f7;
    fma.rn.f32 %f9, %f6, %f8, %f11;
    shl.b32 %r12, %r9, 8;
    shl.b32 %r13, %r10, 5;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r23;
    mul.wide.u32 %rd18, %r12, 4;
    add.u64 %rd19, %rd22, %rd18;
    ld.shared.f32 %f10, [%rd19];
    fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u32 %r23, %r23, 1;
    bra Q4T_I;
Q4T_NEXT_SUB:
    add.u32 %r10, %r10, 1;
    bra Q4T_SUB;
Q4T_NEXT_BLOCK:
    add.u32 %r9, %r9, 1;
    bra Q4T_BLOCK;
Q4T_STORE:
    mul.wide.u32 %rd20, %r6, 4;
    add.u64 %rd21, %rd3, %rd20;
    st.global.f32 [%rd21], %f1;
Q4T_DONE:
    ret;
}


.visible .entry kai_matvec_q4k_warp(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<6>;
    .reg .b16 %h<3>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;
    mov.u32 %r8, %ctaid.x;
    mad.lo.s32 %r9, %r8, %r7, %r5;
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra Q4W_DONE;

    shr.u32 %r10, %r2, 8;
    mul.lo.u32 %r11, %r10, 144;
    mul.wide.u32 %rd4, %r9, %r11;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, %r4;
Q4W_COL:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra Q4W_REDUCE;

    shr.u32 %r13, %r12, 8;
    and.b32 %r14, %r12, 255;
    mul.wide.u32 %rd6, %r13, 144;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7];
    ld.global.u16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;

    shr.u32 %r15, %r14, 5;
    and.b32 %r16, %r14, 31;
    add.u64 %rd8, %rd7, 4;
    setp.lt.u32 %p3, %r15, 4;
    @%p3 bra Q4W_SCALE_LOW;

    sub.u32 %r17, %r15, 4;
    cvt.u64.u32 %rd9, %r17;
    add.u64 %rd10, %rd8, %rd9;
    add.u64 %rd11, %rd10, 8;
    ld.global.u8 %r18, [%rd11];
    ld.global.u8 %r19, [%rd10];
    and.b32 %r20, %r18, 15;
    shr.u32 %r21, %r19, 2;
    and.b32 %r21, %r21, 48;
    or.b32 %r22, %r20, %r21;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r23, [%rd12];
    shr.u32 %r24, %r18, 4;
    and.b32 %r24, %r24, 15;
    shr.u32 %r25, %r23, 2;
    and.b32 %r25, %r25, 48;
    or.b32 %r26, %r24, %r25;
    bra Q4W_SCALE_READY;

Q4W_SCALE_LOW:
    cvt.u64.u32 %rd9, %r15;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.u8 %r22, [%rd10];
    and.b32 %r22, %r22, 63;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r26, [%rd12];
    and.b32 %r26, %r26, 63;

Q4W_SCALE_READY:
    cvt.rn.f32.u32 %f4, %r22;
    cvt.rn.f32.u32 %f5, %r26;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f3, %f5;

    shr.u32 %r27, %r15, 1;
    mul.wide.u32 %rd13, %r27, 32;
    add.u64 %rd14, %rd7, 16;
    add.u64 %rd14, %rd14, %rd13;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd14, %rd15;
    ld.global.u8 %r28, [%rd16];
    and.b32 %r29, %r15, 1;
    shl.b32 %r29, %r29, 2;
    shr.u32 %r28, %r28, %r29;
    and.b32 %r28, %r28, 15;
    cvt.rn.f32.u32 %f8, %r28;
    neg.f32 %f11, %f7;
    fma.rn.f32 %f9, %f6, %f8, %f11;

    mul.wide.u32 %rd17, %r12, 4;
    add.u64 %rd18, %rd2, %rd17;
    ld.global.f32 %f10, [%rd18];
    fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u32 %r12, %r12, 32;
    bra Q4W_COL;

Q4W_REDUCE:
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff;
    mov.b32 %f8, %r31;
    add.f32 %f1, %f1, %f8;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff;
    mov.b32 %f8, %r31;
    add.f32 %f1, %f1, %f8;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff;
    mov.b32 %f8, %r31;
    add.f32 %f1, %f1, %f8;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff;
    mov.b32 %f8, %r31;
    add.f32 %f1, %f1, %f8;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff;
    mov.b32 %f8, %r31;
    add.f32 %f1, %f1, %f8;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q4W_DONE;
    mul.wide.u32 %rd19, %r9, 4;
    add.u64 %rd20, %rd3, %rd19;
    st.global.f32 [%rd20], %f1;
Q4W_DONE:
    ret;
}


.visible .entry kai_matvec_q4k_batch4(
    .param .u64 p_matrix,
    .param .u64 p_vectors,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch)
{
    .reg .pred %p<10>;
    .reg .b16 %h<3>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<48>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vectors];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u32 %r32, [p_batch];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;
    mov.u32 %r8, %ctaid.x;
    mad.lo.s32 %r9, %r8, %r7, %r5;
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra Q4BN_DONE;

    mov.u32 %r33, %ctaid.y;
    shl.b32 %r34, %r33, 2;
    add.u32 %r35, %r34, 1;
    add.u32 %r36, %r34, 2;
    add.u32 %r37, %r34, 3;
    setp.lt.u32 %p5, %r34, %r32;
    setp.lt.u32 %p6, %r35, %r32;
    setp.lt.u32 %p7, %r36, %r32;
    setp.lt.u32 %p8, %r37, %r32;

    shr.u32 %r10, %r2, 8;
    mul.lo.u32 %r11, %r10, 144;
    mul.wide.u32 %rd4, %r9, %r11;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.u32 %r12, %r4;
Q4BN_COL:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra Q4BN_REDUCE;

    shr.u32 %r13, %r12, 8;
    and.b32 %r14, %r12, 255;
    mul.wide.u32 %rd6, %r13, 144;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7];
    ld.global.u16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;

    shr.u32 %r15, %r14, 5;
    and.b32 %r16, %r14, 31;
    add.u64 %rd8, %rd7, 4;
    setp.lt.u32 %p3, %r15, 4;
    @%p3 bra Q4BN_SCALE_LOW;

    sub.u32 %r17, %r15, 4;
    cvt.u64.u32 %rd9, %r17;
    add.u64 %rd10, %rd8, %rd9;
    add.u64 %rd11, %rd10, 8;
    ld.global.u8 %r18, [%rd11];
    ld.global.u8 %r19, [%rd10];
    and.b32 %r20, %r18, 15;
    shr.u32 %r21, %r19, 2;
    and.b32 %r21, %r21, 48;
    or.b32 %r22, %r20, %r21;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r23, [%rd12];
    shr.u32 %r24, %r18, 4;
    and.b32 %r24, %r24, 15;
    shr.u32 %r25, %r23, 2;
    and.b32 %r25, %r25, 48;
    or.b32 %r26, %r24, %r25;
    bra Q4BN_SCALE_READY;

Q4BN_SCALE_LOW:
    cvt.u64.u32 %rd9, %r15;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.u8 %r22, [%rd10];
    and.b32 %r22, %r22, 63;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r26, [%rd12];
    and.b32 %r26, %r26, 63;

Q4BN_SCALE_READY:
    cvt.rn.f32.u32 %f4, %r22;
    cvt.rn.f32.u32 %f5, %r26;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f3, %f5;

    shr.u32 %r27, %r15, 1;
    mul.wide.u32 %rd13, %r27, 32;
    add.u64 %rd14, %rd7, 16;
    add.u64 %rd14, %rd14, %rd13;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd14, %rd15;
    ld.global.u8 %r28, [%rd16];
    and.b32 %r29, %r15, 1;
    shl.b32 %r29, %r29, 2;
    shr.u32 %r28, %r28, %r29;
    and.b32 %r28, %r28, 15;
    cvt.rn.f32.u32 %f8, %r28;
    neg.f32 %f11, %f7;
    fma.rn.f32 %f9, %f6, %f8, %f11;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mul.lo.u32 %r38, %r34, %r2;
    add.u32 %r38, %r38, %r12;
    mul.wide.u32 %rd17, %r38, 4;
    add.u64 %rd18, %rd2, %rd17;
    @%p5 ld.global.f32 %f10, [%rd18];

    mul.lo.u32 %r39, %r35, %r2;
    add.u32 %r39, %r39, %r12;
    mul.wide.u32 %rd19, %r39, 4;
    add.u64 %rd20, %rd2, %rd19;
    @%p6 ld.global.f32 %f15, [%rd20];

    mul.lo.u32 %r40, %r36, %r2;
    add.u32 %r40, %r40, %r12;
    mul.wide.u32 %rd21, %r40, 4;
    add.u64 %rd22, %rd2, %rd21;
    @%p7 ld.global.f32 %f16, [%rd22];

    mul.lo.u32 %r41, %r37, %r2;
    add.u32 %r41, %r41, %r12;
    mul.wide.u32 %rd23, %r41, 4;
    add.u64 %rd24, %rd2, %rd23;
    @%p8 ld.global.f32 %f17, [%rd24];

    fma.rn.f32 %f1, %f9, %f10, %f1;
    fma.rn.f32 %f12, %f9, %f15, %f12;
    fma.rn.f32 %f13, %f9, %f16, %f13;
    fma.rn.f32 %f14, %f9, %f17, %f14;
    add.u32 %r12, %r12, 32;
    bra Q4BN_COL;

Q4BN_REDUCE:
    mov.b32 %r42, %f1;
    shfl.sync.down.b32 %r43, %r42, 16, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f1, %f1, %f18;
    mov.b32 %r42, %f1; shfl.sync.down.b32 %r43, %r42, 8, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f1, %f1, %f18;
    mov.b32 %r42, %f1; shfl.sync.down.b32 %r43, %r42, 4, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f1, %f1, %f18;
    mov.b32 %r42, %f1; shfl.sync.down.b32 %r43, %r42, 2, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f1, %f1, %f18;
    mov.b32 %r42, %f1; shfl.sync.down.b32 %r43, %r42, 1, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f1, %f1, %f18;

    mov.b32 %r42, %f12;
    shfl.sync.down.b32 %r43, %r42, 16, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f12, %f12, %f18;
    mov.b32 %r42, %f12; shfl.sync.down.b32 %r43, %r42, 8, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f12, %f12, %f18;
    mov.b32 %r42, %f12; shfl.sync.down.b32 %r43, %r42, 4, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f12, %f12, %f18;
    mov.b32 %r42, %f12; shfl.sync.down.b32 %r43, %r42, 2, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f12, %f12, %f18;
    mov.b32 %r42, %f12; shfl.sync.down.b32 %r43, %r42, 1, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f12, %f12, %f18;

    mov.b32 %r42, %f13;
    shfl.sync.down.b32 %r43, %r42, 16, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f13, %f13, %f18;
    mov.b32 %r42, %f13; shfl.sync.down.b32 %r43, %r42, 8, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f13, %f13, %f18;
    mov.b32 %r42, %f13; shfl.sync.down.b32 %r43, %r42, 4, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f13, %f13, %f18;
    mov.b32 %r42, %f13; shfl.sync.down.b32 %r43, %r42, 2, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f13, %f13, %f18;
    mov.b32 %r42, %f13; shfl.sync.down.b32 %r43, %r42, 1, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f13, %f13, %f18;

    mov.b32 %r42, %f14;
    shfl.sync.down.b32 %r43, %r42, 16, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f14, %f14, %f18;
    mov.b32 %r42, %f14; shfl.sync.down.b32 %r43, %r42, 8, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f14, %f14, %f18;
    mov.b32 %r42, %f14; shfl.sync.down.b32 %r43, %r42, 4, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f14, %f14, %f18;
    mov.b32 %r42, %f14; shfl.sync.down.b32 %r43, %r42, 2, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f14, %f14, %f18;
    mov.b32 %r42, %f14; shfl.sync.down.b32 %r43, %r42, 1, 31, 0xffffffff;
    mov.b32 %f18, %r43; add.f32 %f14, %f14, %f18;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q4BN_DONE;

    mul.lo.u32 %r44, %r34, %r1;
    add.u32 %r44, %r44, %r9;
    mul.wide.u32 %rd25, %r44, 4;
    add.u64 %rd26, %rd3, %rd25;
    @%p5 st.global.f32 [%rd26], %f1;

    mul.lo.u32 %r45, %r35, %r1;
    add.u32 %r45, %r45, %r9;
    mul.wide.u32 %rd27, %r45, 4;
    add.u64 %rd28, %rd3, %rd27;
    @%p6 st.global.f32 [%rd28], %f12;

    mul.lo.u32 %r46, %r36, %r1;
    add.u32 %r46, %r46, %r9;
    mul.wide.u32 %rd29, %r46, 4;
    add.u64 %rd30, %rd3, %rd29;
    @%p7 st.global.f32 [%rd30], %f13;

    mul.lo.u32 %r47, %r37, %r1;
    add.u32 %r47, %r47, %r9;
    mul.wide.u32 %rd31, %r47, 4;
    add.u64 %rd32, %rd3, %rd31;
    @%p8 st.global.f32 [%rd32], %f14;
Q4BN_DONE:
    ret;
}

.visible .entry kai_matvec_q4k_batch8(
    .param .u64 p_matrix,
    .param .u64 p_vectors,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch)
{
    .reg .pred %p<16>;
    .reg .b16 %h<3>;
    .reg .b32 %r<112>;
    .reg .b64 %rd<96>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vectors];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u32 %r32, [p_batch];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;
    mov.u32 %r8, %ctaid.x;
    mad.lo.s32 %r9, %r8, %r7, %r5;
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra Q4B8_DONE;

    mov.u32 %r33, %ctaid.y;
    shl.b32 %r34, %r33, 3;
    add.u32 %r35, %r34, 1;
    add.u32 %r36, %r34, 2;
    add.u32 %r37, %r34, 3;
    add.u32 %r38, %r34, 4;
    add.u32 %r39, %r34, 5;
    add.u32 %r40, %r34, 6;
    add.u32 %r41, %r34, 7;
    setp.lt.u32 %p5, %r34, %r32;
    setp.lt.u32 %p6, %r35, %r32;
    setp.lt.u32 %p7, %r36, %r32;
    setp.lt.u32 %p8, %r37, %r32;
    setp.lt.u32 %p9, %r38, %r32;
    setp.lt.u32 %p10, %r39, %r32;
    setp.lt.u32 %p11, %r40, %r32;
    setp.lt.u32 %p12, %r41, %r32;

    shr.u32 %r10, %r2, 8;
    mul.lo.u32 %r11, %r10, 144;
    mul.wide.u32 %rd4, %r9, %r11;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.u32 %r12, %r4;
Q4B8_COL:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra Q4B8_REDUCE;

    shr.u32 %r13, %r12, 8;
    and.b32 %r14, %r12, 255;
    mul.wide.u32 %rd6, %r13, 144;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7];
    ld.global.u16 %h2, [%rd7+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;

    shr.u32 %r15, %r14, 5;
    and.b32 %r16, %r14, 31;
    add.u64 %rd8, %rd7, 4;
    setp.lt.u32 %p3, %r15, 4;
    @%p3 bra Q4B8_SCALE_LOW;

    sub.u32 %r17, %r15, 4;
    cvt.u64.u32 %rd9, %r17;
    add.u64 %rd10, %rd8, %rd9;
    add.u64 %rd11, %rd10, 8;
    ld.global.u8 %r18, [%rd11];
    ld.global.u8 %r19, [%rd10];
    and.b32 %r20, %r18, 15;
    shr.u32 %r21, %r19, 2;
    and.b32 %r21, %r21, 48;
    or.b32 %r22, %r20, %r21;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r23, [%rd12];
    shr.u32 %r24, %r18, 4;
    and.b32 %r24, %r24, 15;
    shr.u32 %r25, %r23, 2;
    and.b32 %r25, %r25, 48;
    or.b32 %r26, %r24, %r25;
    bra Q4B8_SCALE_READY;

Q4B8_SCALE_LOW:
    cvt.u64.u32 %rd9, %r15;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.u8 %r22, [%rd10];
    and.b32 %r22, %r22, 63;
    add.u64 %rd12, %rd10, 4;
    ld.global.u8 %r26, [%rd12];
    and.b32 %r26, %r26, 63;

Q4B8_SCALE_READY:
    cvt.rn.f32.u32 %f4, %r22;
    cvt.rn.f32.u32 %f5, %r26;
    mul.f32 %f6, %f2, %f4;
    mul.f32 %f7, %f3, %f5;

    shr.u32 %r27, %r15, 1;
    mul.wide.u32 %rd13, %r27, 32;
    add.u64 %rd14, %rd7, 16;
    add.u64 %rd14, %rd14, %rd13;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd14, %rd15;
    ld.global.u8 %r28, [%rd16];
    and.b32 %r29, %r15, 1;
    shl.b32 %r29, %r29, 2;
    shr.u32 %r28, %r28, %r29;
    and.b32 %r28, %r28, 15;
    cvt.rn.f32.u32 %f8, %r28;
    neg.f32 %f11, %f7;
    fma.rn.f32 %f9, %f6, %f8, %f11;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.f32 %f25, 0f00000000;
    mov.f32 %f26, 0f00000000;
    mul.lo.u32 %r50, %r34, %r2;
    add.u32 %r50, %r50, %r12;
    mul.wide.u32 %rd33, %r50, 4;
    add.u64 %rd34, %rd2, %rd33;
    @%p5 ld.global.f32 %f10, [%rd34];

    mul.lo.u32 %r51, %r35, %r2;
    add.u32 %r51, %r51, %r12;
    mul.wide.u32 %rd35, %r51, 4;
    add.u64 %rd36, %rd2, %rd35;
    @%p6 ld.global.f32 %f15, [%rd36];

    mul.lo.u32 %r52, %r36, %r2;
    add.u32 %r52, %r52, %r12;
    mul.wide.u32 %rd37, %r52, 4;
    add.u64 %rd38, %rd2, %rd37;
    @%p7 ld.global.f32 %f16, [%rd38];

    mul.lo.u32 %r53, %r37, %r2;
    add.u32 %r53, %r53, %r12;
    mul.wide.u32 %rd39, %r53, 4;
    add.u64 %rd40, %rd2, %rd39;
    @%p8 ld.global.f32 %f17, [%rd40];

    mul.lo.u32 %r54, %r38, %r2;
    add.u32 %r54, %r54, %r12;
    mul.wide.u32 %rd41, %r54, 4;
    add.u64 %rd42, %rd2, %rd41;
    @%p9 ld.global.f32 %f23, [%rd42];

    mul.lo.u32 %r55, %r39, %r2;
    add.u32 %r55, %r55, %r12;
    mul.wide.u32 %rd43, %r55, 4;
    add.u64 %rd44, %rd2, %rd43;
    @%p10 ld.global.f32 %f24, [%rd44];

    mul.lo.u32 %r56, %r40, %r2;
    add.u32 %r56, %r56, %r12;
    mul.wide.u32 %rd45, %r56, 4;
    add.u64 %rd46, %rd2, %rd45;
    @%p11 ld.global.f32 %f25, [%rd46];

    mul.lo.u32 %r57, %r41, %r2;
    add.u32 %r57, %r57, %r12;
    mul.wide.u32 %rd47, %r57, 4;
    add.u64 %rd48, %rd2, %rd47;
    @%p12 ld.global.f32 %f26, [%rd48];

    fma.rn.f32 %f1, %f9, %f10, %f1;
    fma.rn.f32 %f12, %f9, %f15, %f12;
    fma.rn.f32 %f13, %f9, %f16, %f13;
    fma.rn.f32 %f14, %f9, %f17, %f14;
    fma.rn.f32 %f19, %f9, %f23, %f19;
    fma.rn.f32 %f20, %f9, %f24, %f20;
    fma.rn.f32 %f21, %f9, %f25, %f21;
    fma.rn.f32 %f22, %f9, %f26, %f22;
    add.u32 %r12, %r12, 32;
    bra Q4B8_COL;

Q4B8_REDUCE:
    mov.b32 %r70, %f1;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f1, %f1, %f30;
    mov.b32 %r70, %f1;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f1, %f1, %f30;
    mov.b32 %r70, %f1;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f1, %f1, %f30;
    mov.b32 %r70, %f1;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f1, %f1, %f30;
    mov.b32 %r70, %f1;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f1, %f1, %f30;

    mov.b32 %r70, %f12;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f12, %f12, %f30;
    mov.b32 %r70, %f12;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f12, %f12, %f30;
    mov.b32 %r70, %f12;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f12, %f12, %f30;
    mov.b32 %r70, %f12;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f12, %f12, %f30;
    mov.b32 %r70, %f12;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f12, %f12, %f30;

    mov.b32 %r70, %f13;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f13, %f13, %f30;
    mov.b32 %r70, %f13;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f13, %f13, %f30;
    mov.b32 %r70, %f13;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f13, %f13, %f30;
    mov.b32 %r70, %f13;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f13, %f13, %f30;
    mov.b32 %r70, %f13;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f13, %f13, %f30;

    mov.b32 %r70, %f14;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f14, %f14, %f30;
    mov.b32 %r70, %f14;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f14, %f14, %f30;
    mov.b32 %r70, %f14;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f14, %f14, %f30;
    mov.b32 %r70, %f14;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f14, %f14, %f30;
    mov.b32 %r70, %f14;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f14, %f14, %f30;

    mov.b32 %r70, %f19;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f19, %f19, %f30;
    mov.b32 %r70, %f19;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f19, %f19, %f30;
    mov.b32 %r70, %f19;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f19, %f19, %f30;
    mov.b32 %r70, %f19;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f19, %f19, %f30;
    mov.b32 %r70, %f19;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f19, %f19, %f30;

    mov.b32 %r70, %f20;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f20, %f20, %f30;
    mov.b32 %r70, %f20;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f20, %f20, %f30;
    mov.b32 %r70, %f20;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f20, %f20, %f30;
    mov.b32 %r70, %f20;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f20, %f20, %f30;
    mov.b32 %r70, %f20;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f20, %f20, %f30;

    mov.b32 %r70, %f21;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f21, %f21, %f30;
    mov.b32 %r70, %f21;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f21, %f21, %f30;
    mov.b32 %r70, %f21;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f21, %f21, %f30;
    mov.b32 %r70, %f21;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f21, %f21, %f30;
    mov.b32 %r70, %f21;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f21, %f21, %f30;

    mov.b32 %r70, %f22;
    shfl.sync.down.b32 %r71, %r70, 16, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f22, %f22, %f30;
    mov.b32 %r70, %f22;
    shfl.sync.down.b32 %r71, %r70, 8, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f22, %f22, %f30;
    mov.b32 %r70, %f22;
    shfl.sync.down.b32 %r71, %r70, 4, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f22, %f22, %f30;
    mov.b32 %r70, %f22;
    shfl.sync.down.b32 %r71, %r70, 2, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f22, %f22, %f30;
    mov.b32 %r70, %f22;
    shfl.sync.down.b32 %r71, %r70, 1, 31, 0xffffffff;
    mov.b32 %f30, %r71; add.f32 %f22, %f22, %f30;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q4B8_DONE;

    mul.lo.u32 %r80, %r34, %r1;
    add.u32 %r80, %r80, %r9;
    mul.wide.u32 %rd60, %r80, 4;
    add.u64 %rd61, %rd3, %rd60;
    @%p5 st.global.f32 [%rd61], %f1;

    mul.lo.u32 %r81, %r35, %r1;
    add.u32 %r81, %r81, %r9;
    mul.wide.u32 %rd62, %r81, 4;
    add.u64 %rd63, %rd3, %rd62;
    @%p6 st.global.f32 [%rd63], %f12;

    mul.lo.u32 %r82, %r36, %r1;
    add.u32 %r82, %r82, %r9;
    mul.wide.u32 %rd64, %r82, 4;
    add.u64 %rd65, %rd3, %rd64;
    @%p7 st.global.f32 [%rd65], %f13;

    mul.lo.u32 %r83, %r37, %r1;
    add.u32 %r83, %r83, %r9;
    mul.wide.u32 %rd66, %r83, 4;
    add.u64 %rd67, %rd3, %rd66;
    @%p8 st.global.f32 [%rd67], %f14;

    mul.lo.u32 %r84, %r38, %r1;
    add.u32 %r84, %r84, %r9;
    mul.wide.u32 %rd68, %r84, 4;
    add.u64 %rd69, %rd3, %rd68;
    @%p9 st.global.f32 [%rd69], %f19;

    mul.lo.u32 %r85, %r39, %r1;
    add.u32 %r85, %r85, %r9;
    mul.wide.u32 %rd70, %r85, 4;
    add.u64 %rd71, %rd3, %rd70;
    @%p10 st.global.f32 [%rd71], %f20;

    mul.lo.u32 %r86, %r40, %r1;
    add.u32 %r86, %r86, %r9;
    mul.wide.u32 %rd72, %r86, 4;
    add.u64 %rd73, %rd3, %rd72;
    @%p11 st.global.f32 [%rd73], %f21;

    mul.lo.u32 %r87, %r41, %r1;
    add.u32 %r87, %r87, %r9;
    mul.wide.u32 %rd74, %r87, 4;
    add.u64 %rd75, %rd3, %rd74;
    @%p12 st.global.f32 [%rd75], %f22;

Q4B8_DONE:
    ret;
}

.visible .entry kai_matvec_q6k(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra Q6_DONE;

    shr.u32 %r7, %r2, 8;
    mul.lo.u32 %r8, %r7, 210;
    mul.wide.u32 %rd4, %r6, %r8;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
Q6_BLOCK:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra Q6_STORE;
    mul.wide.u32 %rd6, %r9, 210;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7+208];
    cvt.f32.f16 %f2, %h1;
    mov.u32 %r10, 0;
Q6_I:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra Q6_NEXT_BLOCK;

    shr.u32 %r11, %r10, 5;
    and.b32 %r12, %r10, 31;
    shr.u32 %r13, %r11, 2;
    mul.lo.u32 %r14, %r13, 64;
    and.b32 %r15, %r11, 1;
    shl.b32 %r15, %r15, 5;
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, %r12;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd9, %rd7, %rd8;
    ld.global.u8 %r16, [%rd9];
    shr.u32 %r17, %r11, 1;
    and.b32 %r17, %r17, 1;
    shl.b32 %r17, %r17, 2;
    shr.u32 %r18, %r16, %r17;
    and.b32 %r18, %r18, 15;

    mul.lo.u32 %r19, %r13, 32;
    add.u32 %r19, %r19, %r12;
    add.u32 %r19, %r19, 128;
    cvt.u64.u32 %rd10, %r19;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.u8 %r20, [%rd11];
    and.b32 %r21, %r11, 3;
    shl.b32 %r21, %r21, 1;
    shr.u32 %r20, %r20, %r21;
    and.b32 %r20, %r20, 3;
    shl.b32 %r20, %r20, 4;
    or.b32 %r22, %r18, %r20;
    sub.s32 %r22, %r22, 32;

    shr.u32 %r23, %r10, 4;
    add.u32 %r24, %r23, 192;
    cvt.u64.u32 %rd12, %r24;
    add.u64 %rd13, %rd7, %rd12;
    ld.global.u8 %r25, [%rd13];
    shl.b32 %r25, %r25, 24;
    shr.s32 %r25, %r25, 24;
    cvt.rn.f32.s32 %f3, %r25;
    cvt.rn.f32.s32 %f4, %r22;
    mul.f32 %f5, %f2, %f3;
    mul.f32 %f5, %f5, %f4;

    shl.b32 %r26, %r9, 8;
    add.u32 %r26, %r26, %r10;
    mul.wide.u32 %rd14, %r26, 4;
    add.u64 %rd15, %rd2, %rd14;
    ld.global.f32 %f6, [%rd15];
    fma.rn.f32 %f1, %f5, %f6, %f1;
    add.u32 %r10, %r10, 1;
    bra Q6_I;
Q6_NEXT_BLOCK:
    add.u32 %r9, %r9, 1;
    bra Q6_BLOCK;
Q6_STORE:
    mul.wide.u32 %rd16, %r6, 4;
    add.u64 %rd17, %rd3, %rd16;
    st.global.f32 [%rd17], %f1;
Q6_DONE:
    ret;
}

.visible .entry kai_matvec_q6k_warp(
    .param .u64 p_matrix,
    .param .u64 p_vector,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols)
{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vector];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;
    mov.u32 %r8, %ctaid.x;
    mad.lo.s32 %r9, %r8, %r7, %r5;
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra Q6W_DONE;

    shr.u32 %r10, %r2, 8;
    mul.lo.u32 %r11, %r10, 210;
    mul.wide.u32 %rd4, %r9, %r11;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, %r4;
Q6W_COL:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra Q6W_REDUCE;

    shr.u32 %r13, %r12, 8;
    and.b32 %r14, %r12, 255;
    mul.wide.u32 %rd6, %r13, 210;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7+208];
    cvt.f32.f16 %f2, %h1;

    shr.u32 %r15, %r14, 5;
    and.b32 %r16, %r14, 31;
    shr.u32 %r17, %r15, 2;
    mul.lo.u32 %r18, %r17, 64;
    and.b32 %r19, %r15, 1;
    shl.b32 %r19, %r19, 5;
    add.u32 %r18, %r18, %r19;
    add.u32 %r18, %r18, %r16;
    cvt.u64.u32 %rd8, %r18;
    add.u64 %rd9, %rd7, %rd8;
    ld.global.u8 %r20, [%rd9];
    shr.u32 %r21, %r15, 1;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 2;
    shr.u32 %r22, %r20, %r21;
    and.b32 %r22, %r22, 15;

    mul.lo.u32 %r23, %r17, 32;
    add.u32 %r23, %r23, %r16;
    add.u32 %r23, %r23, 128;
    cvt.u64.u32 %rd10, %r23;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.u8 %r24, [%rd11];
    and.b32 %r25, %r15, 3;
    shl.b32 %r25, %r25, 1;
    shr.u32 %r24, %r24, %r25;
    and.b32 %r24, %r24, 3;
    shl.b32 %r24, %r24, 4;
    or.b32 %r26, %r22, %r24;
    sub.s32 %r26, %r26, 32;

    shr.u32 %r27, %r14, 4;
    add.u32 %r28, %r27, 192;
    cvt.u64.u32 %rd12, %r28;
    add.u64 %rd13, %rd7, %rd12;
    ld.global.u8 %r29, [%rd13];
    shl.b32 %r29, %r29, 24;
    shr.s32 %r29, %r29, 24;
    cvt.rn.f32.s32 %f3, %r29;
    cvt.rn.f32.s32 %f4, %r26;
    mul.f32 %f5, %f2, %f3;
    mul.f32 %f5, %f5, %f4;

    mul.wide.u32 %rd14, %r12, 4;
    add.u64 %rd15, %rd2, %rd14;
    ld.global.f32 %f6, [%rd15];
    fma.rn.f32 %f1, %f5, %f6, %f1;
    add.u32 %r12, %r12, 32;
    bra Q6W_COL;

Q6W_REDUCE:
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff;
    mov.b32 %f7, %r31;
    add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff;
    mov.b32 %f7, %r31;
    add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff;
    mov.b32 %f7, %r31;
    add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff;
    mov.b32 %f7, %r31;
    add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff;
    mov.b32 %f7, %r31;
    add.f32 %f1, %f1, %f7;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra Q6W_DONE;
    mul.wide.u32 %rd16, %r9, 4;
    add.u64 %rd17, %rd3, %rd16;
    st.global.f32 [%rd17], %f1;
Q6W_DONE:
    ret;
}


.visible .entry kai_matvec_q6k_batch4(
    .param .u64 p_matrix,
    .param .u64 p_vectors,
    .param .u64 p_output,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch)
{
    .reg .pred %p<10>;
    .reg .b16 %h<2>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<48>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [p_matrix];
    ld.param.u64 %rd2, [p_vectors];
    ld.param.u64 %rd3, [p_output];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u32 %r32, [p_batch];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;
    mov.u32 %r8, %ctaid.x;
    mad.lo.s32 %r9, %r8, %r7, %r5;
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra Q6BN_DONE;

    mov.u32 %r33, %ctaid.y;
    shl.b32 %r34, %r33, 2;
    add.u32 %r35, %r34, 1;
    add.u32 %r36, %r34, 2;
    add.u32 %r37, %r34, 3;
    setp.lt.u32 %p5, %r34, %r32;
    setp.lt.u32 %p6, %r35, %r32;
    setp.lt.u32 %p7, %r36, %r32;
    setp.lt.u32 %p8, %r37, %r32;

    shr.u32 %r10, %r2, 8;
    mul.lo.u32 %r11, %r10, 210;
    mul.wide.u32 %rd4, %r9, %r11;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.u32 %r12, %r4;
Q6BN_COL:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra Q6BN_REDUCE;

    shr.u32 %r13, %r12, 8;
    and.b32 %r14, %r12, 255;
    mul.wide.u32 %rd6, %r13, 210;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u16 %h1, [%rd7+208];
    cvt.f32.f16 %f2, %h1;

    shr.u32 %r15, %r14, 5;
    and.b32 %r16, %r14, 31;
    shr.u32 %r17, %r15, 2;
    mul.lo.u32 %r18, %r17, 64;
    and.b32 %r19, %r15, 1;
    shl.b32 %r19, %r19, 5;
    add.u32 %r18, %r18, %r19;
    add.u32 %r18, %r18, %r16;
    cvt.u64.u32 %rd8, %r18;
    add.u64 %rd9, %rd7, %rd8;
    ld.global.u8 %r20, [%rd9];
    shr.u32 %r21, %r15, 1;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 2;
    shr.u32 %r22, %r20, %r21;
    and.b32 %r22, %r22, 15;

    mul.lo.u32 %r23, %r17, 32;
    add.u32 %r23, %r23, %r16;
    add.u32 %r23, %r23, 128;
    cvt.u64.u32 %rd10, %r23;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.u8 %r24, [%rd11];
    and.b32 %r25, %r15, 3;
    shl.b32 %r25, %r25, 1;
    shr.u32 %r24, %r24, %r25;
    and.b32 %r24, %r24, 3;
    shl.b32 %r24, %r24, 4;
    or.b32 %r26, %r22, %r24;
    sub.s32 %r26, %r26, 32;

    shr.u32 %r27, %r14, 4;
    add.u32 %r28, %r27, 192;
    cvt.u64.u32 %rd12, %r28;
    add.u64 %rd13, %rd7, %rd12;
    ld.global.u8 %r29, [%rd13];
    shl.b32 %r29, %r29, 24;
    shr.s32 %r29, %r29, 24;
    cvt.rn.f32.s32 %f3, %r29;
    cvt.rn.f32.s32 %f4, %r26;
    mul.f32 %f5, %f2, %f3;
    mul.f32 %f5, %f5, %f4;

    mul.lo.u32 %r40, %r34, %r2;
    add.u32 %r40, %r40, %r12;
    mul.wide.u32 %rd20, %r40, 4;
    add.u64 %rd21, %rd2, %rd20;
    @%p5 ld.global.f32 %f6, [%rd21];
    @%p5 fma.rn.f32 %f1, %f5, %f6, %f1;

    mul.lo.u32 %r41, %r35, %r2;
    add.u32 %r41, %r41, %r12;
    mul.wide.u32 %rd22, %r41, 4;
    add.u64 %rd23, %rd2, %rd22;
    @%p6 ld.global.f32 %f8, [%rd23];
    @%p6 fma.rn.f32 %f12, %f5, %f8, %f12;

    mul.lo.u32 %r42, %r36, %r2;
    add.u32 %r42, %r42, %r12;
    mul.wide.u32 %rd24, %r42, 4;
    add.u64 %rd25, %rd2, %rd24;
    @%p7 ld.global.f32 %f9, [%rd25];
    @%p7 fma.rn.f32 %f13, %f5, %f9, %f13;

    mul.lo.u32 %r43, %r37, %r2;
    add.u32 %r43, %r43, %r12;
    mul.wide.u32 %rd26, %r43, 4;
    add.u64 %rd27, %rd2, %rd26;
    @%p8 ld.global.f32 %f10, [%rd27];
    @%p8 fma.rn.f32 %f14, %f5, %f10, %f14;

    add.u32 %r12, %r12, 32;
    bra Q6BN_COL;

Q6BN_REDUCE:
    mov.b32 %r30, %f1;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1; shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1; shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1; shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f1, %f1, %f7;
    mov.b32 %r30, %f1; shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f1, %f1, %f7;

    mov.b32 %r30, %f12;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f12, %f12, %f7;
    mov.b32 %r30, %f12; shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f12, %f12, %f7;
    mov.b32 %r30, %f12; shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f12, %f12, %f7;
    mov.b32 %r30, %f12; shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f12, %f12, %f7;
    mov.b32 %r30, %f12; shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f12, %f12, %f7;

    mov.b32 %r30, %f13;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f13, %f13, %f7;
    mov.b32 %r30, %f13; shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f13, %f13, %f7;
    mov.b32 %r30, %f13; shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f13, %f13, %f7;
    mov.b32 %r30, %f13; shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f13, %f13, %f7;
    mov.b32 %r30, %f13; shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f13, %f13, %f7;

    mov.b32 %r30, %f14;
    shfl.sync.down.b32 %r31, %r30, 16, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f14, %f14, %f7;
    mov.b32 %r30, %f14; shfl.sync.down.b32 %r31, %r30, 8, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f14, %f14, %f7;
    mov.b32 %r30, %f14; shfl.sync.down.b32 %r31, %r30, 4, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f14, %f14, %f7;
    mov.b32 %r30, %f14; shfl.sync.down.b32 %r31, %r30, 2, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f14, %f14, %f7;
    mov.b32 %r30, %f14; shfl.sync.down.b32 %r31, %r30, 1, 31, 0xffffffff; mov.b32 %f7, %r31; add.f32 %f14, %f14, %f7;

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra Q6BN_DONE;
    mul.lo.u32 %r44, %r34, %r1; add.u32 %r44, %r44, %r9; mul.wide.u32 %rd28, %r44, 4; add.u64 %rd29, %rd3, %rd28; @%p5 st.global.f32 [%rd29], %f1;
    mul.lo.u32 %r45, %r35, %r1; add.u32 %r45, %r45, %r9; mul.wide.u32 %rd30, %r45, 4; add.u64 %rd31, %rd3, %rd30; @%p6 st.global.f32 [%rd31], %f12;
    mul.lo.u32 %r46, %r36, %r1; add.u32 %r46, %r46, %r9; mul.wide.u32 %rd32, %r46, 4; add.u64 %rd33, %rd3, %rd32; @%p7 st.global.f32 [%rd33], %f13;
    mul.lo.u32 %r47, %r37, %r1; add.u32 %r47, %r47, %r9; mul.wide.u32 %rd34, %r47, 4; add.u64 %rd35, %rd3, %rd34; @%p8 st.global.f32 [%rd35], %f14;
Q6BN_DONE:
    ret;
}


.visible .entry kai_silu_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_gate];
    ld.param.u64 %rd2,[p_up];
    ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x;
    mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1;
    @%p1 bra FFN_SILU_DONE;
    mul.wide.u32 %rd4,%r5,4;
    add.u64 %rd5,%rd1,%rd4;
    add.u64 %rd6,%rd2,%rd4;
    add.u64 %rd7,%rd3,%rd4;
    ld.global.f32 %f1,[%rd5];
    ld.global.f32 %f2,[%rd6];
    neg.f32 %f3,%f1;
    mul.f32 %f3,%f3,0f3FB8AA3B;
    ex2.approx.f32 %f4,%f3;
    add.f32 %f5,%f4,0f3F800000;
    rcp.approx.f32 %f6,%f5;
    mul.f32 %f7,%f1,%f6;
    mul.f32 %f8,%f7,%f2;
    st.global.f32 [%rd7],%f8;
FFN_SILU_DONE:
    ret;
}

.shared .align 4 .b8 argmax_values[1024];
.shared .align 4 .b8 argmax_indices[1024];
.visible .entry kai_argmax_f32(
    .param .u64 p_input,
    .param .u64 p_index,
    .param .u32 p_n)
{
    .reg .pred %p<8>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_input];
    ld.param.u64 %rd2, [p_index];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u64 %rd3, argmax_values;
    mov.u64 %rd4, argmax_indices;
    mov.f32 %f1, 0fFF7FFFFF;
    mov.u32 %r4, 0xffffffff;
    mov.u32 %r5, %r2;
ARGMAX_SCAN:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ARGMAX_SCAN_DONE;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    setp.gt.f32 %p2, %f2, %f1;
    @%p2 bra ARGMAX_UPDATE;
    setp.ne.f32 %p3, %f2, %f1;
    @%p3 bra ARGMAX_NEXT;
    setp.lt.u32 %p4, %r5, %r4;
    @!%p4 bra ARGMAX_NEXT;
ARGMAX_UPDATE:
    mov.f32 %f1, %f2;
    mov.u32 %r4, %r5;
ARGMAX_NEXT:
    add.u32 %r5, %r5, %r3;
    bra ARGMAX_SCAN;
ARGMAX_SCAN_DONE:
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd3, %rd7;
    add.u64 %rd9, %rd4, %rd7;
    st.shared.f32 [%rd8], %f1;
    st.shared.u32 [%rd9], %r4;
    bar.sync 0;
    mov.u32 %r6, 128;
ARGMAX_REDUCE:
    setp.eq.u32 %p5, %r6, 0;
    @%p5 bra ARGMAX_REDUCED;
    setp.ge.u32 %p6, %r2, %r6;
    @%p6 bra ARGMAX_REDUCE_SKIP;
    add.u32 %r7, %r2, %r6;
    mul.wide.u32 %rd10, %r7, 4;
    add.u64 %rd5, %rd3, %rd10;
    add.u64 %rd6, %rd4, %rd10;
    ld.shared.f32 %f2, [%rd8];
    ld.shared.u32 %r8, [%rd9];
    ld.shared.f32 %f3, [%rd5];
    ld.shared.u32 %r9, [%rd6];
    setp.gt.f32 %p2, %f3, %f2;
    @%p2 bra ARGMAX_REDUCE_UPDATE;
    setp.ne.f32 %p3, %f3, %f2;
    @%p3 bra ARGMAX_REDUCE_SKIP;
    setp.lt.u32 %p4, %r9, %r8;
    @!%p4 bra ARGMAX_REDUCE_SKIP;
ARGMAX_REDUCE_UPDATE:
    st.shared.f32 [%rd8], %f3;
    st.shared.u32 [%rd9], %r9;
ARGMAX_REDUCE_SKIP:
    bar.sync 0;
    shr.u32 %r6, %r6, 1;
    bra ARGMAX_REDUCE;
ARGMAX_REDUCED:
    setp.ne.u32 %p7, %r2, 0;
    @%p7 bra ARGMAX_DONE;
    ld.shared.u32 %r10, [%rd4];
    st.global.u32 [%rd2], %r10;
ARGMAX_DONE:
    ret;
}

// V6.32.0 Kokoro: direct F32 Conv1D over channel-major activations.
// One CUDA thread computes one [out_channel,time] sample.
.visible .entry kai_kokoro_conv1d_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_out,
    .param .u32 p_in, .param .u32 p_outc, .param .u32 p_inpg,
    .param .u32 p_k, .param .u32 p_t, .param .u32 p_outt,
    .param .u32 p_stride, .param .u32 p_pad, .param .u32 p_dilation, .param .u32 p_groups)
{
    .reg .pred %p<8>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1,[p_x];
    ld.param.u64 %rd2,[p_w];
    ld.param.u64 %rd3,[p_b];
    ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_in];
    ld.param.u32 %r2,[p_outc];
    ld.param.u32 %r3,[p_inpg];
    ld.param.u32 %r4,[p_k];
    ld.param.u32 %r5,[p_t];
    ld.param.u32 %r6,[p_outt];
    ld.param.u32 %r7,[p_stride];
    ld.param.u32 %r8,[p_pad];
    ld.param.u32 %r9,[p_dilation];
    ld.param.u32 %r10,[p_groups];

    mov.u32 %r11,%ctaid.x;
    mov.u32 %r12,%ntid.x;
    mov.u32 %r13,%tid.x;
    mad.lo.s32 %r14,%r11,%r12,%r13;
    mul.lo.u32 %r15,%r2,%r6;
    setp.ge.u32 %p1,%r14,%r15;
    @%p1 bra KCV_DONE;

    div.u32 %r16,%r14,%r6;       // oc
    rem.u32 %r17,%r14,%r6;       // ot
    div.u32 %r18,%r2,%r10;       // out/group
    div.u32 %r19,%r16,%r18;      // group
    mul.lo.u32 %r20,%r19,%r3;    // input-channel base

    mov.f32 %f1,0f00000000;
    setp.eq.u64 %p2,%rd3,0;
    @%p2 bra KCV_BIAS_DONE;
    mul.wide.u32 %rd5,%r16,4;
    add.u64 %rd6,%rd3,%rd5;
    ld.global.f32 %f1,[%rd6];
KCV_BIAS_DONE:
    mov.u32 %r21,0;               // local input channel
KCV_IC:
    setp.ge.u32 %p3,%r21,%r3;
    @%p3 bra KCV_STORE;
    add.u32 %r22,%r20,%r21;       // absolute input channel
    mul.lo.u32 %r23,%r22,%r5;     // x channel base
    mul.lo.u32 %r24,%r16,%r3;
    add.u32 %r24,%r24,%r21;
    mul.lo.u32 %r24,%r24,%r4;     // weight base
    mov.u32 %r25,0;
KCV_K:
    setp.ge.u32 %p4,%r25,%r4;
    @%p4 bra KCV_NEXT_IC;
    mul.lo.u32 %r26,%r17,%r7;
    sub.s32 %r26,%r26,%r8;
    mad.lo.s32 %r26,%r25,%r9,%r26; // ix
    setp.lt.s32 %p5,%r26,0;
    @%p5 bra KCV_NEXT_K;
    setp.ge.s32 %p6,%r26,%r5;
    @%p6 bra KCV_NEXT_K;
    add.u32 %r27,%r23,%r26;
    add.u32 %r28,%r24,%r25;
    mul.wide.u32 %rd7,%r27,4;
    mul.wide.u32 %rd8,%r28,4;
    add.u64 %rd9,%rd1,%rd7;
    add.u64 %rd10,%rd2,%rd8;
    ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1;
KCV_NEXT_K:
    add.u32 %r25,%r25,1;
    bra KCV_K;
KCV_NEXT_IC:
    add.u32 %r21,%r21,1;
    bra KCV_IC;
KCV_STORE:
    mul.wide.u32 %rd11,%r14,4;
    add.u64 %rd12,%rd4,%rd11;
    st.global.f32 [%rd12],%f1;
KCV_DONE:
    ret;
}

// V6.32.0 Kokoro: direct F32 ConvTranspose1D.
// One CUDA thread owns one [out_channel,time] sample, so there are no atomics.
.visible .entry kai_kokoro_convt1d_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_out,
    .param .u32 p_in, .param .u32 p_outpg, .param .u32 p_k,
    .param .u32 p_t, .param .u32 p_outt, .param .u32 p_stride,
    .param .u32 p_pad, .param .u32 p_dilation, .param .u32 p_groups)
{
    .reg .pred %p<9>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1,[p_x];
    ld.param.u64 %rd2,[p_w];
    ld.param.u64 %rd3,[p_b];
    ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_in];
    ld.param.u32 %r2,[p_outpg];
    ld.param.u32 %r3,[p_k];
    ld.param.u32 %r4,[p_t];
    ld.param.u32 %r5,[p_outt];
    ld.param.u32 %r6,[p_stride];
    ld.param.u32 %r7,[p_pad];
    ld.param.u32 %r8,[p_dilation];
    ld.param.u32 %r9,[p_groups];

    mov.u32 %r10,%ctaid.x;
    mov.u32 %r11,%ntid.x;
    mov.u32 %r12,%tid.x;
    mad.lo.s32 %r13,%r10,%r11,%r12;
    mul.lo.u32 %r14,%r2,%r9;       // total out channels
    mul.lo.u32 %r15,%r14,%r5;
    setp.ge.u32 %p1,%r13,%r15;
    @%p1 bra KCT_DONE;

    div.u32 %r16,%r13,%r5;         // oc
    rem.u32 %r17,%r13,%r5;         // ot
    div.u32 %r18,%r16,%r2;         // group
    rem.u32 %r19,%r16,%r2;         // local oc
    div.u32 %r20,%r1,%r9;          // in/group
    mul.lo.u32 %r21,%r18,%r20;     // ic base

    mov.f32 %f1,0f00000000;
    setp.eq.u64 %p2,%rd3,0;
    @%p2 bra KCT_BIAS_DONE;
    mul.wide.u32 %rd5,%r16,4;
    add.u64 %rd6,%rd3,%rd5;
    ld.global.f32 %f1,[%rd6];
KCT_BIAS_DONE:
    mov.u32 %r22,0;                 // local ic
KCT_IC:
    setp.ge.u32 %p3,%r22,%r20;
    @%p3 bra KCT_STORE;
    add.u32 %r23,%r21,%r22;         // absolute ic
    mul.lo.u32 %r24,%r23,%r4;       // x channel base
    mul.lo.u32 %r25,%r23,%r2;
    add.u32 %r25,%r25,%r19;
    mul.lo.u32 %r25,%r25,%r3;       // weight base
    mov.u32 %r26,0;
KCT_K:
    setp.ge.u32 %p4,%r26,%r3;
    @%p4 bra KCT_NEXT_IC;
    // temp = ot + pad - q*dilation
    mul.lo.u32 %r28,%r26,%r8;
    add.s32 %r27,%r17,%r7;
    sub.s32 %r27,%r27,%r28;
    setp.lt.s32 %p5,%r27,0;
    @%p5 bra KCT_NEXT_K;
    rem.s32 %r29,%r27,%r6;
    setp.ne.s32 %p6,%r29,0;
    @%p6 bra KCT_NEXT_K;
    div.s32 %r30,%r27,%r6;          // tt
    setp.ge.s32 %p7,%r30,%r4;
    @%p7 bra KCT_NEXT_K;
    add.u32 %r31,%r24,%r30;
    add.u32 %r28,%r25,%r26;
    mul.wide.u32 %rd7,%r31,4;
    mul.wide.u32 %rd8,%r28,4;
    add.u64 %rd9,%rd1,%rd7;
    add.u64 %rd10,%rd2,%rd8;
    ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1;
KCT_NEXT_K:
    add.u32 %r26,%r26,1;
    bra KCT_K;
KCT_NEXT_IC:
    add.u32 %r22,%r22,1;
    bra KCT_IC;
KCT_STORE:
    mul.wide.u32 %rd11,%r13,4;
    add.u64 %rd12,%rd4,%rd11;
    st.global.f32 [%rd12],%f1;
KCT_DONE:
    ret;
}

""";

    private final PhoenixCudaDriver cuda;
    private final Arena arena = Arena.ofShared();
    private MemorySegment context;
    private MemorySegment module;
    private MemorySegment function;
    private MemorySegment f32BatchFunction;
    private MemorySegment f32BatchWarpFunction;
    private MemorySegment kokoroConv1dFunction;
    private MemorySegment kokoroConvTranspose1dFunction;
    private MemorySegment q4kFunction;
    private MemorySegment q4kWarpFunction;
    private MemorySegment q4kBatch4Function;
    private MemorySegment q4kBatch8Function;
    private MemorySegment q4kTallFunction;
    private MemorySegment q6kFunction;
    private MemorySegment q6kWarpFunction;
    private MemorySegment q6kBatch4Function;
    private MemorySegment siluMulFunction;
    private MemorySegment argmaxFunction;

    // V6.32.0: persistent kernel-parameter storage for the hot FFN chain.
    // Reusing these blocks avoids Arena.ofConfined() + scalar allocations on
    // every decoder layer/token while preserving the same CUDA kernels.
    private final HotMatvecParams hotFfnGateParams = new HotMatvecParams(arena);
    private final HotMatvecParams hotFfnUpParams = new HotMatvecParams(arena);
    private final HotMatvecParams hotFfnDownParams = new HotMatvecParams(arena);
    // V6.32.0: dedicated persistent launch parameters for resident Attention-O.
    // O is consumed immediately by the composed residual/RMSNorm/FFN chain on
    // the same default stream, so no host synchronization is required here.
    private final HotMatvecParams hotAttnOParams = new HotMatvecParams(arena);
    private final HotSiluParams hotFfnSiluParams = new HotSiluParams(arena);
    private boolean closed;

    private PhoenixCudaF32MatVec(PhoenixCudaDriver cuda) throws Throwable {
        this.cuda = cuda;
        PhoenixCudaDriver.check((int) cuda.cuInit.invokeExact(0), "cuInit");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_INT);
            PhoenixCudaDriver.check((int) cuda.cuDeviceGet.invokeExact(deviceOut, 0), "cuDeviceGet");
            int device = deviceOut.get(ValueLayout.JAVA_INT, 0);
            MemorySegment contextOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuCtxCreate.invokeExact(contextOut, 0, device), "cuCtxCreate");
            context = contextOut.get(ValueLayout.ADDRESS, 0);

            byte[] ptxBytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptx = call.allocate(ptxBytes.length, 1);
            MemorySegment.copy(ptxBytes, 0, ptx, ValueLayout.JAVA_BYTE, 0, ptxBytes.length);
            MemorySegment moduleOut = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(moduleOut, ptx), "cuModuleLoadData(PTX)");
            module = moduleOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment functionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment name = call.allocateFrom("kai_matvec_f32");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    functionOut, module, name), "cuModuleGetFunction");
            function = functionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment f32BatchFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment f32BatchName = call.allocateFrom("kai_matvec_f32_batch");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    f32BatchFunctionOut, module, f32BatchName), "cuModuleGetFunction(f32-batch)");
            f32BatchFunction = f32BatchFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment f32BatchWarpFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment f32BatchWarpName = call.allocateFrom("kai_matvec_f32_batch_warp");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    f32BatchWarpFunctionOut, module, f32BatchWarpName), "cuModuleGetFunction(f32-batch-warp)");
            f32BatchWarpFunction = f32BatchWarpFunctionOut.get(ValueLayout.ADDRESS, 0);

            MemorySegment kokoroConv1dOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment kokoroConv1dName = call.allocateFrom("kai_kokoro_conv1d_f32");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    kokoroConv1dOut, module, kokoroConv1dName), "cuModuleGetFunction(kokoro-conv1d)");
            kokoroConv1dFunction = kokoroConv1dOut.get(ValueLayout.ADDRESS, 0);

            MemorySegment kokoroConvTOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment kokoroConvTName = call.allocateFrom("kai_kokoro_convt1d_f32");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    kokoroConvTOut, module, kokoroConvTName), "cuModuleGetFunction(kokoro-convt1d)");
            kokoroConvTranspose1dFunction = kokoroConvTOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q4kFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q4kName = call.allocateFrom("kai_matvec_q4k");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q4kFunctionOut, module, q4kName), "cuModuleGetFunction(q4k)");
            q4kFunction = q4kFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q4kWarpFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q4kWarpName = call.allocateFrom("kai_matvec_q4k_warp");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q4kWarpFunctionOut, module, q4kWarpName), "cuModuleGetFunction(q4k-warp)");
            q4kWarpFunction = q4kWarpFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q4kBatch4FunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q4kBatch4Name = call.allocateFrom("kai_matvec_q4k_batch4");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q4kBatch4FunctionOut, module, q4kBatch4Name), "cuModuleGetFunction(q4k-batch4)");
            q4kBatch4Function = q4kBatch4FunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q4kBatch8FunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q4kBatch8Name = call.allocateFrom("kai_matvec_q4k_batch8");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q4kBatch8FunctionOut, module, q4kBatch8Name), "cuModuleGetFunction(q4k-batch8)");
            q4kBatch8Function = q4kBatch8FunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q4kTallFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q4kTallName = call.allocateFrom("kai_matvec_q4k_tall");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q4kTallFunctionOut, module, q4kTallName), "cuModuleGetFunction(q4k-tall)");
            q4kTallFunction = q4kTallFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q6kFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q6kName = call.allocateFrom("kai_matvec_q6k");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q6kFunctionOut, module, q6kName), "cuModuleGetFunction(q6k)");
            q6kFunction = q6kFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q6kWarpFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q6kWarpName = call.allocateFrom("kai_matvec_q6k_warp");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q6kWarpFunctionOut, module, q6kWarpName), "cuModuleGetFunction(q6k-warp)");
            q6kWarpFunction = q6kWarpFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment q6kBatch4FunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment q6kBatch4Name = call.allocateFrom("kai_matvec_q6k_batch4");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    q6kBatch4FunctionOut, module, q6kBatch4Name), "cuModuleGetFunction(q6k-batch4)");
            q6kBatch4Function = q6kBatch4FunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment siluMulFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment siluMulName = call.allocateFrom("kai_silu_mul_f32");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    siluMulFunctionOut, module, siluMulName), "cuModuleGetFunction(silu-mul)");
            siluMulFunction = siluMulFunctionOut.get(ValueLayout.ADDRESS, 0);
            MemorySegment argmaxFunctionOut = call.allocate(ValueLayout.ADDRESS);
            MemorySegment argmaxName = call.allocateFrom("kai_argmax_f32");
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                    argmaxFunctionOut, module, argmaxName), "cuModuleGetFunction(argmax)");
            argmaxFunction = argmaxFunctionOut.get(ValueLayout.ADDRESS, 0);
        }
    }

    public static PhoenixCudaF32MatVec open() {
        PhoenixCudaDriver driver = null;
        try {
            driver = PhoenixCudaDriver.open();
            return new PhoenixCudaF32MatVec(driver);
        } catch (Throwable failure) {
            if (driver != null) try { driver.close(); } catch (Throwable ignored) { }
            throw new IllegalStateException("CUDA/FFM backend unavailable", failure);
        }
    }

    /** V6.32.0 package bridge: production primitive packs may load their PTX
     * into this exact CUDA context.  The peer must never destroy the context or
     * driver; ownership remains with this MatVec session. */
    PhoenixCudaDriver sharedDriver() {
        ensureOpen();
        return cuda;
    }

    MemorySegment sharedContext() {
        ensureOpen();
        return context;
    }

    public String deviceName() {
        ensureOpen();
        try (Arena call = Arena.ofConfined()) {
            MemorySegment name = call.allocate(256, 1);
            PhoenixCudaDriver.check((int) cuda.cuDeviceGetName.invokeExact(name, 256, 0), "cuDeviceGetName");
            return name.getString(0);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 CUDA-event timing surface for real resident-chain autotuning. */
    public PhoenixCudaEventTimer newEventTimer() {
        ensureOpen();
        return new PhoenixCudaEventTimer(cuda);
    }

    public int driverVersion() {
        ensureOpen();
        try (Arena call = Arena.ofConfined()) {
            MemorySegment out = call.allocate(ValueLayout.JAVA_INT);
            PhoenixCudaDriver.check((int) cuda.cuDriverGetVersion.invokeExact(out), "cuDriverGetVersion");
            return out.get(ValueLayout.JAVA_INT, 0);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public PhoenixCudaBuffer upload(float[] values) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) values.length, Float.BYTES);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(deviceOut, bytes), "cuMemAlloc");
            long device = deviceOut.get(ValueLayout.JAVA_LONG, 0);
            try {
                PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(device, host, bytes), "cuMemcpyHtoD");
                return new PhoenixCudaBuffer(this, device, bytes);
            } catch (Throwable failure) {
                free(device);
                throw failure;
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public PhoenixCudaBuffer upload(byte[] values) {
        ensureOpen();
        long bytes = values.length;
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocateFrom(ValueLayout.JAVA_BYTE, values);
            MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(deviceOut, bytes), "cuMemAlloc(q4k)");
            long device = deviceOut.get(ValueLayout.JAVA_LONG, 0);
            try {
                PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(device, host, bytes), "cuMemcpyHtoD(q4k)");
                return new PhoenixCudaBuffer(this, device, bytes);
            } catch (Throwable failure) {
                free(device);
                throw failure;
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public PhoenixCudaBuffer upload(MemorySegment values) {
        ensureOpen();
        if (values == null || values.byteSize() <= 0L) {
            throw new IllegalArgumentException("CUDA upload requires a non-empty MemorySegment");
        }
        long bytes = values.byteSize();
        try (Arena call = Arena.ofConfined()) {
            MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(deviceOut, bytes), "cuMemAlloc(segment)");
            long device = deviceOut.get(ValueLayout.JAVA_LONG, 0);
            try {
                PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(device, values, bytes),
                        "cuMemcpyHtoD(segment)");
                return new PhoenixCudaBuffer(this, device, bytes);
            } catch (Throwable failure) {
                free(device);
                throw failure;
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /**
     * V6.32.0 zero-copy bridge for a device allocation owned by another CUDA
     * component in the same production context. Closing the returned handle only
     * invalidates the alias; it never frees the underlying allocation.
     */
    public PhoenixCudaBuffer aliasExternal(long deviceAddress, long bytes) {
        ensureOpen();
        if (deviceAddress == 0L || bytes <= 0L) {
            throw new IllegalArgumentException("CUDA external alias requires a live device address");
        }
        return new PhoenixCudaBuffer(this, deviceAddress, bytes, false);
    }

    /** V6.32.0 uninitialized device allocation for batch/shadow workspaces. */
    public PhoenixCudaBuffer allocateFloats(int elements) {
        ensureOpen();
        if (elements <= 0) throw new IllegalArgumentException("CUDA float allocation requires elements > 0");
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(deviceOut, bytes), "cuMemAlloc(f32-workspace)");
            return new PhoenixCudaBuffer(this, deviceOut.get(ValueLayout.JAVA_LONG, 0), bytes);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public enum BatchKernel { SERIAL, WARP, TALL }

    public record BatchProjectionResult(float[][] outputs, double h2dMs, double kernelMs,
            double d2hMs, double totalMs, int vectors, boolean synchronizedEachLaunch) {
        public BatchProjectionResult {
            if (outputs == null || vectors <= 0 || outputs.length != vectors)
                throw new IllegalArgumentException("invalid CUDA batch projection result");
        }
    }

    /**
     * V6.32.0 shadow prefill primitive: queues all vectors for one matrix and
     * synchronizes once (or once per launch for the A/B control). This is a
     * genuine multi-vector GPU batch over resident GGUF weights, but is not yet
     * labeled a full GEMM/pre-fill authority path.
     */
    public BatchProjectionResult matvecQ4KBatch(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors, BatchKernel mode, boolean synchronizeEachLaunch) {
        if (mode == BatchKernel.TALL && cols != 3584)
            throw new IllegalArgumentException("Q4 tall batch requires cols=3584");
        MemorySegment kernel = switch (mode) {
            case SERIAL -> q4kFunction;
            case WARP -> q4kWarpFunction;
            case TALL -> q4kTallFunction;
        };
        return batchProjection(matrix, rows, cols, vectors, kernel, mode == BatchKernel.WARP,
                true, synchronizeEachLaunch, "q4k-batch-" + mode.name().toLowerCase());
    }

    /**
     * V6.32.0 true Q4_K Batched-N prefill kernel. One warp owns one output row
     * and each decoded Q4 weight is reused across up to four prompt vectors.
     * grid.y tiles arbitrary N in groups of four, so N=9 decodes each weight
     * three times instead of nine independent GEMV decodes.
     */
    public BatchProjectionResult matvecQ4KBatchNReuse4(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors) {
        ensureOpen();
        if (vectors == null || vectors.length == 0) throw new IllegalArgumentException("CUDA Q4 Batched-N needs vectors");
        if ((cols & 255) != 0) throw new IllegalArgumentException("CUDA Q4 Batched-N cols must be Q4_K aligned");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 144L));
        if (matrix == null || matrix.byteSize() < packedBytes) throw new IllegalArgumentException("CUDA Q4 Batched-N matrix mismatch");
        float[] flat = new float[Math.multiplyExact(vectors.length, cols)];
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols) throw new IllegalArgumentException("CUDA Q4 Batched-N vector width mismatch");
            System.arraycopy(vectors[b], 0, flat, b * cols, cols);
        }
        long totalStart = System.nanoTime();
        long stage = System.nanoTime();
        try (PhoenixCudaBuffer input = upload(flat);
             PhoenixCudaBuffer output = allocateFloats(Math.multiplyExact(vectors.length, rows))) {
            double h2dMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            launchQ4KBatchNReuse4(matrix, rows, cols, vectors.length, input, output);
            double kernelMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            float[] flatOut = download(output, Math.multiplyExact(vectors.length, rows));
            double d2hMs = (System.nanoTime() - stage) / 1_000_000.0;
            float[][] outputs = new float[vectors.length][rows];
            for (int b = 0; b < vectors.length; b++) System.arraycopy(flatOut, b * rows, outputs[b], 0, rows);
            return new BatchProjectionResult(outputs, h2dMs, kernelMs, d2hMs,
                    (System.nanoTime() - totalStart) / 1_000_000.0, vectors.length, false);
        }
    }

    /** Low-level persistent-buffer form used by the production prefill runtime. */
    public void launchQ4KBatchNReuse4(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        ensureOpen();
        if (batch <= 0 || (cols & 255) != 0) throw new IllegalArgumentException("CUDA Q4 Batched-N shape mismatch");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 144L));
        long inputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, cols), Float.BYTES);
        long outputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, rows), Float.BYTES);
        if (matrix == null || matrix.byteSize() < packedBytes || input == null || input.byteSize() < inputBytes
                || output == null || output.byteSize() < outputBytes) {
            throw new IllegalArgumentException("CUDA Q4 Batched-N persistent buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            int block = 128;
            int rowsPerBlock = block / 32;
            int gridX = (rows + rowsPerBlock - 1) / rowsPerBlock;
            int gridY = (batch + 3) / 4;
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarInt(call, batch));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(q4kBatch4Function,
                    gridX, gridY, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                    "cuLaunchKernel(q4k-batchN-reuse4)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(q4k-batchN-reuse4)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 Q4_K Batched-N candidate, tile=8. */
    public BatchProjectionResult matvecQ4KBatchNReuse8(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors) {
        ensureOpen();
        if (vectors == null || vectors.length == 0) throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 needs vectors");
        if ((cols & 255) != 0) throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 cols must be Q4_K aligned");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 144L));
        if (matrix == null || matrix.byteSize() < packedBytes) throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 matrix mismatch");
        float[] flat = new float[Math.multiplyExact(vectors.length, cols)];
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols) throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 vector width mismatch");
            System.arraycopy(vectors[b], 0, flat, b * cols, cols);
        }
        long totalStart = System.nanoTime();
        long stage = System.nanoTime();
        try (PhoenixCudaBuffer input = upload(flat);
             PhoenixCudaBuffer output = allocateFloats(Math.multiplyExact(vectors.length, rows))) {
            double h2dMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            launchQ4KBatchNReuse8(matrix, rows, cols, vectors.length, input, output);
            double kernelMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            float[] flatOut = download(output, Math.multiplyExact(vectors.length, rows));
            double d2hMs = (System.nanoTime() - stage) / 1_000_000.0;
            float[][] outputs = new float[vectors.length][rows];
            for (int b = 0; b < vectors.length; b++) System.arraycopy(flatOut, b * rows, outputs[b], 0, rows);
            return new BatchProjectionResult(outputs, h2dMs, kernelMs, d2hMs,
                    (System.nanoTime() - totalStart) / 1_000_000.0, vectors.length, false);
        }
    }

    public void launchQ4KBatchNReuse8(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        ensureOpen();
        if (batch <= 0 || (cols & 255) != 0) throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 shape mismatch");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 144L));
        long inputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, cols), Float.BYTES);
        long outputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, rows), Float.BYTES);
        if (matrix == null || matrix.byteSize() < packedBytes || input == null || input.byteSize() < inputBytes
                || output == null || output.byteSize() < outputBytes) {
            throw new IllegalArgumentException("CUDA Q4 Batched-N tile8 persistent buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            int block = 128;
            int rowsPerBlock = block / 32;
            int gridX = (rows + rowsPerBlock - 1) / rowsPerBlock;
            int gridY = (batch + 7) / 8;
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarInt(call, batch));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(q4kBatch8Function,
                    gridX, gridY, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                    "cuLaunchKernel(q4k-batchN-reuse8)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(q4k-batchN-reuse8)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 grouped-prefill helper: queue Q4 BatchN tile4 without a host/device fence. */
    public void launchQ4KBatchNReuse4NoSync(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        launchQ4KBatchNNoSync(q4kBatch4Function, 4, matrix, rows, cols, batch, input, output,
                "cuLaunchKernel(q4k-batchN-reuse4-nosync)");
    }

    /** V6.32.0 grouped-prefill helper: queue Q4 BatchN tile8 without a host/device fence. */
    public void launchQ4KBatchNReuse8NoSync(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        launchQ4KBatchNNoSync(q4kBatch8Function, 8, matrix, rows, cols, batch, input, output,
                "cuLaunchKernel(q4k-batchN-reuse8-nosync)");
    }

    private void launchQ4KBatchNNoSync(MemorySegment kernel, int tile, PhoenixCudaBuffer matrix,
            int rows, int cols, int batch, PhoenixCudaBuffer input, PhoenixCudaBuffer output, String op) {
        ensureOpen();
        if (batch <= 0 || (cols & 255) != 0) throw new IllegalArgumentException("CUDA Q4 Batched-N no-sync shape mismatch");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 144L));
        long inputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, cols), Float.BYTES);
        long outputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, rows), Float.BYTES);
        if (matrix == null || matrix.byteSize() < packedBytes || input == null || input.byteSize() < inputBytes
                || output == null || output.byteSize() < outputBytes) {
            throw new IllegalArgumentException("CUDA Q4 Batched-N no-sync persistent buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            int block = 128;
            int rowsPerBlock = block / 32;
            int gridX = (rows + rowsPerBlock - 1) / rowsPerBlock;
            int gridY = (batch + tile - 1) / tile;
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarInt(call, batch));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    gridX, gridY, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL), op);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** Explicit single fence for grouped prefill submissions queued on the default stream. */
    public void synchronizeDefaultStream(String reason) {
        ensureOpen();
        try {
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(" + reason + ")");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 true Q6_K Batched-N prefill kernel, tile=4. */
    public BatchProjectionResult matvecQ6KBatchNReuse4(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors) {
        ensureOpen();
        if (vectors == null || vectors.length == 0) throw new IllegalArgumentException("CUDA Q6 Batched-N needs vectors");
        if ((cols & 255) != 0) throw new IllegalArgumentException("CUDA Q6 Batched-N cols must be Q6_K aligned");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 210L));
        if (matrix == null || matrix.byteSize() < packedBytes) throw new IllegalArgumentException("CUDA Q6 Batched-N matrix mismatch");
        float[] flat = new float[Math.multiplyExact(vectors.length, cols)];
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols) throw new IllegalArgumentException("CUDA Q6 Batched-N vector width mismatch");
            System.arraycopy(vectors[b], 0, flat, b * cols, cols);
        }
        long totalStart = System.nanoTime();
        long stage = System.nanoTime();
        try (PhoenixCudaBuffer input = upload(flat);
             PhoenixCudaBuffer output = allocateFloats(Math.multiplyExact(vectors.length, rows))) {
            double h2dMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            launchQ6KBatchNReuse4(matrix, rows, cols, vectors.length, input, output);
            double kernelMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            float[] flatOut = download(output, Math.multiplyExact(vectors.length, rows));
            double d2hMs = (System.nanoTime() - stage) / 1_000_000.0;
            float[][] outputs = new float[vectors.length][rows];
            for (int b = 0; b < vectors.length; b++) System.arraycopy(flatOut, b * rows, outputs[b], 0, rows);
            return new BatchProjectionResult(outputs, h2dMs, kernelMs, d2hMs,
                    (System.nanoTime() - totalStart) / 1_000_000.0, vectors.length, false);
        }
    }

    public void launchQ6KBatchNReuse4(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        launchQ6KBatchNReuse4Internal(matrix, rows, cols, batch, input, output, true);
    }

    /** V6.32.0 resident prefill variant: enqueue Q6 BatchN on the shared default stream without a host fence. */
    public void launchQ6KBatchNReuse4NoSync(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        launchQ6KBatchNReuse4Internal(matrix, rows, cols, batch, input, output, false);
    }

    private void launchQ6KBatchNReuse4Internal(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output, boolean synchronize) {
        ensureOpen();
        if (batch <= 0 || (cols & 255) != 0) throw new IllegalArgumentException("CUDA Q6 Batched-N shape mismatch");
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, 210L));
        long inputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, cols), Float.BYTES);
        long outputBytes = Math.multiplyExact(Math.multiplyExact((long) batch, rows), Float.BYTES);
        if (matrix == null || matrix.byteSize() < packedBytes || input == null || input.byteSize() < inputBytes
                || output == null || output.byteSize() < outputBytes) {
            throw new IllegalArgumentException("CUDA Q6 Batched-N persistent buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            int block = 128;
            int rowsPerBlock = block / 32;
            int gridX = (rows + rowsPerBlock - 1) / rowsPerBlock;
            int gridY = (batch + 3) / 4;
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarInt(call, batch));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(q6kBatch4Function,
                    gridX, gridY, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                    "cuLaunchKernel(q6k-batchN-reuse4" + (synchronize ? "" : "-nosync") + ")");
            if (synchronize) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                        "cuCtxSynchronize(q6k-batchN-reuse4)");
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public BatchProjectionResult matvecQ6KBatch(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors, BatchKernel mode, boolean synchronizeEachLaunch) {
        if (mode == BatchKernel.TALL) throw new IllegalArgumentException("Q6 has no tall batch kernel");
        MemorySegment kernel = mode == BatchKernel.WARP ? q6kWarpFunction : q6kFunction;
        return batchProjection(matrix, rows, cols, vectors, kernel, mode == BatchKernel.WARP,
                false, synchronizeEachLaunch, "q6k-batch-" + mode.name().toLowerCase());
    }

    private BatchProjectionResult batchProjection(PhoenixCudaBuffer matrix, int rows, int cols,
            float[][] vectors, MemorySegment kernel, boolean warpPerRow, boolean q4,
            boolean synchronizeEachLaunch, String operation) {
        ensureOpen();
        if (vectors == null || vectors.length == 0) throw new IllegalArgumentException("CUDA batch needs vectors");
        float[] flat = new float[Math.multiplyExact(vectors.length, cols)];
        for (int b = 0; b < vectors.length; b++) {
            if (vectors[b] == null || vectors[b].length != cols) throw new IllegalArgumentException("CUDA batch vector width mismatch");
            System.arraycopy(vectors[b], 0, flat, b * cols, cols);
        }
        long packedBytes = Math.multiplyExact((long) rows, Math.multiplyExact((long) cols / 256L, q4 ? 144L : 210L));
        if ((cols & 255) != 0 || matrix.byteSize() < packedBytes) throw new IllegalArgumentException("CUDA batch matrix mismatch");
        long totalStart = System.nanoTime();
        long stage = System.nanoTime();
        try (PhoenixCudaBuffer input = upload(flat); PhoenixCudaBuffer output = allocateFloats(Math.multiplyExact(vectors.length, rows))) {
            double h2dMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            try (Arena call = Arena.ofConfined()) {
                int block = 128;
                int grid = warpPerRow ? (rows + (block / 32) - 1) / (block / 32) : (rows + block - 1) / block;
                for (int b = 0; b < vectors.length; b++) {
                    long vectorAddress = input.address() + (long) b * cols * Float.BYTES;
                    long outputAddress = output.address() + (long) b * rows * Float.BYTES;
                    MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
                    params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
                    params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, vectorAddress));
                    params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, outputAddress));
                    params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
                    params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
                    PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                            grid, 1, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                            "cuLaunchKernel(" + operation + ")");
                    if (synchronizeEachLaunch) {
                        PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                                "cuCtxSynchronize(" + operation + "-each)");
                    }
                }
                if (!synchronizeEachLaunch) {
                    PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                            "cuCtxSynchronize(" + operation + "-batch)");
                }
            } catch (Throwable failure) {
                throw propagate(failure);
            }
            double kernelMs = (System.nanoTime() - stage) / 1_000_000.0;
            stage = System.nanoTime();
            float[] flatOut = download(output, Math.multiplyExact(vectors.length, rows));
            double d2hMs = (System.nanoTime() - stage) / 1_000_000.0;
            float[][] outputs = new float[vectors.length][rows];
            for (int b = 0; b < vectors.length; b++) System.arraycopy(flatOut, b * rows, outputs[b], 0, rows);
            return new BatchProjectionResult(outputs, h2dMs, kernelMs, d2hMs,
                    (System.nanoTime() - totalStart) / 1_000_000.0, vectors.length, synchronizeEachLaunch);
        }
    }

    public void matvecQ4K(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ4K(matrix, rows, cols, vector, output);
        launch(q4kFunction, matrix, rows, cols, vector, output, "cuLaunchKernel(q4k)");
    }

    /** V6.32.0: four warps per block, one cooperative warp per Q4_K output row. */
    public void matvecQ4KWarp(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ4K(matrix, rows, cols, vector, output);
        launchWarpPerRow(q4kWarpFunction, matrix, rows, cols, vector, output,
                "cuLaunchKernel(q4k-warp)");
    }

    /**
     * V6.32.0 tall-matrix candidate. One 128-thread CTA cooperatively stages the
     * 3584-float activation in shared memory, then each thread owns one output row.
     */
    public void matvecQ4KTall(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ4KTall(matrix, rows, cols, vector, output);
        launch(q4kTallFunction, matrix, rows, cols, vector, output,
                "cuLaunchKernel(q4k-tall)");
    }

    /**
     * Gate/Up dual-dispatch candidate. The activation buffer is shared by both
     * launches and one context synchronization covers the pair. This intentionally
     * avoids changing model math while removing one launch synchronization boundary.
     */
    public void matvecQ4KPair(PhoenixCudaBuffer matrixA, PhoenixCudaBuffer matrixB,
            int rows, int cols, PhoenixCudaBuffer vector,
            PhoenixCudaBuffer outputA, PhoenixCudaBuffer outputB, boolean tall) {
        if (tall) {
            validateQ4KTall(matrixA, rows, cols, vector, outputA);
            validateQ4KTall(matrixB, rows, cols, vector, outputB);
        } else {
            validateQ4K(matrixA, rows, cols, vector, outputA);
            validateQ4K(matrixB, rows, cols, vector, outputB);
        }
        launchPairSameVector(tall ? q4kTallFunction : q4kFunction,
                matrixA, matrixB, rows, cols, vector, outputA, outputB,
                tall ? "cuLaunchKernel(q4k-tall-pair)" : "cuLaunchKernel(q4k-serial-pair)");
    }

    private void validateQ4K(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        ensureOpen();
        long packedBytes = Math.multiplyExact((long) rows,
                Math.multiplyExact((long) cols / 256L, 144L));
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0
                || matrix.byteSize() < packedBytes
                || vector.byteSize() < (long) cols * Float.BYTES
                || output.byteSize() < (long) rows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA Q4_K MATVEC shape/buffer mismatch");
        }
    }

    private void validateQ4KTall(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ4K(matrix, rows, cols, vector, output);
        if (cols != 3584) {
            throw new IllegalArgumentException(
                    "CUDA Q4_K tall kernel currently requires cols=3584, got " + cols);
        }
    }

    public void matvecQ6K(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ6K(matrix, rows, cols, vector, output);
        launch(q6kFunction, matrix, rows, cols, vector, output, "cuLaunchKernel(q6k)");
    }

    /** V6.32.0: four warps per block, one cooperative warp per output row. */
    public void matvecQ6KWarp(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        validateQ6K(matrix, rows, cols, vector, output);
        launchWarpPerRow(q6kWarpFunction, matrix, rows, cols, vector, output,
                "cuLaunchKernel(q6k-warp)");
    }

    private void validateQ6K(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        ensureOpen();
        long packedBytes = Math.multiplyExact((long) rows,
                Math.multiplyExact((long) cols / 256L, 210L));
        if (rows <= 0 || cols <= 0 || (cols & 255) != 0
                || matrix.byteSize() < packedBytes
                || vector.byteSize() < (long) cols * Float.BYTES
                || output.byteSize() < (long) rows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA Q6_K MATVEC shape/buffer mismatch");
        }
    }

    public void matvec(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        ensureOpen();
        if (rows <= 0 || cols <= 0
                || matrix.byteSize() < (long) rows * cols * Float.BYTES
                || vector.byteSize() < (long) cols * Float.BYTES
                || output.byteSize() < (long) rows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA F32 MATVEC shape/buffer mismatch");
        }
        launch(function, matrix, rows, cols, vector, output, "cuLaunchKernel(f32)");
    }

    /**
     * V6.32.0 experimental Qwen3-VL vision primitive. Executes M independent
     * F32 matrix-vector products as one 2D CUDA launch: [M,K] x [N,K]^T -> [M,N].
     * Matrix/input/output remain device-resident for the duration of the call;
     * the caller chooses the host boundary.
     */
    public void matvecF32Batch(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        matvecF32BatchKernel(matrix, rows, cols, batch, input, output, false, true);
    }

    /** V6.32.0 warp-cooperative vision GEMM. */
    public void matvecF32BatchWarp(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        matvecF32BatchKernel(matrix, rows, cols, batch, input, output, true, true);
    }

    /** V6.32.0 resident-chain serial launch; synchronization is owned by caller. */
    public void matvecF32BatchNoSync(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        matvecF32BatchKernel(matrix, rows, cols, batch, input, output, false, false);
    }

    /** V6.32.0 resident-chain warp launch; synchronization is owned by caller. */
    public void matvecF32BatchWarpNoSync(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output) {
        matvecF32BatchKernel(matrix, rows, cols, batch, input, output, true, false);
    }

    private void matvecF32BatchKernel(PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer input, PhoenixCudaBuffer output, boolean warp, boolean synchronize) {
        ensureOpen();
        if (rows <= 0 || cols <= 0 || batch <= 0
                || matrix == null || matrix.byteSize() < (long) rows * cols * Float.BYTES
                || input == null || input.byteSize() < (long) batch * cols * Float.BYTES
                || output == null || output.byteSize() < (long) batch * rows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA F32 Batch GEMM shape/buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarInt(call, batch));
            int block = 128;
            int gridX = warp ? (rows + 3) / 4 : (rows + block - 1) / block;
            MemorySegment kernel = warp ? f32BatchWarpFunction : f32BatchFunction;
            String label = warp ? "f32-batch-warp" : "f32-batch";
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    gridX, batch, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                    "cuLaunchKernel(" + label + ")");
            if (synchronize) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                        "cuCtxSynchronize(" + label + ")");
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /**
     * Direct Kokoro Conv1D. Activations and weights use channel-major
     * contiguous F32 layout; bias may be null. This compatibility entry point
     * preserves the historical one-launch/one-sync behavior.
     */
    public void kokoroConv1dF32(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outChannels, int inPerGroup, int kernel,
            int inputTime, int outputTime, int stride, int pad, int dilation, int groups) {
        kokoroConv1dF32Kernel(x, w, bias, out, inChannels, outChannels, inPerGroup, kernel,
                inputTime, outputTime, stride, pad, dilation, groups, true);
    }

    /**
     * v6.43.0 resident Kokoro Conv1D. Queues the kernel on the current default
     * stream and deliberately does not synchronize. The caller owns the next
     * synchronization/host boundary, allowing several Kokoro operations to keep
     * their activations resident in VRAM.
     */
    public void kokoroConv1dF32NoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outChannels, int inPerGroup, int kernel,
            int inputTime, int outputTime, int stride, int pad, int dilation, int groups) {
        kokoroConv1dF32Kernel(x, w, bias, out, inChannels, outChannels, inPerGroup, kernel,
                inputTime, outputTime, stride, pad, dilation, groups, false);
    }

    private void kokoroConv1dF32Kernel(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outChannels, int inPerGroup, int kernel,
            int inputTime, int outputTime, int stride, int pad, int dilation, int groups,
            boolean synchronize) {
        ensureOpen();
        if (inChannels <= 0 || outChannels <= 0 || inPerGroup <= 0 || kernel <= 0
                || inputTime <= 0 || outputTime <= 0 || stride <= 0 || dilation <= 0 || groups <= 0
                || x == null || w == null || out == null
                || x.byteSize() < (long) inChannels * inputTime * Float.BYTES
                || w.byteSize() < (long) outChannels * inPerGroup * kernel * Float.BYTES
                || out.byteSize() < (long) outChannels * outputTime * Float.BYTES
                || (bias != null && bias.byteSize() < (long) outChannels * Float.BYTES)) {
            throw new IllegalArgumentException("CUDA Kokoro Conv1D shape/buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 14);
            params.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address()));
            params.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,w.address()));
            params.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,bias==null?0L:bias.address()));
            params.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,out.address()));
            params.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,inChannels));
            params.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,outChannels));
            params.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,inPerGroup));
            params.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,kernel));
            params.setAtIndex(ValueLayout.ADDRESS,8,scalarInt(call,inputTime));
            params.setAtIndex(ValueLayout.ADDRESS,9,scalarInt(call,outputTime));
            params.setAtIndex(ValueLayout.ADDRESS,10,scalarInt(call,stride));
            params.setAtIndex(ValueLayout.ADDRESS,11,scalarInt(call,pad));
            params.setAtIndex(ValueLayout.ADDRESS,12,scalarInt(call,dilation));
            params.setAtIndex(ValueLayout.ADDRESS,13,scalarInt(call,groups));
            int block=128,total=Math.multiplyExact(outChannels,outputTime),grid=(total+block-1)/block;
            String suffix = synchronize ? "" : "-nosync";
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kokoroConv1dFunction,
                    grid,1,1,block,1,1,0,MemorySegment.NULL,params,MemorySegment.NULL),
                    "cuLaunchKernel(kokoro-conv1d" + suffix + ")");
            if (synchronize) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                        "cuCtxSynchronize(kokoro-conv1d)");
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /**
     * Direct Kokoro ConvTranspose1D. Each output element is owned by one thread,
     * so no atomic accumulation or temporary reduction is required.
     */
    public void kokoroConvTranspose1dF32(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outPerGroup, int kernel, int inputTime,
            int outputTime, int stride, int pad, int dilation, int groups) {
        kokoroConvTranspose1dF32Kernel(x, w, bias, out, inChannels, outPerGroup, kernel, inputTime,
                outputTime, stride, pad, dilation, groups, true);
    }

    /**
     * v6.43.0 resident Kokoro ConvTranspose1D. Queues the kernel without an
     * immediate context synchronization so the next resident Kokoro operation
     * can consume the output directly from VRAM.
     */
    public void kokoroConvTranspose1dF32NoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outPerGroup, int kernel, int inputTime,
            int outputTime, int stride, int pad, int dilation, int groups) {
        kokoroConvTranspose1dF32Kernel(x, w, bias, out, inChannels, outPerGroup, kernel, inputTime,
                outputTime, stride, pad, dilation, groups, false);
    }

    private void kokoroConvTranspose1dF32Kernel(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outPerGroup, int kernel, int inputTime,
            int outputTime, int stride, int pad, int dilation, int groups, boolean synchronize) {
        ensureOpen();
        int outChannels=Math.multiplyExact(outPerGroup,groups);
        if (inChannels <= 0 || outPerGroup <= 0 || kernel <= 0 || inputTime <= 0 || outputTime <= 0
                || stride <= 0 || dilation <= 0 || groups <= 0 || x == null || w == null || out == null
                || x.byteSize() < (long) inChannels * inputTime * Float.BYTES
                || w.byteSize() < (long) inChannels * outPerGroup * kernel * Float.BYTES
                || out.byteSize() < (long) outChannels * outputTime * Float.BYTES
                || (bias != null && bias.byteSize() < (long) outChannels * Float.BYTES)) {
            throw new IllegalArgumentException("CUDA Kokoro ConvTranspose1D shape/buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 13);
            params.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address()));
            params.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,w.address()));
            params.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,bias==null?0L:bias.address()));
            params.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,out.address()));
            params.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,inChannels));
            params.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,outPerGroup));
            params.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,kernel));
            params.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,inputTime));
            params.setAtIndex(ValueLayout.ADDRESS,8,scalarInt(call,outputTime));
            params.setAtIndex(ValueLayout.ADDRESS,9,scalarInt(call,stride));
            params.setAtIndex(ValueLayout.ADDRESS,10,scalarInt(call,pad));
            params.setAtIndex(ValueLayout.ADDRESS,11,scalarInt(call,dilation));
            params.setAtIndex(ValueLayout.ADDRESS,12,scalarInt(call,groups));
            int block=128,total=Math.multiplyExact(outChannels,outputTime),grid=(total+block-1)/block;
            String suffix = synchronize ? "" : "-nosync";
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kokoroConvTranspose1dFunction,
                    grid,1,1,block,1,1,0,MemorySegment.NULL,params,MemorySegment.NULL),
                    "cuLaunchKernel(kokoro-convt1d" + suffix + ")");
            if (synchronize) {
                PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                        "cuCtxSynchronize(kokoro-convt1d)");
            }
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private void launch(MemorySegment kernel, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment pMatrix = scalarLong(call, matrix.address());
            MemorySegment pVector = scalarLong(call, vector.address());
            MemorySegment pOutput = scalarLong(call, output.address());
            MemorySegment pRows = scalarInt(call, rows);
            MemorySegment pCols = scalarInt(call, cols);
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, pMatrix);
            params.setAtIndex(ValueLayout.ADDRESS, 1, pVector);
            params.setAtIndex(ValueLayout.ADDRESS, 2, pOutput);
            params.setAtIndex(ValueLayout.ADDRESS, 3, pRows);
            params.setAtIndex(ValueLayout.ADDRESS, 4, pCols);
            int block = 128;
            int grid = (rows + block - 1) / block;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, params, MemorySegment.NULL), operation);
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private void launchPairSameVector(MemorySegment kernel,
            PhoenixCudaBuffer matrixA, PhoenixCudaBuffer matrixB, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer outputA, PhoenixCudaBuffer outputB,
            String operation) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment pVector = scalarLong(call, vector.address());
            MemorySegment pRows = scalarInt(call, rows);
            MemorySegment pCols = scalarInt(call, cols);
            MemorySegment pMatrixA = scalarLong(call, matrixA.address());
            MemorySegment pOutputA = scalarLong(call, outputA.address());
            MemorySegment paramsA = call.allocate(ValueLayout.ADDRESS, 5);
            paramsA.setAtIndex(ValueLayout.ADDRESS, 0, pMatrixA);
            paramsA.setAtIndex(ValueLayout.ADDRESS, 1, pVector);
            paramsA.setAtIndex(ValueLayout.ADDRESS, 2, pOutputA);
            paramsA.setAtIndex(ValueLayout.ADDRESS, 3, pRows);
            paramsA.setAtIndex(ValueLayout.ADDRESS, 4, pCols);

            MemorySegment pMatrixB = scalarLong(call, matrixB.address());
            MemorySegment pOutputB = scalarLong(call, outputB.address());
            MemorySegment paramsB = call.allocate(ValueLayout.ADDRESS, 5);
            paramsB.setAtIndex(ValueLayout.ADDRESS, 0, pMatrixB);
            paramsB.setAtIndex(ValueLayout.ADDRESS, 1, pVector);
            paramsB.setAtIndex(ValueLayout.ADDRESS, 2, pOutputB);
            paramsB.setAtIndex(ValueLayout.ADDRESS, 3, pRows);
            paramsB.setAtIndex(ValueLayout.ADDRESS, 4, pCols);

            int block = 128;
            int grid = (rows + block - 1) / block;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, paramsA, MemorySegment.NULL), operation + "[gate]");
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, paramsB, MemorySegment.NULL), operation + "[up]");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(q4k-pair)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private void launchWarpPerRow(MemorySegment kernel, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) {
        try (Arena call = Arena.ofConfined()) {
            MemorySegment pMatrix = scalarLong(call, matrix.address());
            MemorySegment pVector = scalarLong(call, vector.address());
            MemorySegment pOutput = scalarLong(call, output.address());
            MemorySegment pRows = scalarInt(call, rows);
            MemorySegment pCols = scalarInt(call, cols);
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, pMatrix);
            params.setAtIndex(ValueLayout.ADDRESS, 1, pVector);
            params.setAtIndex(ValueLayout.ADDRESS, 2, pOutput);
            params.setAtIndex(ValueLayout.ADDRESS, 3, pRows);
            params.setAtIndex(ValueLayout.ADDRESS, 4, pCols);
            int block = 128;
            int warpsPerBlock = block / 32;
            int grid = (rows + warpsPerBlock - 1) / warpsPerBlock;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    grid, 1, 1, block, 1, 1, 0,
                    MemorySegment.NULL, params, MemorySegment.NULL), operation);
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }


    public static final int KERNEL_Q4_SERIAL = 1;
    public static final int KERNEL_Q4_WARP = 2;
    public static final int KERNEL_Q4_TALL = 3;
    public static final int KERNEL_Q6_SERIAL = 4;
    public static final int KERNEL_Q6_WARP = 5;

    /**
     * V6.32.0: Q/K/V grouped dispatch. One activation buffer is shared by the
     * three projections and one synchronization covers all three kernels.
     */
    public void matvecKQuantGroup3(
            PhoenixCudaBuffer matrixA, int rowsA, int modeA, PhoenixCudaBuffer outA,
            PhoenixCudaBuffer matrixB, int rowsB, int modeB, PhoenixCudaBuffer outB,
            PhoenixCudaBuffer matrixC, int rowsC, int modeC, PhoenixCudaBuffer outC,
            int cols, PhoenixCudaBuffer vector) {
        ensureOpen();
        validateModeBuffer(modeA, matrixA, rowsA, cols, vector, outA);
        validateModeBuffer(modeB, matrixB, rowsB, cols, vector, outB);
        validateModeBuffer(modeC, matrixC, rowsC, cols, vector, outC);
        try (Arena call = Arena.ofConfined()) {
            launchMatvecNoSync(call, modeA, matrixA, rowsA, cols, vector, outA, "cuLaunchKernel(qkv-A)");
            launchMatvecNoSync(call, modeB, matrixB, rowsB, cols, vector, outB, "cuLaunchKernel(qkv-B)");
            launchMatvecNoSync(call, modeC, matrixC, rowsC, cols, vector, outC, "cuLaunchKernel(qkv-C)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize(qkv-group3)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /**
     * V6.32.0 resident-chain Q/K/V dispatch. Queues the three projections on
     * the current default stream and deliberately does not synchronize. This is
     * only safe when the caller immediately consumes Q/K/V in the same CUDA
     * context/stream; standalone and host-visible paths must use the synchronized
     * matvecKQuantGroup3 variant above.
     */
    public void matvecKQuantGroup3NoSync(
            PhoenixCudaBuffer matrixA, int rowsA, int modeA, PhoenixCudaBuffer outA,
            PhoenixCudaBuffer matrixB, int rowsB, int modeB, PhoenixCudaBuffer outB,
            PhoenixCudaBuffer matrixC, int rowsC, int modeC, PhoenixCudaBuffer outC,
            int cols, PhoenixCudaBuffer vector) {
        ensureOpen();
        validateModeBuffer(modeA, matrixA, rowsA, cols, vector, outA);
        validateModeBuffer(modeB, matrixB, rowsB, cols, vector, outB);
        validateModeBuffer(modeC, matrixC, rowsC, cols, vector, outC);
        try (Arena call = Arena.ofConfined()) {
            launchMatvecNoSync(call, modeA, matrixA, rowsA, cols, vector, outA, "cuLaunchKernel(qkv-A-nosync)");
            launchMatvecNoSync(call, modeB, matrixB, rowsB, cols, vector, outB, "cuLaunchKernel(qkv-B-nosync)");
            launchMatvecNoSync(call, modeC, matrixC, rowsC, cols, vector, outC, "cuLaunchKernel(qkv-C-nosync)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /**
     * V6.32.0 resident single-projection dispatch. Queues one certified
     * Q4_K/Q6_K matvec on the current default stream using persistent launch
     * parameters and deliberately does not synchronize. The caller must keep
     * the output device-resident and consume it on the same CUDA stream before
     * any host-visible boundary.
     */
    public synchronized void matvecKQuantNoSyncHot(
            PhoenixCudaBuffer matrix, int rows, int mode, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) {
        ensureOpen();
        validateModeBuffer(mode, matrix, rows, cols, vector, output);
        try {
            launchMatvecNoSyncHot(hotAttnOParams, mode, matrix, rows, cols, vector, output, operation);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /**
     * V6.32.0 quant-aware resident FFN. Gate, Up and Down may independently
     * be Q4_K or Q6_K. Their real GGUF types select the launch mode outside
     * this class; this method only preserves the one-context/one-sync graph:
     * Gate + Up -> SiLU*Up -> Down.
     */
    public void ffnKQuantPairSiluKQuant(
            PhoenixCudaBuffer gateMatrix, int gateMode,
            PhoenixCudaBuffer upMatrix, int upMode,
            int ffnRows, int hiddenCols, PhoenixCudaBuffer input,
            PhoenixCudaBuffer gateOut, PhoenixCudaBuffer upOut,
            PhoenixCudaBuffer activated,
            PhoenixCudaBuffer downMatrix, int downMode, PhoenixCudaBuffer downOut) {
        validateModeBuffer(gateMode, gateMatrix, ffnRows, hiddenCols, input, gateOut);
        validateModeBuffer(upMode, upMatrix, ffnRows, hiddenCols, input, upOut);
        validateModeBuffer(downMode, downMatrix, hiddenCols, ffnRows, activated, downOut);
        if (activated.byteSize() < (long) ffnRows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA FFN activation buffer too small");
        }
        try (Arena call = Arena.ofConfined()) {
            launchMatvecNoSync(call, gateMode, gateMatrix, ffnRows, hiddenCols, input, gateOut,
                    "cuLaunchKernel(ffn-gate)");
            launchMatvecNoSync(call, upMode, upMatrix, ffnRows, hiddenCols, input, upOut,
                    "cuLaunchKernel(ffn-up)");

            MemorySegment siluParams = call.allocate(ValueLayout.ADDRESS, 4);
            siluParams.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, gateOut.address()));
            siluParams.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, upOut.address()));
            siluParams.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, activated.address()));
            siluParams.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, ffnRows));
            int siluBlock = 256;
            int siluGrid = (ffnRows + siluBlock - 1) / siluBlock;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(siluMulFunction,
                    siluGrid, 1, 1, siluBlock, 1, 1, 0,
                    MemorySegment.NULL, siluParams, MemorySegment.NULL), "cuLaunchKernel(ffn-silu-mul)");

            launchMatvecNoSync(call, downMode, downMatrix, hiddenCols, ffnRows, activated, downOut,
                    "cuLaunchKernel(ffn-down)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize(ffn-resident)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /**
     * V6.32.0 composable FFN variant. Queues Gate/Up/SiLU/Down on the current
     * default stream but leaves synchronization to the surrounding resident
     * block chain so residual/RMSNorm/FFN/final-residual share one fence.
     */
    public synchronized void ffnKQuantPairSiluKQuantNoSync(
            PhoenixCudaBuffer gateMatrix, int gateMode,
            PhoenixCudaBuffer upMatrix, int upMode,
            int ffnRows, int hiddenCols, PhoenixCudaBuffer input,
            PhoenixCudaBuffer gateOut, PhoenixCudaBuffer upOut,
            PhoenixCudaBuffer activated,
            PhoenixCudaBuffer downMatrix, int downMode, PhoenixCudaBuffer downOut) {
        validateModeBuffer(gateMode, gateMatrix, ffnRows, hiddenCols, input, gateOut);
        validateModeBuffer(upMode, upMatrix, ffnRows, hiddenCols, input, upOut);
        validateModeBuffer(downMode, downMatrix, hiddenCols, ffnRows, activated, downOut);
        if (activated.byteSize() < (long) ffnRows * Float.BYTES) {
            throw new IllegalArgumentException("CUDA FFN activation buffer too small");
        }
        try {
            launchMatvecNoSyncHot(hotFfnGateParams, gateMode, gateMatrix, ffnRows, hiddenCols, input, gateOut,
                    "cuLaunchKernel(ffn-gate-nosync-hot)");
            launchMatvecNoSyncHot(hotFfnUpParams, upMode, upMatrix, ffnRows, hiddenCols, input, upOut,
                    "cuLaunchKernel(ffn-up-nosync-hot)");

            hotFfnSiluParams.set(gateOut.address(), upOut.address(), activated.address(), ffnRows);
            int siluBlock = 256;
            int siluGrid = (ffnRows + siluBlock - 1) / siluBlock;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(siluMulFunction,
                    siluGrid, 1, 1, siluBlock, 1, 1, 0,
                    MemorySegment.NULL, hotFfnSiluParams.params, MemorySegment.NULL),
                    "cuLaunchKernel(ffn-silu-mul-nosync-hot)");

            launchMatvecNoSyncHot(hotFfnDownParams, downMode, downMatrix, hiddenCols, ffnRows, activated, downOut,
                    "cuLaunchKernel(ffn-down-nosync-hot)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** Compatibility wrapper retained for V6.32.0 callers/tests. */
    public void ffnQ4PairSiluQ6(
            PhoenixCudaBuffer gateMatrix, PhoenixCudaBuffer upMatrix,
            int ffnRows, int hiddenCols, PhoenixCudaBuffer input,
            PhoenixCudaBuffer gateOut, PhoenixCudaBuffer upOut,
            PhoenixCudaBuffer activated,
            PhoenixCudaBuffer downMatrix, PhoenixCudaBuffer downOut,
            boolean tallPair, boolean downWarp) {
        int q4Mode = tallPair ? KERNEL_Q4_TALL : KERNEL_Q4_SERIAL;
        ffnKQuantPairSiluKQuant(gateMatrix, q4Mode, upMatrix, q4Mode,
                ffnRows, hiddenCols, input, gateOut, upOut, activated,
                downMatrix, downWarp ? KERNEL_Q6_WARP : KERNEL_Q6_SERIAL, downOut);
    }

    private void validateModeBuffer(int mode, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output) {
        switch (mode) {
            case KERNEL_Q4_SERIAL, KERNEL_Q4_WARP -> validateQ4K(matrix, rows, cols, vector, output);
            case KERNEL_Q4_TALL -> validateQ4KTall(matrix, rows, cols, vector, output);
            case KERNEL_Q6_SERIAL, KERNEL_Q6_WARP -> validateQ6K(matrix, rows, cols, vector, output);
            default -> throw new IllegalArgumentException("Unsupported CUDA K-quant kernel mode " + mode);
        }
    }

    private void launchMatvecNoSyncHot(HotMatvecParams hot, int mode,
            PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) throws Throwable {
        hot.set(matrix.address(), vector.address(), output.address(), rows, cols);
        MemorySegment kernel;
        int block = 128;
        int grid;
        switch (mode) {
            case KERNEL_Q4_SERIAL -> { kernel = q4kFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q4_TALL -> { kernel = q4kTallFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q4_WARP -> {
                kernel = q4kWarpFunction;
                grid = (rows + (block / 32) - 1) / (block / 32);
            }
            case KERNEL_Q6_SERIAL -> { kernel = q6kFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q6_WARP -> {
                kernel = q6kWarpFunction;
                grid = (rows + (block / 32) - 1) / (block / 32);
            }
            default -> throw new IllegalArgumentException("Unsupported CUDA kernel mode " + mode);
        }
        PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                grid, 1, 1, block, 1, 1, 0,
                MemorySegment.NULL, hot.params, MemorySegment.NULL), operation);
    }

    private void launchMatvecNoSync(Arena call, int mode,
            PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation) throws Throwable {
        MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
        params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
        params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, vector.address()));
        params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
        params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
        params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));

        MemorySegment kernel;
        int block = 128;
        int grid;
        switch (mode) {
            case KERNEL_Q4_SERIAL -> { kernel = q4kFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q4_TALL -> { kernel = q4kTallFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q4_WARP -> {
                kernel = q4kWarpFunction;
                grid = (rows + (block / 32) - 1) / (block / 32);
            }
            case KERNEL_Q6_SERIAL -> { kernel = q6kFunction; grid = (rows + block - 1) / block; }
            case KERNEL_Q6_WARP -> {
                kernel = q6kWarpFunction;
                grid = (rows + (block / 32) - 1) / (block / 32);
            }
            default -> throw new IllegalArgumentException("Unsupported CUDA kernel mode " + mode);
        }
        PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                grid, 1, 1, block, 1, 1, 0,
                MemorySegment.NULL, params, MemorySegment.NULL), operation);
    }

    /**
     * V6.32.0 resident-logits path. output.weight Q6_K warp and greedy argmax
     * are queued in the same CUDA context before one synchronization. The full
     * vocabulary never crosses PCIe unless a later getLogits() explicitly asks
     * for it.
     */
    public void matvecQ6KWarpArgmax(PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, PhoenixCudaBuffer outIndex) {
        validateQ6K(matrix, rows, cols, vector, output);
        ensureOpen();
        if (outIndex.byteSize() < Integer.BYTES) {
            throw new IllegalArgumentException("CUDA argmax output buffer is too small");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment matParams = call.allocate(ValueLayout.ADDRESS, 5);
            matParams.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, matrix.address()));
            matParams.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, vector.address()));
            matParams.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, output.address()));
            matParams.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, rows));
            matParams.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, cols));
            int block = 128;
            int warpsPerBlock = block / 32;
            int grid = (rows + warpsPerBlock - 1) / warpsPerBlock;
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(q6kWarpFunction,
                    grid, 1, 1, block, 1, 1, 0, MemorySegment.NULL, matParams, MemorySegment.NULL),
                    "cuLaunchKernel(q6k-output-resident)");

            MemorySegment argParams = call.allocate(ValueLayout.ADDRESS, 3);
            argParams.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, output.address()));
            argParams.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, outIndex.address()));
            argParams.setAtIndex(ValueLayout.ADDRESS, 2, scalarInt(call, rows));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(argmaxFunction,
                    1, 1, 1, 256, 1, 1, 0, MemorySegment.NULL, argParams, MemorySegment.NULL),
                    "cuLaunchKernel(logits-argmax)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(output+argmax)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public void argmax(PhoenixCudaBuffer input, int elements, PhoenixCudaBuffer outIndex) {
        ensureOpen();
        if (elements <= 0 || input.byteSize() < (long) elements * Float.BYTES
                || outIndex.byteSize() < Integer.BYTES) {
            throw new IllegalArgumentException("CUDA argmax shape/buffer mismatch");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 3);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, input.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, outIndex.address()));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarInt(call, elements));
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(argmaxFunction,
                    1, 1, 1, 256, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL),
                    "cuLaunchKernel(argmax)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize(argmax)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public int downloadInt(PhoenixCudaBuffer source, MemorySegment hostInt) {
        ensureOpen();
        if (source.byteSize() < Integer.BYTES || hostInt.byteSize() < Integer.BYTES) {
            throw new IllegalArgumentException("CUDA int download buffer too small");
        }
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(
                    hostInt, source.address(), (long) Integer.BYTES), "cuMemcpyDtoH(i32)");
            return hostInt.get(ValueLayout.JAVA_INT, 0);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public float[] download(PhoenixCudaBuffer source, int elements) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (source.byteSize() < bytes) throw new IllegalArgumentException("CUDA download exceeds buffer");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocate(bytes, Float.BYTES);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(host,
                    source.address(), bytes), "cuMemcpyDtoH");
            return host.toArray(ValueLayout.JAVA_FLOAT);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public void copyFrom(float[] values, PhoenixCudaBuffer destination) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) values.length, Float.BYTES);
        if (destination.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA destination buffer is too small");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(
                    destination.address(), host, bytes), "cuMemcpyHtoD(reuse)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    public void downloadInto(PhoenixCudaBuffer source, float[] destination) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) destination.length, Float.BYTES);
        if (source.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA source buffer is too small");
        }
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocate(bytes, Float.BYTES);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(
                    host, source.address(), bytes), "cuMemcpyDtoH(reuse)");
            MemorySegment.copy(host, ValueLayout.JAVA_FLOAT, 0,
                    destination, 0, destination.length);
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }


    /** V6.32.0 persistent host-staging overload; avoids an Arena allocation per H2D. */
    public void copyFrom(float[] values, PhoenixCudaBuffer destination, MemorySegment host) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) values.length, Float.BYTES);
        if (destination.byteSize() < bytes || host == null || host.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA persistent H2D staging buffer is too small");
        }
        try {
            host.asSlice(0L, bytes).copyFrom(MemorySegment.ofArray(values));
            PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(
                    destination.address(), host, bytes), "cuMemcpyHtoD(reuse-persistent)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 direct persistent host-segment H2D; caller has already packed the segment. */
    public void copyFromHost(MemorySegment host, int elements, PhoenixCudaBuffer destination) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (host == null || host.byteSize() < bytes || destination.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA direct H2D staging buffer is too small");
        }
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(
                    destination.address(), host, bytes), "cuMemcpyHtoD(prefill-direct-host)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 direct persistent host-segment D2H; caller scatters the segment into outputs. */
    public void downloadToHost(PhoenixCudaBuffer source, int elements, MemorySegment host) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (host == null || host.byteSize() < bytes || source.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA direct D2H staging buffer is too small");
        }
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(
                    host, source.address(), bytes), "cuMemcpyDtoH(prefill-direct-host)");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    /** V6.32.0 persistent host-staging overload; avoids an Arena allocation per D2H. */
    public void downloadInto(PhoenixCudaBuffer source, float[] destination, MemorySegment host) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) destination.length, Float.BYTES);
        if (source.byteSize() < bytes || host == null || host.byteSize() < bytes) {
            throw new IllegalArgumentException("CUDA persistent D2H staging buffer is too small");
        }
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(
                    host, source.address(), bytes), "cuMemcpyDtoH(reuse-persistent)");
            MemorySegment.ofArray(destination).copyFrom(host.asSlice(0L, bytes));
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    void free(long deviceAddress) {
        if (deviceAddress == 0L || closed) return;
        try {
            makeContextCurrent();
            PhoenixCudaDriver.check((int) cuda.cuMemFree.invokeExact(deviceAddress), "cuMemFree");
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private static final class HotMatvecParams {
        final MemorySegment params, matrix, vector, output, rows, cols;
        HotMatvecParams(Arena arena) {
            params = arena.allocate(ValueLayout.ADDRESS, 5);
            matrix = arena.allocate(ValueLayout.JAVA_LONG);
            vector = arena.allocate(ValueLayout.JAVA_LONG);
            output = arena.allocate(ValueLayout.JAVA_LONG);
            rows = arena.allocate(ValueLayout.JAVA_INT);
            cols = arena.allocate(ValueLayout.JAVA_INT);
            params.setAtIndex(ValueLayout.ADDRESS, 0, matrix);
            params.setAtIndex(ValueLayout.ADDRESS, 1, vector);
            params.setAtIndex(ValueLayout.ADDRESS, 2, output);
            params.setAtIndex(ValueLayout.ADDRESS, 3, rows);
            params.setAtIndex(ValueLayout.ADDRESS, 4, cols);
        }
        void set(long matrixAddress, long vectorAddress, long outputAddress, int rowCount, int colCount) {
            matrix.set(ValueLayout.JAVA_LONG, 0, matrixAddress);
            vector.set(ValueLayout.JAVA_LONG, 0, vectorAddress);
            output.set(ValueLayout.JAVA_LONG, 0, outputAddress);
            rows.set(ValueLayout.JAVA_INT, 0, rowCount);
            cols.set(ValueLayout.JAVA_INT, 0, colCount);
        }
    }

    private static final class HotSiluParams {
        final MemorySegment params, gate, up, output, count;
        HotSiluParams(Arena arena) {
            params = arena.allocate(ValueLayout.ADDRESS, 4);
            gate = arena.allocate(ValueLayout.JAVA_LONG);
            up = arena.allocate(ValueLayout.JAVA_LONG);
            output = arena.allocate(ValueLayout.JAVA_LONG);
            count = arena.allocate(ValueLayout.JAVA_INT);
            params.setAtIndex(ValueLayout.ADDRESS, 0, gate);
            params.setAtIndex(ValueLayout.ADDRESS, 1, up);
            params.setAtIndex(ValueLayout.ADDRESS, 2, output);
            params.setAtIndex(ValueLayout.ADDRESS, 3, count);
        }
        void set(long gateAddress, long upAddress, long outputAddress, int elements) {
            gate.set(ValueLayout.JAVA_LONG, 0, gateAddress);
            up.set(ValueLayout.JAVA_LONG, 0, upAddress);
            output.set(ValueLayout.JAVA_LONG, 0, outputAddress);
            count.set(ValueLayout.JAVA_INT, 0, elements);
        }
    }

    private static MemorySegment scalarLong(Arena arena, long value) {
        MemorySegment p = arena.allocate(ValueLayout.JAVA_LONG);
        p.set(ValueLayout.JAVA_LONG, 0, value);
        return p;
    }

    private static MemorySegment scalarInt(Arena arena, int value) {
        MemorySegment p = arena.allocate(ValueLayout.JAVA_INT);
        p.set(ValueLayout.JAVA_INT, 0, value);
        return p;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CUDA backend is closed");
        try {
            makeContextCurrent();
        } catch (Throwable failure) {
            throw propagate(failure);
        }
    }

    private void makeContextCurrent() throws Throwable {
        PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent");
    }

    private static RuntimeException propagate(Throwable failure) {
        return failure instanceof RuntimeException runtime
                ? runtime : new IllegalStateException(failure);
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        Throwable setupFailure = null;
        Throwable destroyFailure = null;
        boolean current = false;
        try {
            try {
                makeContextCurrent();
                current = true;
            } catch (Throwable failure) {
                // V6.32.0: an asynchronous kernel fault (for example CUDA 700) can
                // make cuCtxSetCurrent report that same prior fault. Do not let that
                // prevent destruction of the poisoned context.
                setupFailure = failure;
            }
            if (current && module != null && module != MemorySegment.NULL) {
                try {
                    PhoenixCudaDriver.check((int) cuda.cuModuleUnload.invokeExact(module), "cuModuleUnload");
                } catch (Throwable failure) {
                    if (setupFailure == null) setupFailure = failure;
                }
            }
            if (context != null && context != MemorySegment.NULL) {
                try {
                    PhoenixCudaDriver.check((int) cuda.cuCtxDestroy.invokeExact(context), "cuCtxDestroy");
                } catch (Throwable failure) {
                    destroyFailure = failure;
                }
            }
        } finally {
            closed = true;
            arena.close();
            cuda.close();
        }
        // Context destruction is the hard safety boundary. Module/set-current errors
        // are intentionally suppressed when the context itself was destroyed, because
        // they may merely be the sticky result of the experimental kernel fault.
        if (destroyFailure != null) throw propagate(destroyFailure);
        if (setupFailure != null) {
            System.out.println("[PHOENIX-CUDA-FFM] close.recovered=true detail="
                    + rootMessage(setupFailure));
        }
    }

    private static String rootMessage(Throwable failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        return root.getClass().getSimpleName()
                + (root.getMessage() == null ? "" : ": " + root.getMessage());
    }
}
