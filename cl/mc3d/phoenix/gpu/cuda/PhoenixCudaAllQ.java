package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.*;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * V6.32.0 packed CUDA support for the pure GGML Q* family not already
 * optimized in PhoenixCudaF32MatVec.  The backend can now be loaded into the
 * exact production MatVec CUDA context and exposes persistent-parameter
 * resident sync/no-sync dispatches, so Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 and
 * Q2_K/Q3_K/Q5_K/Q8_K can participate in the same device-resident chain.
 */
public final class PhoenixCudaAllQ implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_matvec_q4_0(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q4_0_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,18; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q4_0_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q4_0_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,18; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1;
    and.b32 %r12,%r11,15; cvt.u64.u32 %rd8,%r12; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r13,[%rd9+2];
    setp.ge.u32 %p3,%r11,16; @%p3 shr.u32 %r13,%r13,4; and.b32 %r13,%r13,15; sub.s32 %r13,%r13,8;
    cvt.rn.f32.s32 %f3,%r13; mul.f32 %f9,%f2,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q4_0_LOOP;
kai_matvec_q4_0_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q4_0_DONE: ret;
}

.visible .entry kai_matvec_q4_1(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q4_1_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,20; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q4_1_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q4_1_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,20; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; ld.global.u16 %h2,[%rd7+2]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2;
    and.b32 %r12,%r11,15; cvt.u64.u32 %rd8,%r12; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r13,[%rd9+4];
    setp.ge.u32 %p3,%r11,16; @%p3 shr.u32 %r13,%r13,4; and.b32 %r13,%r13,15; cvt.rn.f32.u32 %f4,%r13; fma.rn.f32 %f9,%f2,%f4,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q4_1_LOOP;
kai_matvec_q4_1_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q4_1_DONE: ret;
}

.visible .entry kai_matvec_q5_0(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q5_0_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,22; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q5_0_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q5_0_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,22; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1; ld.global.u32 %r20,[%rd7+2];
    and.b32 %r12,%r11,15; cvt.u64.u32 %rd8,%r12; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r13,[%rd9+6];
    setp.ge.u32 %p3,%r11,16; @%p3 shr.u32 %r13,%r13,4; and.b32 %r13,%r13,15;
    shr.u32 %r21,%r20,%r11; and.b32 %r21,%r21,1; shl.b32 %r21,%r21,4; or.b32 %r13,%r13,%r21; sub.s32 %r13,%r13,16;
    cvt.rn.f32.s32 %f3,%r13; mul.f32 %f9,%f2,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q5_0_LOOP;
kai_matvec_q5_0_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q5_0_DONE: ret;
}

.visible .entry kai_matvec_q5_1(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q5_1_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,24; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q5_1_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q5_1_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,24; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; ld.global.u16 %h2,[%rd7+2]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2; ld.global.u32 %r20,[%rd7+4];
    and.b32 %r12,%r11,15; cvt.u64.u32 %rd8,%r12; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r13,[%rd9+8];
    setp.ge.u32 %p3,%r11,16; @%p3 shr.u32 %r13,%r13,4; and.b32 %r13,%r13,15;
    shr.u32 %r21,%r20,%r11; and.b32 %r21,%r21,1; shl.b32 %r21,%r21,4; or.b32 %r13,%r13,%r21;
    cvt.rn.f32.u32 %f4,%r13; fma.rn.f32 %f9,%f2,%f4,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q5_1_LOOP;
kai_matvec_q5_1_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q5_1_DONE: ret;
}

.visible .entry kai_matvec_q8_0(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q8_0_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,34; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q8_0_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q8_0_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,34; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1; cvt.u64.u32 %rd8,%r11; add.u64 %rd9,%rd7,%rd8; ld.global.s8 %r13,[%rd9+2]; cvt.rn.f32.s32 %f3,%r13; mul.f32 %f9,%f2,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q8_0_LOOP;
kai_matvec_q8_0_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q8_0_DONE: ret;
}

.visible .entry kai_matvec_q8_1(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q8_1_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,36; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q8_1_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q8_1_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,36; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1; cvt.u64.u32 %rd8,%r11; add.u64 %rd9,%rd7,%rd8; ld.global.s8 %r13,[%rd9+4]; cvt.rn.f32.s32 %f3,%r13; mul.f32 %f9,%f2,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q8_1_LOOP;
kai_matvec_q8_1_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q8_1_DONE: ret;
}

.visible .entry kai_matvec_q2k(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q2k_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q2k_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q2k_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,84; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+80]; ld.global.u16 %h2,[%rd7+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+16];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,3; shl.b32 %r22,%r14,1; add.u32 %r21,%r21,%r22; add.u32 %r21,%r21,%r15; cvt.u64.u32 %rd10,%r21; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r23,[%rd11];
    and.b32 %r24,%r23,15; shr.u32 %r25,%r23,4; cvt.rn.f32.u32 %f4,%r24; cvt.rn.f32.u32 %f5,%r25; cvt.rn.f32.u32 %f6,%r19;
    mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q2k_LOOP;
kai_matvec_q2k_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q2k_DONE: ret;
}

.visible .entry kai_matvec_q3k(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q3k_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,110; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q3k_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q3k_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,110; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+108]; cvt.f32.f16 %f2,%h1;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+32];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,2; add.u32 %r21,%r21,%r14; mov.u32 %r22,1; shl.b32 %r22,%r22,%r21;
    shl.b32 %r23,%r15,4; add.u32 %r23,%r23,%r16; cvt.u64.u32 %rd10,%r23; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r24,[%rd11]; and.b32 %r24,%r24,%r22; setp.eq.u32 %p4,%r24,0; @%p4 sub.s32 %r19,%r19,4;
    shl.b32 %r25,%r12,3; shl.b32 %r26,%r14,1; add.u32 %r25,%r25,%r26; add.u32 %r25,%r25,%r15;
    and.b32 %r27,%r25,3; shr.u32 %r28,%r25,2; and.b32 %r28,%r28,3; cvt.u64.u32 %rd12,%r27;
    add.u64 %rd13,%rd7,%rd12; ld.global.u8 %r29,[%rd13+96]; add.u64 %rd14,%rd13,4; ld.global.u8 %r30,[%rd14+96]; add.u64 %rd15,%rd13,8; ld.global.u8 %r31,[%rd15+96];
    setp.eq.u32 %p5,%r28,0; @%p5 bra kai_matvec_q3k_S0; setp.eq.u32 %p6,%r28,1; @%p6 bra kai_matvec_q3k_S1; setp.eq.u32 %p7,%r28,2; @%p7 bra kai_matvec_q3k_S2;
    shr.u32 %r32,%r30,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,6; and.b32 %r33,%r33,3; bra kai_matvec_q3k_SR;
kai_matvec_q3k_S0: and.b32 %r32,%r29,15; and.b32 %r33,%r31,3; bra kai_matvec_q3k_SR;
kai_matvec_q3k_S1: and.b32 %r32,%r30,15; shr.u32 %r33,%r31,2; and.b32 %r33,%r33,3; bra kai_matvec_q3k_SR;
kai_matvec_q3k_S2: shr.u32 %r32,%r29,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,4; and.b32 %r33,%r33,3;
kai_matvec_q3k_SR: shl.b32 %r33,%r33,4; or.b32 %r32,%r32,%r33; sub.s32 %r32,%r32,32; cvt.rn.f32.s32 %f3,%r32; cvt.rn.f32.s32 %f4,%r19; mul.f32 %f5,%f2,%f3; mul.f32 %f9,%f5,%f4;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q3k_LOOP;
kai_matvec_q3k_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q3k_DONE: ret;
}

.visible .entry kai_matvec_q5k(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q5k_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,176; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q5k_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q5k_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,176; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; ld.global.u16 %h2,[%rd7+2]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2;
    shr.u32 %r12,%r11,5; and.b32 %r13,%r11,31; shr.u32 %r14,%r12,1; and.b32 %r15,%r12,1; shl.b32 %r15,%r15,2;
    shl.b32 %r16,%r14,5; add.u32 %r16,%r16,%r13; cvt.u64.u32 %rd8,%r16; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r17,[%rd9+48]; shr.u32 %r17,%r17,%r15; and.b32 %r17,%r17,15;
    cvt.u64.u32 %rd10,%r13; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r18,[%rd11+16]; mov.u32 %r19,1; shl.b32 %r19,%r19,%r12; and.b32 %r18,%r18,%r19; setp.ne.u32 %p4,%r18,0; @%p4 add.u32 %r17,%r17,16;
    setp.lt.u32 %p5,%r12,4; @%p5 bra kai_matvec_q5k_SCLOW; sub.u32 %r20,%r12,4; cvt.u64.u32 %rd12,%r20; add.u64 %rd13,%rd7,%rd12; ld.global.u8 %r21,[%rd13+12]; ld.global.u8 %r22,[%rd13+4]; and.b32 %r23,%r21,15; shr.u32 %r24,%r22,2; and.b32 %r24,%r24,48; or.b32 %r25,%r23,%r24; add.u64 %rd14,%rd13,4; ld.global.u8 %r26,[%rd14+4]; shr.u32 %r27,%r21,4; and.b32 %r27,%r27,15; shr.u32 %r28,%r26,2; and.b32 %r28,%r28,48; or.b32 %r29,%r27,%r28; bra kai_matvec_q5k_SCR;
kai_matvec_q5k_SCLOW: cvt.u64.u32 %rd12,%r12; add.u64 %rd13,%rd7,%rd12; ld.global.u8 %r25,[%rd13+4]; and.b32 %r25,%r25,63; add.u64 %rd14,%rd13,4; ld.global.u8 %r29,[%rd14+4]; and.b32 %r29,%r29,63;
kai_matvec_q5k_SCR: cvt.rn.f32.u32 %f4,%r25; cvt.rn.f32.u32 %f5,%r29; cvt.rn.f32.u32 %f6,%r17; mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q5k_LOOP;
kai_matvec_q5k_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q5k_DONE: ret;
}

.visible .entry kai_matvec_q8k(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<12>;
    .reg .b16 %h<5>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q8k_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,292; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
kai_matvec_q8k_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q8k_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,292; add.u64 %rd7,%rd5,%rd6;
    ld.global.f32 %f2,[%rd7]; cvt.u64.u32 %rd8,%r11; add.u64 %rd9,%rd7,%rd8; ld.global.s8 %r13,[%rd9+4]; cvt.rn.f32.s32 %f3,%r13; mul.f32 %f9,%f2,%f3;
    mul.wide.u32 %rd20,%r9,4; add.u64 %rd21,%rd2,%rd20; ld.global.f32 %f10,[%rd21]; fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u32 %r9,%r9,1; bra kai_matvec_q8k_LOOP;
kai_matvec_q8k_STORE:
    mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
kai_matvec_q8k_DONE: ret;
}

// V6.32.0 experimental true BatchN reuse4 for mixed Q2/Q3 prefill.
.visible .entry kai_matvec_q2k_batch4(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch)
{
    .reg .pred %p<16>;
    .reg .b16 %h<5>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<56>;
    .reg .f32 %f<24>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r34,[p_batch];
    mov.u32 %r35,%ctaid.y; shl.b32 %r36,%r35,2; add.u32 %r37,%r36,1; add.u32 %r38,%r36,2; add.u32 %r39,%r36,3;
    setp.lt.u32 %p8,%r36,%r34; setp.lt.u32 %p9,%r37,%r34; setp.lt.u32 %p10,%r38,%r34; setp.lt.u32 %p11,%r39,%r34;
    mul.wide.u32 %rd24,%r36,%r2; shl.b64 %rd24,%rd24,2; add.u64 %rd24,%rd2,%rd24;
    mul.wide.u32 %rd25,%r37,%r2; shl.b64 %rd25,%rd25,2; add.u64 %rd25,%rd2,%rd25;
    mul.wide.u32 %rd26,%r38,%r2; shl.b64 %rd26,%rd26,2; add.u64 %rd26,%rd2,%rd26;
    mul.wide.u32 %rd27,%r39,%r2; shl.b64 %rd27,%rd27,2; add.u64 %rd27,%rd2,%rd27;
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q2k_batch4_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.f32 %f11,0f00000000; mov.f32 %f12,0f00000000; mov.f32 %f13,0f00000000; mov.u32 %r9,0;
kai_matvec_q2k_batch4_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q2k_batch4_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,84; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+80]; ld.global.u16 %h2,[%rd7+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+16];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,3; shl.b32 %r22,%r14,1; add.u32 %r21,%r21,%r22; add.u32 %r21,%r21,%r15; cvt.u64.u32 %rd10,%r21; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r23,[%rd11];
    and.b32 %r24,%r23,15; shr.u32 %r25,%r23,4; cvt.rn.f32.u32 %f4,%r24; cvt.rn.f32.u32 %f5,%r25; cvt.rn.f32.u32 %f6,%r19;
    mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r9,4;
    add.u64 %rd21,%rd24,%rd20; @%p8 ld.global.f32 %f10,[%rd21]; @%p8 fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u64 %rd21,%rd25,%rd20; @%p9 ld.global.f32 %f14,[%rd21]; @%p9 fma.rn.f32 %f11,%f9,%f14,%f11;
    add.u64 %rd21,%rd26,%rd20; @%p10 ld.global.f32 %f15,[%rd21]; @%p10 fma.rn.f32 %f12,%f9,%f15,%f12;
    add.u64 %rd21,%rd27,%rd20; @%p11 ld.global.f32 %f16,[%rd21]; @%p11 fma.rn.f32 %f13,%f9,%f16,%f13;
    add.u32 %r9,%r9,1; bra kai_matvec_q2k_batch4_LOOP;
kai_matvec_q2k_batch4_STORE:
    mul.wide.u32 %rd22,%r6,4;
    mul.wide.u32 %rd28,%r36,%r1; shl.b64 %rd28,%rd28,2; add.u64 %rd28,%rd3,%rd28; add.u64 %rd28,%rd28,%rd22; @%p8 st.global.f32 [%rd28],%f1;
    mul.wide.u32 %rd29,%r37,%r1; shl.b64 %rd29,%rd29,2; add.u64 %rd29,%rd3,%rd29; add.u64 %rd29,%rd29,%rd22; @%p9 st.global.f32 [%rd29],%f11;
    mul.wide.u32 %rd30,%r38,%r1; shl.b64 %rd30,%rd30,2; add.u64 %rd30,%rd3,%rd30; add.u64 %rd30,%rd30,%rd22; @%p10 st.global.f32 [%rd30],%f12;
    mul.wide.u32 %rd31,%r39,%r1; shl.b64 %rd31,%rd31,2; add.u64 %rd31,%rd3,%rd31; add.u64 %rd31,%rd31,%rd22; @%p11 st.global.f32 [%rd31],%f13;
kai_matvec_q2k_batch4_DONE: ret;
}

.visible .entry kai_matvec_q3k_batch4(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch)
{
    .reg .pred %p<16>;
    .reg .b16 %h<5>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<56>;
    .reg .f32 %f<24>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r34,[p_batch];
    mov.u32 %r35,%ctaid.y; shl.b32 %r36,%r35,2; add.u32 %r37,%r36,1; add.u32 %r38,%r36,2; add.u32 %r39,%r36,3;
    setp.lt.u32 %p8,%r36,%r34; setp.lt.u32 %p9,%r37,%r34; setp.lt.u32 %p10,%r38,%r34; setp.lt.u32 %p11,%r39,%r34;
    mul.wide.u32 %rd24,%r36,%r2; shl.b64 %rd24,%rd24,2; add.u64 %rd24,%rd2,%rd24;
    mul.wide.u32 %rd25,%r37,%r2; shl.b64 %rd25,%rd25,2; add.u64 %rd25,%rd2,%rd25;
    mul.wide.u32 %rd26,%r38,%r2; shl.b64 %rd26,%rd26,2; add.u64 %rd26,%rd2,%rd26;
    mul.wide.u32 %rd27,%r39,%r2; shl.b64 %rd27,%rd27,2; add.u64 %rd27,%rd2,%rd27;
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q3k_batch4_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,110; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.f32 %f11,0f00000000; mov.f32 %f12,0f00000000; mov.f32 %f13,0f00000000; mov.u32 %r9,0;
kai_matvec_q3k_batch4_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q3k_batch4_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,110; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+108]; cvt.f32.f16 %f2,%h1;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+32];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,2; add.u32 %r21,%r21,%r14; mov.u32 %r22,1; shl.b32 %r22,%r22,%r21;
    shl.b32 %r23,%r15,4; add.u32 %r23,%r23,%r16; cvt.u64.u32 %rd10,%r23; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r24,[%rd11]; and.b32 %r24,%r24,%r22; setp.eq.u32 %p4,%r24,0; @%p4 sub.s32 %r19,%r19,4;
    shl.b32 %r25,%r12,3; shl.b32 %r26,%r14,1; add.u32 %r25,%r25,%r26; add.u32 %r25,%r25,%r15;
    and.b32 %r27,%r25,3; shr.u32 %r28,%r25,2; and.b32 %r28,%r28,3; cvt.u64.u32 %rd12,%r27;
    add.u64 %rd13,%rd7,%rd12; ld.global.u8 %r29,[%rd13+96]; add.u64 %rd14,%rd13,4; ld.global.u8 %r30,[%rd14+96]; add.u64 %rd15,%rd13,8; ld.global.u8 %r31,[%rd15+96];
    setp.eq.u32 %p5,%r28,0; @%p5 bra kai_matvec_q3k_batch4_S0; setp.eq.u32 %p6,%r28,1; @%p6 bra kai_matvec_q3k_batch4_S1; setp.eq.u32 %p7,%r28,2; @%p7 bra kai_matvec_q3k_batch4_S2;
    shr.u32 %r32,%r30,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,6; and.b32 %r33,%r33,3; bra kai_matvec_q3k_batch4_SR;
kai_matvec_q3k_batch4_S0: and.b32 %r32,%r29,15; and.b32 %r33,%r31,3; bra kai_matvec_q3k_batch4_SR;
kai_matvec_q3k_batch4_S1: and.b32 %r32,%r30,15; shr.u32 %r33,%r31,2; and.b32 %r33,%r33,3; bra kai_matvec_q3k_batch4_SR;
kai_matvec_q3k_batch4_S2: shr.u32 %r32,%r29,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,4; and.b32 %r33,%r33,3;
kai_matvec_q3k_batch4_SR: shl.b32 %r33,%r33,4; or.b32 %r32,%r32,%r33; sub.s32 %r32,%r32,32; cvt.rn.f32.s32 %f3,%r32; cvt.rn.f32.s32 %f4,%r19; mul.f32 %f5,%f2,%f3; mul.f32 %f9,%f5,%f4;
    mul.wide.u32 %rd20,%r9,4;
    add.u64 %rd21,%rd24,%rd20; @%p8 ld.global.f32 %f10,[%rd21]; @%p8 fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u64 %rd21,%rd25,%rd20; @%p9 ld.global.f32 %f14,[%rd21]; @%p9 fma.rn.f32 %f11,%f9,%f14,%f11;
    add.u64 %rd21,%rd26,%rd20; @%p10 ld.global.f32 %f15,[%rd21]; @%p10 fma.rn.f32 %f12,%f9,%f15,%f12;
    add.u64 %rd21,%rd27,%rd20; @%p11 ld.global.f32 %f16,[%rd21]; @%p11 fma.rn.f32 %f13,%f9,%f16,%f13;
    add.u32 %r9,%r9,1; bra kai_matvec_q3k_batch4_LOOP;
kai_matvec_q3k_batch4_STORE:
    mul.wide.u32 %rd22,%r6,4;
    mul.wide.u32 %rd28,%r36,%r1; shl.b64 %rd28,%rd28,2; add.u64 %rd28,%rd3,%rd28; add.u64 %rd28,%rd28,%rd22; @%p8 st.global.f32 [%rd28],%f1;
    mul.wide.u32 %rd29,%r37,%r1; shl.b64 %rd29,%rd29,2; add.u64 %rd29,%rd3,%rd29; add.u64 %rd29,%rd29,%rd22; @%p9 st.global.f32 [%rd29],%f11;
    mul.wide.u32 %rd30,%r38,%r1; shl.b64 %rd30,%rd30,2; add.u64 %rd30,%rd3,%rd30; add.u64 %rd30,%rd30,%rd22; @%p10 st.global.f32 [%rd30],%f12;
    mul.wide.u32 %rd31,%r39,%r1; shl.b64 %rd31,%rd31,2; add.u64 %rd31,%rd3,%rd31; add.u64 %rd31,%rd31,%rd22; @%p11 st.global.f32 [%rd31],%f13;
kai_matvec_q3k_batch4_DONE: ret;
}

// V6.32.0 experimental true BatchN reuse8 for mixed Q2 prefill.
.visible .entry kai_matvec_q2k_batch8(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch)
{
    .reg .pred %p<24>;
    .reg .b16 %h<5>;
    .reg .b32 %r<80>;
    .reg .b64 %rd<80>;
    .reg .f32 %f<32>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r34,[p_batch];
    mov.u32 %r35,%ctaid.y; shl.b32 %r36,%r35,3;
    add.u32 %r37,%r36,1;
    add.u32 %r38,%r36,2;
    add.u32 %r39,%r36,3;
    add.u32 %r40,%r36,4;
    add.u32 %r41,%r36,5;
    add.u32 %r42,%r36,6;
    add.u32 %r43,%r36,7;
    setp.lt.u32 %p8,%r36,%r34;
    setp.lt.u32 %p9,%r37,%r34;
    setp.lt.u32 %p10,%r38,%r34;
    setp.lt.u32 %p11,%r39,%r34;
    setp.lt.u32 %p12,%r40,%r34;
    setp.lt.u32 %p13,%r41,%r34;
    setp.lt.u32 %p14,%r42,%r34;
    setp.lt.u32 %p15,%r43,%r34;
    mul.wide.u32 %rd24,%r36,%r2; shl.b64 %rd24,%rd24,2; add.u64 %rd24,%rd2,%rd24;
    mul.wide.u32 %rd25,%r37,%r2; shl.b64 %rd25,%rd25,2; add.u64 %rd25,%rd2,%rd25;
    mul.wide.u32 %rd26,%r38,%r2; shl.b64 %rd26,%rd26,2; add.u64 %rd26,%rd2,%rd26;
    mul.wide.u32 %rd27,%r39,%r2; shl.b64 %rd27,%rd27,2; add.u64 %rd27,%rd2,%rd27;
    mul.wide.u32 %rd28,%r40,%r2; shl.b64 %rd28,%rd28,2; add.u64 %rd28,%rd2,%rd28;
    mul.wide.u32 %rd29,%r41,%r2; shl.b64 %rd29,%rd29,2; add.u64 %rd29,%rd2,%rd29;
    mul.wide.u32 %rd30,%r42,%r2; shl.b64 %rd30,%rd30,2; add.u64 %rd30,%rd2,%rd30;
    mul.wide.u32 %rd31,%r43,%r2; shl.b64 %rd31,%rd31,2; add.u64 %rd31,%rd2,%rd31;
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q2k_batch8_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.f32 %f11,0f00000000; mov.f32 %f12,0f00000000; mov.f32 %f13,0f00000000; mov.f32 %f17,0f00000000; mov.f32 %f18,0f00000000; mov.f32 %f19,0f00000000; mov.f32 %f20,0f00000000; mov.u32 %r9,0;
kai_matvec_q2k_batch8_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q2k_batch8_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,84; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+80]; ld.global.u16 %h2,[%rd7+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+16];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,3; shl.b32 %r22,%r14,1; add.u32 %r21,%r21,%r22; add.u32 %r21,%r21,%r15; cvt.u64.u32 %rd10,%r21; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r23,[%rd11];
    and.b32 %r24,%r23,15; shr.u32 %r25,%r23,4; cvt.rn.f32.u32 %f4,%r24; cvt.rn.f32.u32 %f5,%r25; cvt.rn.f32.u32 %f6,%r19;
    mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r9,4;
    add.u64 %rd21,%rd24,%rd20; @%p8 ld.global.f32 %f10,[%rd21]; @%p8 fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u64 %rd21,%rd25,%rd20; @%p9 ld.global.f32 %f14,[%rd21]; @%p9 fma.rn.f32 %f11,%f9,%f14,%f11;
    add.u64 %rd21,%rd26,%rd20; @%p10 ld.global.f32 %f15,[%rd21]; @%p10 fma.rn.f32 %f12,%f9,%f15,%f12;
    add.u64 %rd21,%rd27,%rd20; @%p11 ld.global.f32 %f16,[%rd21]; @%p11 fma.rn.f32 %f13,%f9,%f16,%f13;
    add.u64 %rd21,%rd28,%rd20; @%p12 ld.global.f32 %f21,[%rd21]; @%p12 fma.rn.f32 %f17,%f9,%f21,%f17;
    add.u64 %rd21,%rd29,%rd20; @%p13 ld.global.f32 %f22,[%rd21]; @%p13 fma.rn.f32 %f18,%f9,%f22,%f18;
    add.u64 %rd21,%rd30,%rd20; @%p14 ld.global.f32 %f23,[%rd21]; @%p14 fma.rn.f32 %f19,%f9,%f23,%f19;
    add.u64 %rd21,%rd31,%rd20; @%p15 ld.global.f32 %f24,[%rd21]; @%p15 fma.rn.f32 %f20,%f9,%f24,%f20;
    add.u32 %r9,%r9,1; bra kai_matvec_q2k_batch8_LOOP;
kai_matvec_q2k_batch8_STORE:
    mul.wide.u32 %rd22,%r6,4;
    mul.wide.u32 %rd40,%r36,%r1; shl.b64 %rd40,%rd40,2; add.u64 %rd40,%rd3,%rd40; add.u64 %rd40,%rd40,%rd22; @%p8 st.global.f32 [%rd40],%f1;
    mul.wide.u32 %rd41,%r37,%r1; shl.b64 %rd41,%rd41,2; add.u64 %rd41,%rd3,%rd41; add.u64 %rd41,%rd41,%rd22; @%p9 st.global.f32 [%rd41],%f11;
    mul.wide.u32 %rd42,%r38,%r1; shl.b64 %rd42,%rd42,2; add.u64 %rd42,%rd3,%rd42; add.u64 %rd42,%rd42,%rd22; @%p10 st.global.f32 [%rd42],%f12;
    mul.wide.u32 %rd43,%r39,%r1; shl.b64 %rd43,%rd43,2; add.u64 %rd43,%rd3,%rd43; add.u64 %rd43,%rd43,%rd22; @%p11 st.global.f32 [%rd43],%f13;
    mul.wide.u32 %rd44,%r40,%r1; shl.b64 %rd44,%rd44,2; add.u64 %rd44,%rd3,%rd44; add.u64 %rd44,%rd44,%rd22; @%p12 st.global.f32 [%rd44],%f17;
    mul.wide.u32 %rd45,%r41,%r1; shl.b64 %rd45,%rd45,2; add.u64 %rd45,%rd3,%rd45; add.u64 %rd45,%rd45,%rd22; @%p13 st.global.f32 [%rd45],%f18;
    mul.wide.u32 %rd46,%r42,%r1; shl.b64 %rd46,%rd46,2; add.u64 %rd46,%rd3,%rd46; add.u64 %rd46,%rd46,%rd22; @%p14 st.global.f32 [%rd46],%f19;
    mul.wide.u32 %rd47,%r43,%r1; shl.b64 %rd47,%rd47,2; add.u64 %rd47,%rd3,%rd47; add.u64 %rd47,%rd47,%rd22; @%p15 st.global.f32 [%rd47],%f20;
kai_matvec_q2k_batch8_DONE: ret;
}

// V6.32.0 experimental true BatchN reuse8 for mixed Q3 prefill.
.visible .entry kai_matvec_q3k_batch8(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch)
{
    .reg .pred %p<24>;
    .reg .b16 %h<5>;
    .reg .b32 %r<80>;
    .reg .b64 %rd<80>;
    .reg .f32 %f<32>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    ld.param.u32 %r34,[p_batch];
    mov.u32 %r35,%ctaid.y; shl.b32 %r36,%r35,3;
    add.u32 %r37,%r36,1;
    add.u32 %r38,%r36,2;
    add.u32 %r39,%r36,3;
    add.u32 %r40,%r36,4;
    add.u32 %r41,%r36,5;
    add.u32 %r42,%r36,6;
    add.u32 %r43,%r36,7;
    setp.lt.u32 %p8,%r36,%r34;
    setp.lt.u32 %p9,%r37,%r34;
    setp.lt.u32 %p10,%r38,%r34;
    setp.lt.u32 %p11,%r39,%r34;
    setp.lt.u32 %p12,%r40,%r34;
    setp.lt.u32 %p13,%r41,%r34;
    setp.lt.u32 %p14,%r42,%r34;
    setp.lt.u32 %p15,%r43,%r34;
    mul.wide.u32 %rd24,%r36,%r2; shl.b64 %rd24,%rd24,2; add.u64 %rd24,%rd2,%rd24;
    mul.wide.u32 %rd25,%r37,%r2; shl.b64 %rd25,%rd25,2; add.u64 %rd25,%rd2,%rd25;
    mul.wide.u32 %rd26,%r38,%r2; shl.b64 %rd26,%rd26,2; add.u64 %rd26,%rd2,%rd26;
    mul.wide.u32 %rd27,%r39,%r2; shl.b64 %rd27,%rd27,2; add.u64 %rd27,%rd2,%rd27;
    mul.wide.u32 %rd28,%r40,%r2; shl.b64 %rd28,%rd28,2; add.u64 %rd28,%rd2,%rd28;
    mul.wide.u32 %rd29,%r41,%r2; shl.b64 %rd29,%rd29,2; add.u64 %rd29,%rd2,%rd29;
    mul.wide.u32 %rd30,%r42,%r2; shl.b64 %rd30,%rd30,2; add.u64 %rd30,%rd2,%rd30;
    mul.wide.u32 %rd31,%r43,%r2; shl.b64 %rd31,%rd31,2; add.u64 %rd31,%rd2,%rd31;
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra kai_matvec_q3k_batch8_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,110; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.f32 %f11,0f00000000; mov.f32 %f12,0f00000000; mov.f32 %f13,0f00000000; mov.f32 %f17,0f00000000; mov.f32 %f18,0f00000000; mov.f32 %f19,0f00000000; mov.f32 %f20,0f00000000; mov.u32 %r9,0;
kai_matvec_q3k_batch8_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra kai_matvec_q3k_batch8_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,110; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7+108]; cvt.f32.f16 %f2,%h1;
    shr.u32 %r12,%r11,7; and.b32 %r13,%r11,127; shr.u32 %r14,%r13,5; shr.u32 %r15,%r13,4; and.b32 %r15,%r15,1; and.b32 %r16,%r13,15;
    shl.b32 %r17,%r12,5; shl.b32 %r18,%r15,4; add.u32 %r17,%r17,%r18; add.u32 %r17,%r17,%r16; cvt.u64.u32 %rd8,%r17; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r19,[%rd9+32];
    shl.b32 %r20,%r14,1; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3;
    shl.b32 %r21,%r12,2; add.u32 %r21,%r21,%r14; mov.u32 %r22,1; shl.b32 %r22,%r22,%r21;
    shl.b32 %r23,%r15,4; add.u32 %r23,%r23,%r16; cvt.u64.u32 %rd10,%r23; add.u64 %rd11,%rd7,%rd10; ld.global.u8 %r24,[%rd11]; and.b32 %r24,%r24,%r22; setp.eq.u32 %p4,%r24,0; @%p4 sub.s32 %r19,%r19,4;
    shl.b32 %r25,%r12,3; shl.b32 %r26,%r14,1; add.u32 %r25,%r25,%r26; add.u32 %r25,%r25,%r15;
    and.b32 %r27,%r25,3; shr.u32 %r28,%r25,2; and.b32 %r28,%r28,3; cvt.u64.u32 %rd12,%r27;
    add.u64 %rd13,%rd7,%rd12; ld.global.u8 %r29,[%rd13+96]; add.u64 %rd14,%rd13,4; ld.global.u8 %r30,[%rd14+96]; add.u64 %rd15,%rd13,8; ld.global.u8 %r31,[%rd15+96];
    setp.eq.u32 %p5,%r28,0; @%p5 bra kai_matvec_q3k_batch8_S0; setp.eq.u32 %p6,%r28,1; @%p6 bra kai_matvec_q3k_batch8_S1; setp.eq.u32 %p7,%r28,2; @%p7 bra kai_matvec_q3k_batch8_S2;
    shr.u32 %r32,%r30,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,6; and.b32 %r33,%r33,3; bra kai_matvec_q3k_batch8_SR;
kai_matvec_q3k_batch8_S0: and.b32 %r32,%r29,15; and.b32 %r33,%r31,3; bra kai_matvec_q3k_batch8_SR;
kai_matvec_q3k_batch8_S1: and.b32 %r32,%r30,15; shr.u32 %r33,%r31,2; and.b32 %r33,%r33,3; bra kai_matvec_q3k_batch8_SR;
kai_matvec_q3k_batch8_S2: shr.u32 %r32,%r29,4; and.b32 %r32,%r32,15; shr.u32 %r33,%r31,4; and.b32 %r33,%r33,3;
kai_matvec_q3k_batch8_SR: shl.b32 %r33,%r33,4; or.b32 %r32,%r32,%r33; sub.s32 %r32,%r32,32; cvt.rn.f32.s32 %f3,%r32; cvt.rn.f32.s32 %f4,%r19; mul.f32 %f5,%f2,%f3; mul.f32 %f9,%f5,%f4;
    mul.wide.u32 %rd20,%r9,4;
    add.u64 %rd21,%rd24,%rd20; @%p8 ld.global.f32 %f10,[%rd21]; @%p8 fma.rn.f32 %f1,%f9,%f10,%f1;
    add.u64 %rd21,%rd25,%rd20; @%p9 ld.global.f32 %f14,[%rd21]; @%p9 fma.rn.f32 %f11,%f9,%f14,%f11;
    add.u64 %rd21,%rd26,%rd20; @%p10 ld.global.f32 %f15,[%rd21]; @%p10 fma.rn.f32 %f12,%f9,%f15,%f12;
    add.u64 %rd21,%rd27,%rd20; @%p11 ld.global.f32 %f16,[%rd21]; @%p11 fma.rn.f32 %f13,%f9,%f16,%f13;
    add.u64 %rd21,%rd28,%rd20; @%p12 ld.global.f32 %f21,[%rd21]; @%p12 fma.rn.f32 %f17,%f9,%f21,%f17;
    add.u64 %rd21,%rd29,%rd20; @%p13 ld.global.f32 %f22,[%rd21]; @%p13 fma.rn.f32 %f18,%f9,%f22,%f18;
    add.u64 %rd21,%rd30,%rd20; @%p14 ld.global.f32 %f23,[%rd21]; @%p14 fma.rn.f32 %f19,%f9,%f23,%f19;
    add.u64 %rd21,%rd31,%rd20; @%p15 ld.global.f32 %f24,[%rd21]; @%p15 fma.rn.f32 %f20,%f9,%f24,%f20;
    add.u32 %r9,%r9,1; bra kai_matvec_q3k_batch8_LOOP;
kai_matvec_q3k_batch8_STORE:
    mul.wide.u32 %rd22,%r6,4;
    mul.wide.u32 %rd40,%r36,%r1; shl.b64 %rd40,%rd40,2; add.u64 %rd40,%rd3,%rd40; add.u64 %rd40,%rd40,%rd22; @%p8 st.global.f32 [%rd40],%f1;
    mul.wide.u32 %rd41,%r37,%r1; shl.b64 %rd41,%rd41,2; add.u64 %rd41,%rd3,%rd41; add.u64 %rd41,%rd41,%rd22; @%p9 st.global.f32 [%rd41],%f11;
    mul.wide.u32 %rd42,%r38,%r1; shl.b64 %rd42,%rd42,2; add.u64 %rd42,%rd3,%rd42; add.u64 %rd42,%rd42,%rd22; @%p10 st.global.f32 [%rd42],%f12;
    mul.wide.u32 %rd43,%r39,%r1; shl.b64 %rd43,%rd43,2; add.u64 %rd43,%rd3,%rd43; add.u64 %rd43,%rd43,%rd22; @%p11 st.global.f32 [%rd43],%f13;
    mul.wide.u32 %rd44,%r40,%r1; shl.b64 %rd44,%rd44,2; add.u64 %rd44,%rd3,%rd44; add.u64 %rd44,%rd44,%rd22; @%p12 st.global.f32 [%rd44],%f17;
    mul.wide.u32 %rd45,%r41,%r1; shl.b64 %rd45,%rd45,2; add.u64 %rd45,%rd3,%rd45; add.u64 %rd45,%rd45,%rd22; @%p13 st.global.f32 [%rd45],%f18;
    mul.wide.u32 %rd46,%r42,%r1; shl.b64 %rd46,%rd46,2; add.u64 %rd46,%rd3,%rd46; add.u64 %rd46,%rd46,%rd22; @%p14 st.global.f32 [%rd46],%f19;
    mul.wide.u32 %rd47,%r43,%r1; shl.b64 %rd47,%rd47,2; add.u64 %rd47,%rd3,%rd47; add.u64 %rd47,%rd47,%rd22; @%p15 st.global.f32 [%rd47],%f20;
kai_matvec_q3k_batch8_DONE: ret;
}

.visible .entry kai_matvec_iq4_nl(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<6>;
    .reg .b16 %h<5>;
    .reg .b32 %r<35>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra iq4_nl_DONE;
    div.u32 %r7,%r2,32; mul.lo.u32 %r8,%r7,18; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
iq4_nl_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra iq4_nl_STORE;
    div.u32 %r10,%r9,32; rem.u32 %r11,%r9,32; mul.wide.u32 %rd6,%r10,18; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1;
    and.b32 %r21,%r11,15; cvt.u64.u32 %rd8,%r21; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r12,[%rd9+2];
    setp.ge.u32 %p3,%r11,16;
    @%p3 shr.u32 %r12,%r12,4; and.b32 %r12,%r12,15;
    mov.s32 %r13,0;
    setp.eq.u32 %p4,%r12,0; @%p4 mov.s32 %r13,-127;
    setp.eq.u32 %p4,%r12,1; @%p4 mov.s32 %r13,-104;
    setp.eq.u32 %p4,%r12,2; @%p4 mov.s32 %r13,-83;
    setp.eq.u32 %p4,%r12,3; @%p4 mov.s32 %r13,-65;
    setp.eq.u32 %p4,%r12,4; @%p4 mov.s32 %r13,-49;
    setp.eq.u32 %p4,%r12,5; @%p4 mov.s32 %r13,-35;
    setp.eq.u32 %p4,%r12,6; @%p4 mov.s32 %r13,-22;
    setp.eq.u32 %p4,%r12,7; @%p4 mov.s32 %r13,-10;
    setp.eq.u32 %p4,%r12,8; @%p4 mov.s32 %r13,1;
    setp.eq.u32 %p4,%r12,9; @%p4 mov.s32 %r13,13;
    setp.eq.u32 %p4,%r12,10; @%p4 mov.s32 %r13,25;
    setp.eq.u32 %p4,%r12,11; @%p4 mov.s32 %r13,38;
    setp.eq.u32 %p4,%r12,12; @%p4 mov.s32 %r13,53;
    setp.eq.u32 %p4,%r12,13; @%p4 mov.s32 %r13,69;
    setp.eq.u32 %p4,%r12,14; @%p4 mov.s32 %r13,89;
    setp.eq.u32 %p4,%r12,15; @%p4 mov.s32 %r13,113;
    cvt.rn.f32.s32 %f4,%r13; mul.f32 %f5,%f2,%f4;
    mul.wide.u32 %rd10,%r9,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f6,[%rd11]; fma.rn.f32 %f1,%f5,%f6,%f1;
    add.u32 %r9,%r9,1; bra iq4_nl_LOOP;
iq4_nl_STORE:
    mul.wide.u32 %rd12,%r6,4; add.u64 %rd13,%rd3,%rd12; st.global.f32 [%rd13],%f1;
iq4_nl_DONE: ret;
}

.visible .entry kai_matvec_iq4_xs(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<6>;
    .reg .b16 %h<5>;
    .reg .b32 %r<35>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r1; @%p1 bra iq4_xs_DONE;
    div.u32 %r7,%r2,256; mul.lo.u32 %r8,%r7,136; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0;
iq4_xs_LOOP:
    setp.ge.u32 %p2,%r9,%r2; @%p2 bra iq4_xs_STORE;
    div.u32 %r10,%r9,256; rem.u32 %r11,%r9,256; mul.wide.u32 %rd6,%r10,136; add.u64 %rd7,%rd5,%rd6;
    ld.global.u16 %h1,[%rd7]; cvt.f32.f16 %f2,%h1;
    div.u32 %r14,%r11,32; rem.u32 %r15,%r11,32;
    shr.u32 %r16,%r14,1; cvt.u64.u32 %rd8,%r16; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r17,[%rd9+4];
    and.b32 %r18,%r14,1; mul.lo.u32 %r18,%r18,4; shr.u32 %r17,%r17,%r18; and.b32 %r17,%r17,15;
    ld.global.u16 %h2,[%rd7+2]; cvt.u32.u16 %r19,%h2;
    mul.lo.u32 %r20,%r14,2; shr.u32 %r19,%r19,%r20; and.b32 %r19,%r19,3; shl.b32 %r19,%r19,4;
    or.b32 %r17,%r17,%r19; sub.s32 %r17,%r17,32;
    cvt.rn.f32.s32 %f3,%r17; mul.f32 %f2,%f2,%f3;
    and.b32 %r21,%r15,15; mul.lo.u32 %r22,%r14,16; add.u32 %r21,%r21,%r22;
    cvt.u64.u32 %rd8,%r21; add.u64 %rd9,%rd7,%rd8; ld.global.u8 %r12,[%rd9+8];
    setp.ge.u32 %p3,%r15,16;
    @%p3 shr.u32 %r12,%r12,4; and.b32 %r12,%r12,15;
    mov.s32 %r13,0;
    setp.eq.u32 %p4,%r12,0; @%p4 mov.s32 %r13,-127;
    setp.eq.u32 %p4,%r12,1; @%p4 mov.s32 %r13,-104;
    setp.eq.u32 %p4,%r12,2; @%p4 mov.s32 %r13,-83;
    setp.eq.u32 %p4,%r12,3; @%p4 mov.s32 %r13,-65;
    setp.eq.u32 %p4,%r12,4; @%p4 mov.s32 %r13,-49;
    setp.eq.u32 %p4,%r12,5; @%p4 mov.s32 %r13,-35;
    setp.eq.u32 %p4,%r12,6; @%p4 mov.s32 %r13,-22;
    setp.eq.u32 %p4,%r12,7; @%p4 mov.s32 %r13,-10;
    setp.eq.u32 %p4,%r12,8; @%p4 mov.s32 %r13,1;
    setp.eq.u32 %p4,%r12,9; @%p4 mov.s32 %r13,13;
    setp.eq.u32 %p4,%r12,10; @%p4 mov.s32 %r13,25;
    setp.eq.u32 %p4,%r12,11; @%p4 mov.s32 %r13,38;
    setp.eq.u32 %p4,%r12,12; @%p4 mov.s32 %r13,53;
    setp.eq.u32 %p4,%r12,13; @%p4 mov.s32 %r13,69;
    setp.eq.u32 %p4,%r12,14; @%p4 mov.s32 %r13,89;
    setp.eq.u32 %p4,%r12,15; @%p4 mov.s32 %r13,113;
    cvt.rn.f32.s32 %f4,%r13; mul.f32 %f5,%f2,%f4;
    mul.wide.u32 %rd10,%r9,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f6,[%rd11]; fma.rn.f32 %f1,%f5,%f6,%f1;
    add.u32 %r9,%r9,1; bra iq4_xs_LOOP;
iq4_xs_STORE:
    mul.wide.u32 %rd12,%r6,4; add.u64 %rd13,%rd3,%rd12; st.global.f32 [%rd13],%f1;
iq4_xs_DONE: ret;
}

""";
    private final PhoenixCudaDriver cuda; private final Arena arena=Arena.ofShared();
    private MemorySegment context,module; private final Map<String,MemorySegment> functions=new HashMap<>();
    private final Map<String,HotParams> hotParams=new HashMap<>();
    private final boolean ownsContext, ownsDriver; private boolean closed;
    private static final String[] NAMES={"q4_0","q4_1","q5_0","q5_1","q8_0","q8_1","q2k","q3k","q5k","q8k","q2k_batch4","q3k_batch4","q2k_batch8","q3k_batch8","iq4_nl","iq4_xs"};

    private PhoenixCudaAllQ(PhoenixCudaDriver d, MemorySegment sharedContext,
            boolean ownsContext, boolean ownsDriver) throws Throwable {
        cuda=d; this.ownsContext=ownsContext; this.ownsDriver=ownsDriver;
        PhoenixCudaDriver.check((int)cuda.cuInit.invokeExact(0),"cuInit");
        try(Arena c=Arena.ofConfined()){
            if(sharedContext==null || sharedContext==MemorySegment.NULL){
                MemorySegment dev=c.allocate(ValueLayout.JAVA_INT);
                PhoenixCudaDriver.check((int)cuda.cuDeviceGet.invokeExact(dev,0),"cuDeviceGet");
                MemorySegment co=c.allocate(ValueLayout.ADDRESS);
                PhoenixCudaDriver.check((int)cuda.cuCtxCreate.invokeExact(co,0,dev.get(ValueLayout.JAVA_INT,0)),"cuCtxCreate");
                context=co.get(ValueLayout.ADDRESS,0);
            } else {
                context=sharedContext;
                PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(allq-shared-open)");
            }
            byte[] b=(PTX+"\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment p=c.allocate(b.length,1); MemorySegment.copy(b,0,p,ValueLayout.JAVA_BYTE,0,b.length);
            MemorySegment mo=c.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)cuda.cuModuleLoadData.invokeExact(mo,p),"cuModuleLoadData(allq)");
            module=mo.get(ValueLayout.ADDRESS,0);
            for(String n:NAMES){
                MemorySegment fo=c.allocate(ValueLayout.ADDRESS); MemorySegment nm=c.allocateFrom("kai_matvec_"+n);
                PhoenixCudaDriver.check((int)cuda.cuModuleGetFunction.invokeExact(fo,module,nm),"cuModuleGetFunction("+n+")");
                functions.put(n,fo.get(ValueLayout.ADDRESS,0));
                hotParams.put(n,new HotParams(arena));
            }
        }
    }
    public static PhoenixCudaAllQ open() { PhoenixCudaDriver d=null; try{ d=PhoenixCudaDriver.open(); return new PhoenixCudaAllQ(d,null,true,true); }catch(Throwable x){ if(d!=null)try{d.close();}catch(Throwable ignored){} throw new IllegalStateException("CUDA all-Q backend unavailable",x); } }

    /** Loads the All-Q PTX module into the exact production MatVec context. */
    public static PhoenixCudaAllQ openShared(PhoenixCudaF32MatVec peer){
        if(peer==null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        try { return new PhoenixCudaAllQ(peer.sharedDriver(),peer.sharedContext(),false,false); }
        catch(Throwable x){ throw new IllegalStateException("CUDA shared All-Q backend unavailable",x); }
    }

    public boolean supports(String key){ return key!=null && functions.containsKey(key); }
    public long upload(MemorySegment src){ ensure(); try(Arena c=Arena.ofConfined()){ MemorySegment o=c.allocate(ValueLayout.JAVA_LONG); PhoenixCudaDriver.check((int)cuda.cuMemAlloc.invokeExact(o,src.byteSize()),"cuMemAlloc(allq-weight)"); long a=o.get(ValueLayout.JAVA_LONG,0); try{ PhoenixCudaDriver.check((int)cuda.cuMemcpyHtoD.invokeExact(a,src,src.byteSize()),"cuMemcpyHtoD(allq-weight)"); return a; }catch(Throwable x){ free(a); throw x; } }catch(Throwable x){throw prop(x);} }
    public long allocFloats(int n){ ensure(); try(Arena c=Arena.ofConfined()){ MemorySegment o=c.allocate(ValueLayout.JAVA_LONG); PhoenixCudaDriver.check((int)cuda.cuMemAlloc.invokeExact(o,(long)n*4L),"cuMemAlloc(allq-f32)"); return o.get(ValueLayout.JAVA_LONG,0); }catch(Throwable x){throw prop(x);} }
    public void copyFrom(float[] v,long dst,MemorySegment host){ ensure(); try{ host.asSlice(0,(long)v.length*4L).copyFrom(MemorySegment.ofArray(v)); PhoenixCudaDriver.check((int)cuda.cuMemcpyHtoD.invokeExact(dst,host,(long)v.length*4L),"cuMemcpyHtoD(allq-x)"); }catch(Throwable x){throw prop(x);} }
    public void copyTo(long src,float[] v,MemorySegment host){ ensure(); try{ PhoenixCudaDriver.check((int)cuda.cuMemcpyDtoH.invokeExact(host,src,(long)v.length*4L),"cuMemcpyDtoH(allq-y)"); MemorySegment.ofArray(v).copyFrom(host.asSlice(0,(long)v.length*4L)); }catch(Throwable x){throw prop(x);} }
    public void matvec(String key,long matrix,int rows,int cols,long vector,long output){
        ensure(); MemorySegment f=functions.get(key); if(f==null) throw new IllegalArgumentException("Unsupported CUDA Q type: "+key);
        try(Arena c=Arena.ofConfined()){
            MemorySegment pm=sl(c,matrix),pv=sl(c,vector),po=sl(c,output),pr=si(c,rows),pc=si(c,cols),ps=c.allocate(ValueLayout.ADDRESS,5);
            ps.setAtIndex(ValueLayout.ADDRESS,0,pm);ps.setAtIndex(ValueLayout.ADDRESS,1,pv);ps.setAtIndex(ValueLayout.ADDRESS,2,po);ps.setAtIndex(ValueLayout.ADDRESS,3,pr);ps.setAtIndex(ValueLayout.ADDRESS,4,pc);
            int block=128,grid=(rows+127)/128;
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(f,grid,1,1,block,1,1,0,MemorySegment.NULL,ps,MemorySegment.NULL),"cuLaunchKernel(allq-"+key+")");
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),"cuCtxSynchronize(allq)");
        }catch(Throwable x){throw prop(x);}
    }

    /** V6.32.0 persistent-parameter dispatch in the shared production context. */
    public synchronized void matvecNoSyncHot(String key, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation){
        ensure(); validateResident(matrix,rows,cols,vector,output,key);
        MemorySegment f=functions.get(key); HotParams hp=hotParams.get(key);
        if(f==null || hp==null) throw new IllegalArgumentException("Unsupported CUDA Q type: "+key);
        hp.set(matrix.address(),vector.address(),output.address(),rows,cols);
        int block=128,grid=(rows+127)/128;
        try { PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(f,grid,1,1,block,1,1,0,
                MemorySegment.NULL,hp.params,MemorySegment.NULL), operation==null?"cuLaunchKernel(allq-"+key+"-nosync)":operation); }
        catch(Throwable x){ throw prop(x); }
    }

    public synchronized void matvecSyncHot(String key, PhoenixCudaBuffer matrix, int rows, int cols,
            PhoenixCudaBuffer vector, PhoenixCudaBuffer output, String operation){
        matvecNoSyncHot(key,matrix,rows,cols,vector,output,operation);
        try { PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),"cuCtxSynchronize(allq-hot)"); }
        catch(Throwable x){ throw prop(x); }
    }

    /** V6.32.0 experimental BatchN reuse4. One row-thread decodes each Q2/Q3
     * weight once and accumulates up to four prompt vectors before moving on.
     * Completion is intentionally left to the following D2H fence. */
    public synchronized void matvecBatchNReuse4(String key, PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer vectors, PhoenixCudaBuffer output, String operation){
        ensure();
        if(!"q2k".equals(key) && !"q3k".equals(key)) throw new IllegalArgumentException("BatchN reuse4 supports Q2_K/Q3_K only: "+key);
        if(batch<=0 || rows<=0 || cols<=0 || (cols&255)!=0) throw new IllegalArgumentException("All-Q BatchN shape mismatch");
        long inBytes=Math.multiplyExact(Math.multiplyExact((long)batch,cols),4L);
        long outBytes=Math.multiplyExact(Math.multiplyExact((long)batch,rows),4L);
        if(matrix==null||vectors==null||output==null||!matrix.resident()||!vectors.resident()||!output.resident()
                ||vectors.byteSize()<inBytes||output.byteSize()<outBytes) throw new IllegalArgumentException("All-Q BatchN resident buffer mismatch");
        MemorySegment f=functions.get(key+"_batch4"); if(f==null) throw new IllegalStateException("All-Q BatchN kernel unavailable: "+key);
        try(Arena c=Arena.ofConfined()){
            MemorySegment pm=sl(c,matrix.address()),pv=sl(c,vectors.address()),po=sl(c,output.address()),pr=si(c,rows),pc=si(c,cols),pb=si(c,batch),ps=c.allocate(ValueLayout.ADDRESS,6);
            ps.setAtIndex(ValueLayout.ADDRESS,0,pm);ps.setAtIndex(ValueLayout.ADDRESS,1,pv);ps.setAtIndex(ValueLayout.ADDRESS,2,po);ps.setAtIndex(ValueLayout.ADDRESS,3,pr);ps.setAtIndex(ValueLayout.ADDRESS,4,pc);ps.setAtIndex(ValueLayout.ADDRESS,5,pb);
            int block=128,gridX=(rows+block-1)/block,gridY=(batch+3)/4;
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(f,gridX,gridY,1,block,1,1,0,MemorySegment.NULL,ps,MemorySegment.NULL),operation==null?"cuLaunchKernel(allq-"+key+"-batch4)":operation);
        }catch(Throwable x){throw prop(x);}
    }


    /** V6.32.0 experimental BatchN reuse8. One row-thread decodes each Q2/Q3
     * weight once and accumulates up to eight prompt vectors. */
    public synchronized void matvecBatchNReuse8(String key, PhoenixCudaBuffer matrix, int rows, int cols, int batch,
            PhoenixCudaBuffer vectors, PhoenixCudaBuffer output, String operation){
        ensure();
        if(!"q2k".equals(key) && !"q3k".equals(key)) throw new IllegalArgumentException("BatchN reuse8 supports Q2_K/Q3_K only: "+key);
        if(batch<=0 || rows<=0 || cols<=0 || (cols&255)!=0) throw new IllegalArgumentException("All-Q BatchN reuse8 shape mismatch");
        long inBytes=Math.multiplyExact(Math.multiplyExact((long)batch,cols),4L);
        long outBytes=Math.multiplyExact(Math.multiplyExact((long)batch,rows),4L);
        if(matrix==null||vectors==null||output==null||!matrix.resident()||!vectors.resident()||!output.resident()
                ||vectors.byteSize()<inBytes||output.byteSize()<outBytes) throw new IllegalArgumentException("All-Q BatchN reuse8 resident buffer mismatch");
        MemorySegment f=functions.get(key+"_batch8"); if(f==null) throw new IllegalStateException("All-Q BatchN reuse8 kernel unavailable: "+key);
        try(Arena c=Arena.ofConfined()){
            MemorySegment pm=sl(c,matrix.address()),pv=sl(c,vectors.address()),po=sl(c,output.address()),pr=si(c,rows),pc=si(c,cols),pb=si(c,batch),ps=c.allocate(ValueLayout.ADDRESS,6);
            ps.setAtIndex(ValueLayout.ADDRESS,0,pm);ps.setAtIndex(ValueLayout.ADDRESS,1,pv);ps.setAtIndex(ValueLayout.ADDRESS,2,po);ps.setAtIndex(ValueLayout.ADDRESS,3,pr);ps.setAtIndex(ValueLayout.ADDRESS,4,pc);ps.setAtIndex(ValueLayout.ADDRESS,5,pb);
            int block=128,gridX=(rows+block-1)/block,gridY=(batch+7)/8;
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(f,gridX,gridY,1,block,1,1,0,MemorySegment.NULL,ps,MemorySegment.NULL),operation==null?"cuLaunchKernel(allq-"+key+"-batch8)":operation);
        }catch(Throwable x){throw prop(x);}
    }

    private static void validateResident(PhoenixCudaBuffer matrix,int rows,int cols,
            PhoenixCudaBuffer vector,PhoenixCudaBuffer output,String key){
        if(matrix==null||vector==null||output==null||!matrix.resident()||!vector.resident()||!output.resident())
            throw new IllegalArgumentException("CUDA All-Q resident buffer unavailable: "+key);
        if(rows<=0||cols<=0||vector.byteSize()<(long)cols*4L||output.byteSize()<(long)rows*4L)
            throw new IllegalArgumentException("CUDA All-Q resident shape/buffer mismatch: "+key+" "+rows+"x"+cols);
    }
    public void free(long a){ if(a==0)return; try{ PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(allq-free)"); PhoenixCudaDriver.check((int)cuda.cuMemFree.invokeExact(a),"cuMemFree(allq)"); }catch(Throwable x){throw prop(x);} }
    private static MemorySegment sl(Arena a,long v){MemorySegment s=a.allocate(ValueLayout.JAVA_LONG);s.set(ValueLayout.JAVA_LONG,0,v);return s;} private static MemorySegment si(Arena a,int v){MemorySegment s=a.allocate(ValueLayout.JAVA_INT);s.set(ValueLayout.JAVA_INT,0,v);return s;}
    private void ensure(){if(closed)throw new IllegalStateException("CUDA all-Q closed"); try{PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(allq)");}catch(Throwable x){throw prop(x);}}
    private static RuntimeException prop(Throwable x){return x instanceof RuntimeException r?r:new IllegalStateException(x);}

    private static final class HotParams {
        final MemorySegment matrix,vector,output,rows,cols,params;
        HotParams(Arena a){
            matrix=a.allocate(ValueLayout.JAVA_LONG); vector=a.allocate(ValueLayout.JAVA_LONG); output=a.allocate(ValueLayout.JAVA_LONG);
            rows=a.allocate(ValueLayout.JAVA_INT); cols=a.allocate(ValueLayout.JAVA_INT); params=a.allocate(5L*ValueLayout.ADDRESS.byteSize(),ValueLayout.ADDRESS.byteAlignment());
            params.setAtIndex(ValueLayout.ADDRESS,0,matrix);params.setAtIndex(ValueLayout.ADDRESS,1,vector);params.setAtIndex(ValueLayout.ADDRESS,2,output);
            params.setAtIndex(ValueLayout.ADDRESS,3,rows);params.setAtIndex(ValueLayout.ADDRESS,4,cols);
        }
        void set(long m,long v,long o,int r,int c){matrix.set(ValueLayout.JAVA_LONG,0,m);vector.set(ValueLayout.JAVA_LONG,0,v);output.set(ValueLayout.JAVA_LONG,0,o);rows.set(ValueLayout.JAVA_INT,0,r);cols.set(ValueLayout.JAVA_INT,0,c);}
    }

    @Override public synchronized void close(){
        if(closed)return;closed=true;
        try{if(module!=null&&!module.equals(MemorySegment.NULL)){PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(allq-close)");cuda.cuModuleUnload.invokeExact(module);}}catch(Throwable ignored){}
        if(ownsContext)try{if(context!=null&&!context.equals(MemorySegment.NULL))cuda.cuCtxDestroy.invokeExact(context);}catch(Throwable ignored){}
        try{arena.close();}catch(Throwable ignored){}
        if(ownsDriver)try{cuda.close();}catch(Throwable ignored){}
    }
}
