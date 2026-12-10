package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * V6.32.0 CUDA/FFM primitive pack dedicated to the SFace inference chain.
 * It shares the already-proven Phoenix CUDA Driver context owned by
 * PhoenixCudaF32MatVec. No JNI/JNA/CUDA runtime/ONNX Runtime is used.
 */
public final class PhoenixCudaFaceOps implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

// NCHW pointwise 1x1 grouped convolution. One CUDA thread = one output value.
.visible .entry kai_face_conv1x1_nchw_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_y,
    .param .u32 p_in_c, .param .u32 p_h, .param .u32 p_wd,
    .param .u32 p_out_c, .param .u32 p_groups)
{
    .reg .pred %p<4>; .reg .b32 %r<24>; .reg .b64 %rd<24>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_b]; ld.param.u64 %rd4,[p_y];
    ld.param.u32 %r1,[p_in_c]; ld.param.u32 %r2,[p_h]; ld.param.u32 %r3,[p_wd];
    ld.param.u32 %r4,[p_out_c]; ld.param.u32 %r5,[p_groups];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x; mad.lo.s32 %r9,%r6,%r7,%r8;
    mul.lo.u32 %r10,%r2,%r3; mul.lo.u32 %r11,%r4,%r10; setp.ge.u32 %p1,%r9,%r11; @%p1 bra C1_DONE;
    div.u32 %r12,%r9,%r10; rem.u32 %r13,%r9,%r10; // oc, spatial
    div.u32 %r14,%r1,%r5; div.u32 %r15,%r4,%r5; div.u32 %r16,%r12,%r15; // in/group,out/group,group
    mul.lo.u32 %r17,%r16,%r14; mul.lo.u32 %r18,%r12,%r14;
    mov.f32 %f1,0f00000000; setp.eq.u64 %p2,%rd3,0; @%p2 bra C1_BIAS_DONE;
    mul.wide.u32 %rd5,%r12,4; add.u64 %rd6,%rd3,%rd5; ld.global.f32 %f1,[%rd6];
C1_BIAS_DONE:
    mov.u32 %r19,0;
C1_IC: setp.ge.u32 %p3,%r19,%r14; @%p3 bra C1_STORE;
    add.u32 %r20,%r17,%r19; mul.lo.u32 %r21,%r20,%r10; add.u32 %r21,%r21,%r13;
    add.u32 %r22,%r18,%r19; mul.wide.u32 %rd7,%r21,4; mul.wide.u32 %rd8,%r22,4;
    add.u64 %rd9,%rd1,%rd7; add.u64 %rd10,%rd2,%rd8; ld.global.f32 %f2,[%rd9]; ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r19,%r19,1; bra C1_IC;
C1_STORE: mul.wide.u32 %rd11,%r9,4; add.u64 %rd12,%rd4,%rd11; st.global.f32 [%rd12],%f1;
C1_DONE: ret;
}

// Generic NCHW grouped Conv2D. One CUDA thread = one output value.
.visible .entry kai_face_conv2d_nchw_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_y,
    .param .u32 p_in_c, .param .u32 p_in_h, .param .u32 p_in_w,
    .param .u32 p_out_c, .param .u32 p_out_h, .param .u32 p_out_w,
    .param .u32 p_kh, .param .u32 p_kw, .param .u32 p_sh, .param .u32 p_sw,
    .param .u32 p_pt, .param .u32 p_pl, .param .u32 p_dh, .param .u32 p_dw,
    .param .u32 p_groups)
{
    .reg .pred %p<10>; .reg .b32 %r<40>; .reg .b64 %rd<30>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_b]; ld.param.u64 %rd4,[p_y];
    ld.param.u32 %r1,[p_in_c]; ld.param.u32 %r2,[p_in_h]; ld.param.u32 %r3,[p_in_w];
    ld.param.u32 %r4,[p_out_c]; ld.param.u32 %r5,[p_out_h]; ld.param.u32 %r6,[p_out_w];
    ld.param.u32 %r7,[p_kh]; ld.param.u32 %r8,[p_kw]; ld.param.u32 %r9,[p_sh]; ld.param.u32 %r10,[p_sw];
    ld.param.u32 %r11,[p_pt]; ld.param.u32 %r12,[p_pl]; ld.param.u32 %r13,[p_dh]; ld.param.u32 %r14,[p_dw]; ld.param.u32 %r15,[p_groups];
    mov.u32 %r16,%ctaid.x; mov.u32 %r17,%ntid.x; mov.u32 %r18,%tid.x; mad.lo.s32 %r19,%r16,%r17,%r18;
    mul.lo.u32 %r20,%r5,%r6; mul.lo.u32 %r21,%r4,%r20; setp.ge.u32 %p1,%r19,%r21; @%p1 bra C2_DONE;
    div.u32 %r22,%r19,%r20; rem.u32 %r23,%r19,%r20; div.u32 %r24,%r23,%r6; rem.u32 %r25,%r23,%r6; // oc,oy,ox
    div.u32 %r26,%r1,%r15; div.u32 %r27,%r4,%r15; div.u32 %r28,%r22,%r27; mul.lo.u32 %r29,%r28,%r26;
    mul.lo.u32 %r30,%r2,%r3; mul.lo.u32 %r31,%r7,%r8; mul.lo.u32 %r32,%r22,%r26; mul.lo.u32 %r32,%r32,%r31;
    mov.f32 %f1,0f00000000; setp.eq.u64 %p2,%rd3,0; @%p2 bra C2_BIAS_DONE;
    mul.wide.u32 %rd5,%r22,4; add.u64 %rd6,%rd3,%rd5; ld.global.f32 %f1,[%rd6];
C2_BIAS_DONE:
    mov.u32 %r33,0;
C2_IC: setp.ge.u32 %p3,%r33,%r26; @%p3 bra C2_STORE;
    add.u32 %r34,%r29,%r33; mul.lo.u32 %r35,%r34,%r30; mul.lo.u32 %r36,%r33,%r31; add.u32 %r36,%r32,%r36;
    mov.u32 %r37,0;
C2_KY: setp.ge.u32 %p4,%r37,%r7; @%p4 bra C2_NEXT_IC;
    mul.lo.s32 %r38,%r24,%r9; sub.s32 %r38,%r38,%r11; mad.lo.s32 %r38,%r37,%r13,%r38;
    setp.lt.s32 %p5,%r38,0; @%p5 bra C2_NEXT_KY; setp.ge.u32 %p6,%r38,%r2; @%p6 bra C2_NEXT_KY;
    mov.u32 %r39,0;
C2_KX: setp.ge.u32 %p7,%r39,%r8; @%p7 bra C2_NEXT_KY;
    mul.lo.s32 %r16,%r25,%r10; sub.s32 %r16,%r16,%r12; mad.lo.s32 %r16,%r39,%r14,%r16;
    setp.lt.s32 %p8,%r16,0; @%p8 bra C2_INC_KX; setp.ge.u32 %p9,%r16,%r3; @%p9 bra C2_INC_KX;
    mad.lo.s32 %r17,%r38,%r3,%r16; add.u32 %r17,%r35,%r17;
    mad.lo.s32 %r18,%r37,%r8,%r39; add.u32 %r18,%r36,%r18;
    mul.wide.u32 %rd7,%r17,4; mul.wide.u32 %rd8,%r18,4; add.u64 %rd9,%rd1,%rd7; add.u64 %rd10,%rd2,%rd8;
    ld.global.f32 %f2,[%rd9]; ld.global.f32 %f3,[%rd10]; fma.rn.f32 %f1,%f2,%f3,%f1;
C2_INC_KX: add.u32 %r39,%r39,1; bra C2_KX;
C2_NEXT_KY: add.u32 %r37,%r37,1; bra C2_KY;
C2_NEXT_IC: add.u32 %r33,%r33,1; bra C2_IC;
C2_STORE: mul.wide.u32 %rd11,%r19,4; add.u64 %rd12,%rd4,%rd11; st.global.f32 [%rd12],%f1;
C2_DONE: ret;
}


// Batched NCHW pointwise 1x1 grouped convolution. One CUDA thread = one output value.
.visible .entry kai_face_conv1x1_nchw_batch_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_y,
    .param .u32 p_batch, .param .u32 p_in_c, .param .u32 p_h, .param .u32 p_wd,
    .param .u32 p_out_c, .param .u32 p_groups)
{
    .reg .pred %p<4>; .reg .b32 %r<32>; .reg .b64 %rd<24>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_b]; ld.param.u64 %rd4,[p_y];
    ld.param.u32 %r1,[p_batch]; ld.param.u32 %r2,[p_in_c]; ld.param.u32 %r3,[p_h]; ld.param.u32 %r4,[p_wd];
    ld.param.u32 %r5,[p_out_c]; ld.param.u32 %r6,[p_groups];
    mov.u32 %r7,%ctaid.x; mov.u32 %r8,%ntid.x; mov.u32 %r9,%tid.x; mad.lo.s32 %r10,%r7,%r8,%r9;
    mul.lo.u32 %r11,%r3,%r4; mul.lo.u32 %r12,%r5,%r11; mul.lo.u32 %r13,%r1,%r12; setp.ge.u32 %p1,%r10,%r13; @%p1 bra C1B_DONE;
    div.u32 %r14,%r10,%r12; rem.u32 %r15,%r10,%r12; div.u32 %r16,%r15,%r11; rem.u32 %r17,%r15,%r11;
    div.u32 %r18,%r2,%r6; div.u32 %r19,%r5,%r6; div.u32 %r20,%r16,%r19;
    mul.lo.u32 %r21,%r20,%r18; mul.lo.u32 %r22,%r16,%r18;
    mul.lo.u32 %r23,%r14,%r2; mul.lo.u32 %r23,%r23,%r11;
    mov.f32 %f1,0f00000000; setp.eq.u64 %p2,%rd3,0; @%p2 bra C1B_BIAS_DONE;
    mul.wide.u32 %rd5,%r16,4; add.u64 %rd6,%rd3,%rd5; ld.global.f32 %f1,[%rd6];
C1B_BIAS_DONE:
    mov.u32 %r24,0;
C1B_IC: setp.ge.u32 %p3,%r24,%r18; @%p3 bra C1B_STORE;
    add.u32 %r25,%r21,%r24; mul.lo.u32 %r26,%r25,%r11; add.u32 %r26,%r26,%r17; add.u32 %r26,%r26,%r23;
    add.u32 %r27,%r22,%r24; mul.wide.u32 %rd7,%r26,4; mul.wide.u32 %rd8,%r27,4;
    add.u64 %rd9,%rd1,%rd7; add.u64 %rd10,%rd2,%rd8; ld.global.f32 %f2,[%rd9]; ld.global.f32 %f3,[%rd10];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r24,%r24,1; bra C1B_IC;
C1B_STORE: mul.wide.u32 %rd11,%r10,4; add.u64 %rd12,%rd4,%rd11; st.global.f32 [%rd12],%f1;
C1B_DONE: ret;
}

// Batched generic NCHW grouped Conv2D. One CUDA thread = one output value.
.visible .entry kai_face_conv2d_nchw_batch_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .u64 p_y,
    .param .u32 p_batch, .param .u32 p_in_c, .param .u32 p_in_h, .param .u32 p_in_w,
    .param .u32 p_out_c, .param .u32 p_out_h, .param .u32 p_out_w,
    .param .u32 p_kh, .param .u32 p_kw, .param .u32 p_sh, .param .u32 p_sw,
    .param .u32 p_pt, .param .u32 p_pl, .param .u32 p_dh, .param .u32 p_dw,
    .param .u32 p_groups)
{
    .reg .pred %p<10>; .reg .b32 %r<48>; .reg .b64 %rd<32>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_b]; ld.param.u64 %rd4,[p_y];
    ld.param.u32 %r1,[p_batch]; ld.param.u32 %r2,[p_in_c]; ld.param.u32 %r3,[p_in_h]; ld.param.u32 %r4,[p_in_w];
    ld.param.u32 %r5,[p_out_c]; ld.param.u32 %r6,[p_out_h]; ld.param.u32 %r7,[p_out_w];
    ld.param.u32 %r8,[p_kh]; ld.param.u32 %r9,[p_kw]; ld.param.u32 %r10,[p_sh]; ld.param.u32 %r11,[p_sw];
    ld.param.u32 %r12,[p_pt]; ld.param.u32 %r13,[p_pl]; ld.param.u32 %r14,[p_dh]; ld.param.u32 %r15,[p_dw]; ld.param.u32 %r16,[p_groups];
    mov.u32 %r17,%ctaid.x; mov.u32 %r18,%ntid.x; mov.u32 %r19,%tid.x; mad.lo.s32 %r20,%r17,%r18,%r19;
    mul.lo.u32 %r21,%r6,%r7; mul.lo.u32 %r22,%r5,%r21; mul.lo.u32 %r23,%r1,%r22; setp.ge.u32 %p1,%r20,%r23; @%p1 bra C2B_DONE;
    div.u32 %r24,%r20,%r22; rem.u32 %r25,%r20,%r22; div.u32 %r26,%r25,%r21; rem.u32 %r27,%r25,%r21; div.u32 %r28,%r27,%r7; rem.u32 %r29,%r27,%r7;
    div.u32 %r30,%r2,%r16; div.u32 %r31,%r5,%r16; div.u32 %r32,%r26,%r31; mul.lo.u32 %r33,%r32,%r30;
    mul.lo.u32 %r34,%r3,%r4; mul.lo.u32 %r35,%r8,%r9; mul.lo.u32 %r36,%r26,%r30; mul.lo.u32 %r36,%r36,%r35;
    mul.lo.u32 %r37,%r24,%r2; mul.lo.u32 %r37,%r37,%r34;
    mov.f32 %f1,0f00000000; setp.eq.u64 %p2,%rd3,0; @%p2 bra C2B_BIAS_DONE;
    mul.wide.u32 %rd5,%r26,4; add.u64 %rd6,%rd3,%rd5; ld.global.f32 %f1,[%rd6];
C2B_BIAS_DONE:
    mov.u32 %r38,0;
C2B_IC: setp.ge.u32 %p3,%r38,%r30; @%p3 bra C2B_STORE;
    add.u32 %r39,%r33,%r38; mul.lo.u32 %r40,%r39,%r34; add.u32 %r40,%r40,%r37; mul.lo.u32 %r41,%r38,%r35; add.u32 %r41,%r36,%r41;
    mov.u32 %r42,0;
C2B_KY: setp.ge.u32 %p4,%r42,%r8; @%p4 bra C2B_NEXT_IC;
    mul.lo.s32 %r43,%r28,%r10; sub.s32 %r43,%r43,%r12; mad.lo.s32 %r43,%r42,%r14,%r43;
    setp.lt.s32 %p5,%r43,0; @%p5 bra C2B_NEXT_KY; setp.ge.u32 %p6,%r43,%r3; @%p6 bra C2B_NEXT_KY;
    mov.u32 %r44,0;
C2B_KX: setp.ge.u32 %p7,%r44,%r9; @%p7 bra C2B_NEXT_KY;
    mul.lo.s32 %r45,%r29,%r11; sub.s32 %r45,%r45,%r13; mad.lo.s32 %r45,%r44,%r15,%r45;
    setp.lt.s32 %p8,%r45,0; @%p8 bra C2B_INC_KX; setp.ge.u32 %p9,%r45,%r4; @%p9 bra C2B_INC_KX;
    mad.lo.s32 %r46,%r43,%r4,%r45; add.u32 %r46,%r40,%r46;
    mad.lo.s32 %r47,%r42,%r9,%r44; add.u32 %r47,%r41,%r47;
    mul.wide.u32 %rd7,%r46,4; mul.wide.u32 %rd8,%r47,4; add.u64 %rd9,%rd1,%rd7; add.u64 %rd10,%rd2,%rd8;
    ld.global.f32 %f2,[%rd9]; ld.global.f32 %f3,[%rd10]; fma.rn.f32 %f1,%f2,%f3,%f1;
C2B_INC_KX: add.u32 %r44,%r44,1; bra C2B_KX;
C2B_NEXT_KY: add.u32 %r42,%r42,1; bra C2B_KY;
C2B_NEXT_IC: add.u32 %r38,%r38,1; bra C2B_IC;
C2B_STORE: mul.wide.u32 %rd11,%r20,4; add.u64 %rd12,%rd4,%rd11; st.global.f32 [%rd12],%f1;
C2B_DONE: ret;
}

// In-place BN affine after CPU-side folding of scale/mean/variance/bias.
.visible .entry kai_face_bn_affine_f32(
    .param .u64 p_x, .param .u64 p_mul, .param .u64 p_add,
    .param .u32 p_n, .param .u32 p_channels, .param .u32 p_inner)
{
    .reg .pred %p<2>; .reg .b32 %r<12>; .reg .b64 %rd<14>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_mul]; ld.param.u64 %rd3,[p_add];
    ld.param.u32 %r1,[p_n]; ld.param.u32 %r2,[p_channels]; ld.param.u32 %r3,[p_inner];
    mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.s32 %r7,%r4,%r5,%r6;
    setp.ge.u32 %p1,%r7,%r1; @%p1 bra BN_DONE; div.u32 %r8,%r7,%r3; rem.u32 %r9,%r8,%r2;
    mul.wide.u32 %rd4,%r7,4; mul.wide.u32 %rd5,%r9,4; add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; add.u64 %rd8,%rd3,%rd5;
    ld.global.f32 %f1,[%rd6]; ld.global.f32 %f2,[%rd7]; ld.global.f32 %f3,[%rd8]; fma.rn.f32 %f4,%f1,%f2,%f3; st.global.f32 [%rd6],%f4;
BN_DONE: ret;
}

.visible .entry kai_face_prelu_f32(
    .param .u64 p_x, .param .u64 p_slope,
    .param .u32 p_n, .param .u32 p_channels, .param .u32 p_inner, .param .u32 p_slope_n)
{
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .b64 %rd<12>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_slope]; ld.param.u32 %r1,[p_n]; ld.param.u32 %r2,[p_channels]; ld.param.u32 %r3,[p_inner]; ld.param.u32 %r4,[p_slope_n];
    mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.s32 %r8,%r5,%r6,%r7; setp.ge.u32 %p1,%r8,%r1; @%p1 bra PR_DONE;
    div.u32 %r9,%r8,%r3; rem.u32 %r10,%r9,%r2; setp.eq.u32 %p2,%r4,1; @%p2 mov.u32 %r10,0;
    mul.wide.u32 %rd3,%r8,4; mul.wide.u32 %rd4,%r10,4; add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4;
    ld.global.f32 %f1,[%rd5]; setp.ge.f32 %p3,%f1,0f00000000; @%p3 bra PR_DONE; ld.global.f32 %f2,[%rd6]; mul.f32 %f3,%f1,%f2; st.global.f32 [%rd5],%f3;
PR_DONE: ret;
}

// In-place binary with scalar/channel/full broadcast RHS. op: 0=add,1=sub,2=mul.
.visible .entry kai_face_binary_f32(
    .param .u64 p_x, .param .u64 p_rhs, .param .u32 p_n,
    .param .u32 p_channels, .param .u32 p_inner, .param .u32 p_mode, .param .u32 p_op)
{
    .reg .pred %p<6>; .reg .b32 %r<14>; .reg .b64 %rd<12>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_rhs]; ld.param.u32 %r1,[p_n]; ld.param.u32 %r2,[p_channels]; ld.param.u32 %r3,[p_inner]; ld.param.u32 %r4,[p_mode]; ld.param.u32 %r5,[p_op];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x; mad.lo.s32 %r9,%r6,%r7,%r8; setp.ge.u32 %p1,%r9,%r1; @%p1 bra BI_DONE;
    mov.u32 %r10,%r9; setp.eq.u32 %p2,%r4,1; @%p2 mov.u32 %r10,0; setp.ne.u32 %p3,%r4,2; @%p3 bra BI_INDEX_READY;
    div.u32 %r11,%r9,%r3; rem.u32 %r10,%r11,%r2;
BI_INDEX_READY:
    mul.wide.u32 %rd3,%r9,4; mul.wide.u32 %rd4,%r10,4; add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4; ld.global.f32 %f1,[%rd5]; ld.global.f32 %f2,[%rd6];
    setp.eq.u32 %p4,%r5,0; @%p4 bra BI_ADD; setp.eq.u32 %p5,%r5,1; @%p5 bra BI_SUB; mul.f32 %f3,%f1,%f2; bra BI_STORE;
BI_ADD: add.f32 %f3,%f1,%f2; bra BI_STORE;
BI_SUB: sub.f32 %f3,%f1,%f2;
BI_STORE: st.global.f32 [%rd5],%f3;
BI_DONE: ret;
}

// m=1 SFace Gemm. Supports transB=0/1 and optional bias C scalar/vector.
.visible .entry kai_face_gemm1_f32(
    .param .u64 p_a, .param .u64 p_w, .param .u64 p_c, .param .u64 p_y,
    .param .u32 p_k, .param .u32 p_n, .param .u32 p_w_cols,
    .param .u32 p_trans_b, .param .f32 p_alpha, .param .f32 p_beta, .param .u32 p_c_n)
{
    .reg .pred %p<5>; .reg .b32 %r<18>; .reg .b64 %rd<18>; .reg .f32 %f<8>;
    ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_c]; ld.param.u64 %rd4,[p_y];
    ld.param.u32 %r1,[p_k]; ld.param.u32 %r2,[p_n]; ld.param.u32 %r3,[p_w_cols]; ld.param.u32 %r4,[p_trans_b]; ld.param.f32 %f5,[p_alpha]; ld.param.f32 %f6,[p_beta]; ld.param.u32 %r5,[p_c_n];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x; mad.lo.s32 %r9,%r6,%r7,%r8; setp.ge.u32 %p1,%r9,%r2; @%p1 bra GM_DONE;
    mov.f32 %f1,0f00000000; mov.u32 %r10,0;
GM_K: setp.ge.u32 %p2,%r10,%r1; @%p2 bra GM_BIAS;
    setp.eq.u32 %p3,%r4,0; @%p3 bra GM_W_NT; mul.lo.u32 %r11,%r9,%r3; add.u32 %r11,%r11,%r10; bra GM_W_READY;
GM_W_NT: mul.lo.u32 %r11,%r10,%r3; add.u32 %r11,%r11,%r9;
GM_W_READY: mul.wide.u32 %rd5,%r10,4; mul.wide.u32 %rd6,%r11,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd2,%rd6; ld.global.f32 %f2,[%rd7]; ld.global.f32 %f3,[%rd8]; fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r10,%r10,1; bra GM_K;
GM_BIAS: mul.f32 %f1,%f1,%f5; setp.eq.u64 %p4,%rd3,0; @%p4 bra GM_STORE; setp.eq.u32 %p3,%r5,1; @%p3 mov.u32 %r12,0; @!%p3 mov.u32 %r12,%r9; mul.wide.u32 %rd9,%r12,4; add.u64 %rd10,%rd3,%rd9; ld.global.f32 %f4,[%rd10]; fma.rn.f32 %f1,%f4,%f6,%f1;
GM_STORE: mul.wide.u32 %rd11,%r9,4; add.u64 %rd12,%rd4,%rd11; st.global.f32 [%rd12],%f1;
GM_DONE: ret;
}


// FastReID IBN: first half instance-normalized, second half BN-affine, in-place.
.visible .entry kai_vehicle_ibn_nchw_f32(
    .param .u64 p_x, .param .u64 p_in_g, .param .u64 p_in_b,
    .param .u64 p_bn_mul, .param .u64 p_bn_add,
    .param .u32 p_c, .param .u32 p_h, .param .u32 p_w, .param .u32 p_half)
{
    .reg .pred %p<6>; .reg .b32 %r<24>; .reg .b64 %rd<20>; .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_in_g]; ld.param.u64 %rd3,[p_in_b];
    ld.param.u64 %rd4,[p_bn_mul]; ld.param.u64 %rd5,[p_bn_add];
    ld.param.u32 %r1,[p_c]; ld.param.u32 %r2,[p_h]; ld.param.u32 %r3,[p_w]; ld.param.u32 %r4,[p_half];
    mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.s32 %r8,%r5,%r6,%r7;
    setp.ge.u32 %p1,%r8,%r1; @%p1 bra VI_DONE;
    mul.lo.u32 %r9,%r2,%r3; mul.lo.u32 %r10,%r8,%r9;
    setp.ge.u32 %p2,%r8,%r4; @%p2 bra VI_BN;
    mov.f32 %f1,0f00000000; mov.u32 %r11,0;
VI_MEAN: setp.ge.u32 %p3,%r11,%r9; @%p3 bra VI_MEAN_DONE;
    add.u32 %r12,%r10,%r11; mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd6; ld.global.f32 %f2,[%rd7]; add.f32 %f1,%f1,%f2;
    add.u32 %r11,%r11,1; bra VI_MEAN;
VI_MEAN_DONE: cvt.rn.f32.u32 %f3,%r9; div.rn.f32 %f1,%f1,%f3;
    mov.f32 %f4,0f00000000; mov.u32 %r11,0;
VI_VAR: setp.ge.u32 %p3,%r11,%r9; @%p3 bra VI_VAR_DONE;
    add.u32 %r12,%r10,%r11; mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd6; ld.global.f32 %f2,[%rd7]; sub.f32 %f5,%f2,%f1; fma.rn.f32 %f4,%f5,%f5,%f4;
    add.u32 %r11,%r11,1; bra VI_VAR;
VI_VAR_DONE: div.rn.f32 %f4,%f4,%f3; add.f32 %f4,%f4,0f3727C5AC; sqrt.rn.f32 %f6,%f4;
    mul.wide.u32 %rd8,%r8,4; add.u64 %rd9,%rd2,%rd8; add.u64 %rd10,%rd3,%rd8; ld.global.f32 %f7,[%rd9]; ld.global.f32 %f8,[%rd10]; div.rn.f32 %f7,%f7,%f6;
    mov.u32 %r11,0;
VI_NORM: setp.ge.u32 %p3,%r11,%r9; @%p3 bra VI_DONE;
    add.u32 %r12,%r10,%r11; mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd6; ld.global.f32 %f2,[%rd7]; sub.f32 %f5,%f2,%f1; fma.rn.f32 %f9,%f5,%f7,%f8; st.global.f32 [%rd7],%f9;
    add.u32 %r11,%r11,1; bra VI_NORM;
VI_BN:
    sub.u32 %r13,%r8,%r4; mul.wide.u32 %rd11,%r13,4; add.u64 %rd12,%rd4,%rd11; add.u64 %rd13,%rd5,%rd11; ld.global.f32 %f10,[%rd12]; ld.global.f32 %f11,[%rd13];
    mov.u32 %r11,0;
VI_BN_LOOP: setp.ge.u32 %p3,%r11,%r9; @%p3 bra VI_DONE;
    add.u32 %r12,%r10,%r11; mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd6; ld.global.f32 %f2,[%rd7]; fma.rn.f32 %f12,%f2,%f10,%f11; st.global.f32 [%rd7],%f12;
    add.u32 %r11,%r11,1; bra VI_BN_LOOP;
VI_DONE: ret;
}

// FastReID 3x3 stride-2 ceil-mode max pool, N=1 NCHW.
.visible .entry kai_vehicle_maxpool3x3_ceil_nchw_f32(
    .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_c, .param .u32 p_h, .param .u32 p_w,
    .param .u32 p_oh, .param .u32 p_ow)
{
    .reg .pred %p<8>; .reg .b32 %r<30>; .reg .b64 %rd<12>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_y]; ld.param.u32 %r1,[p_c]; ld.param.u32 %r2,[p_h]; ld.param.u32 %r3,[p_w]; ld.param.u32 %r4,[p_oh]; ld.param.u32 %r5,[p_ow];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x; mad.lo.s32 %r9,%r6,%r7,%r8;
    mul.lo.u32 %r10,%r4,%r5; mul.lo.u32 %r11,%r1,%r10; setp.ge.u32 %p1,%r9,%r11; @%p1 bra VM_DONE;
    div.u32 %r12,%r9,%r10; rem.u32 %r13,%r9,%r10; div.u32 %r14,%r13,%r5; rem.u32 %r15,%r13,%r5;
    mul.lo.u32 %r16,%r2,%r3; mul.lo.u32 %r17,%r12,%r16; mul.lo.u32 %r18,%r14,2; mul.lo.u32 %r19,%r15,2;
    mov.f32 %f1,0fFF800000; mov.u32 %r20,0;
VM_KY: setp.ge.u32 %p2,%r20,3; @%p2 bra VM_STORE; add.u32 %r21,%r18,%r20; setp.ge.u32 %p3,%r21,%r2; @%p3 bra VM_NEXT_KY; mov.u32 %r22,0;
VM_KX: setp.ge.u32 %p4,%r22,3; @%p4 bra VM_NEXT_KY; add.u32 %r23,%r19,%r22; setp.ge.u32 %p5,%r23,%r3; @%p5 bra VM_INC_KX;
    mad.lo.s32 %r24,%r21,%r3,%r23; add.u32 %r24,%r24,%r17; mul.wide.u32 %rd3,%r24,4; add.u64 %rd4,%rd1,%rd3; ld.global.f32 %f2,[%rd4]; max.f32 %f1,%f1,%f2;
VM_INC_KX: add.u32 %r22,%r22,1; bra VM_KX;
VM_NEXT_KY: add.u32 %r20,%r20,1; bra VM_KY;
VM_STORE: mul.wide.u32 %rd5,%r9,4; add.u64 %rd6,%rd2,%rd5; st.global.f32 [%rd6],%f1;
VM_DONE: ret;
}

// FastReID NonLocal special case inter_channels=1, N=1.
.visible .entry kai_vehicle_nonlocal_scale_inter1_f32(
    .param .u64 p_g, .param .u64 p_phi, .param .u64 p_scale, .param .u32 p_spatial)
{
    .reg .pred %p<3>; .reg .b32 %r<12>; .reg .b64 %rd<12>; .reg .f32 %f<6>;
    mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x; mad.lo.s32 %r4,%r1,%r2,%r3; setp.ne.u32 %p1,%r4,0; @%p1 bra VNS_DONE;
    ld.param.u64 %rd1,[p_g]; ld.param.u64 %rd2,[p_phi]; ld.param.u64 %rd3,[p_scale]; ld.param.u32 %r5,[p_spatial]; mov.f32 %f1,0f00000000; mov.u32 %r6,0;
VNS_LOOP: setp.ge.u32 %p2,%r6,%r5; @%p2 bra VNS_STORE; mul.wide.u32 %rd4,%r6,4; add.u64 %rd5,%rd1,%rd4; add.u64 %rd6,%rd2,%rd4; ld.global.f32 %f2,[%rd5]; ld.global.f32 %f3,[%rd6]; fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r6,%r6,1; bra VNS_LOOP;
VNS_STORE: cvt.rn.f32.u32 %f4,%r5; div.rn.f32 %f1,%f1,%f4; st.global.f32 [%rd3],%f1;
VNS_DONE: ret;
}

.visible .entry kai_vehicle_nonlocal_theta_scale_inter1_f32(
    .param .u64 p_theta, .param .u64 p_scale, .param .u64 p_y, .param .u32 p_spatial)
{
    .reg .pred %p<2>; .reg .b32 %r<10>; .reg .b64 %rd<10>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_theta]; ld.param.u64 %rd2,[p_scale]; ld.param.u64 %rd3,[p_y]; ld.param.u32 %r1,[p_spatial];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra VNT_DONE;
    mul.wide.u32 %rd4,%r5,4; add.u64 %rd5,%rd1,%rd4; add.u64 %rd6,%rd3,%rd4; ld.global.f32 %f1,[%rd5]; ld.global.f32 %f2,[%rd2]; mul.f32 %f3,%f1,%f2; st.global.f32 [%rd6],%f3;
VNT_DONE: ret;
}

// FastReID GeM pool, N=1. pow(x,p) implemented as exp2(p*log2(x)).
.visible .entry kai_vehicle_gem_nchw_f32(
    .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_c, .param .u32 p_h, .param .u32 p_w,
    .param .f32 p_power, .param .f32 p_inv_power)
{
    .reg .pred %p<3>; .reg .b32 %r<18>; .reg .b64 %rd<12>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_y]; ld.param.u32 %r1,[p_c]; ld.param.u32 %r2,[p_h]; ld.param.u32 %r3,[p_w]; ld.param.f32 %f8,[p_power]; ld.param.f32 %f9,[p_inv_power];
    mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.s32 %r7,%r4,%r5,%r6; setp.ge.u32 %p1,%r7,%r1; @%p1 bra VG_DONE;
    mul.lo.u32 %r8,%r2,%r3; mul.lo.u32 %r9,%r7,%r8; mov.f32 %f1,0f00000000; mov.u32 %r10,0;
VG_LOOP: setp.ge.u32 %p2,%r10,%r8; @%p2 bra VG_STORE; add.u32 %r11,%r9,%r10; mul.wide.u32 %rd3,%r11,4; add.u64 %rd4,%rd1,%rd3; ld.global.f32 %f2,[%rd4]; max.f32 %f2,%f2,0f358637BD; lg2.approx.f32 %f3,%f2; mul.f32 %f3,%f3,%f8; ex2.approx.f32 %f4,%f3; add.f32 %f1,%f1,%f4; add.u32 %r10,%r10,1; bra VG_LOOP;
VG_STORE: cvt.rn.f32.u32 %f5,%r8; div.rn.f32 %f1,%f1,%f5; max.f32 %f1,%f1,0f358637BD; lg2.approx.f32 %f6,%f1; mul.f32 %f6,%f6,%f9; ex2.approx.f32 %f7,%f6; mul.wide.u32 %rd5,%r7,4; add.u64 %rd6,%rd2,%rd5; st.global.f32 [%rd6],%f7;
VG_DONE: ret;
}

.visible .entry kai_vehicle_l2norm_f32(
    .param .u64 p_x, .param .u32 p_dims)
{
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .b64 %rd<10>; .reg .f32 %f<8>;
    mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x; mad.lo.s32 %r4,%r1,%r2,%r3; setp.ne.u32 %p1,%r4,0; @%p1 bra VL_DONE;
    ld.param.u64 %rd1,[p_x]; ld.param.u32 %r5,[p_dims]; mov.f32 %f1,0f00000000; mov.u32 %r6,0;
VL_SUM: setp.ge.u32 %p2,%r6,%r5; @%p2 bra VL_SCALE; mul.wide.u32 %rd2,%r6,4; add.u64 %rd3,%rd1,%rd2; ld.global.f32 %f2,[%rd3]; fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r6,%r6,1; bra VL_SUM;
VL_SCALE: sqrt.rn.f32 %f3,%f1; setp.le.f32 %p3,%f3,0f00000000; @%p3 bra VL_DONE; rcp.approx.f32 %f4,%f3; mov.u32 %r6,0;
VL_LOOP: setp.ge.u32 %p2,%r6,%r5; @%p2 bra VL_DONE; mul.wide.u32 %rd2,%r6,4; add.u64 %rd3,%rd1,%rd2; ld.global.f32 %f2,[%rd3]; mul.f32 %f2,%f2,%f4; st.global.f32 [%rd3],%f2; add.u32 %r6,%r6,1; bra VL_LOOP;
VL_DONE: ret;
}
""";

    private final PhoenixCudaF32MatVec owner;
    private final PhoenixCudaDriver cuda;
    private static final int MAX_LAUNCH_PARAMS = 20;
    private final Arena arena = Arena.ofShared();
    // V6.32.0: one persistent kernelParams array + scalar slots reused by the
    // serialized SFace graph. This removes ~88 Arena creations and hundreds of
    // tiny native allocations from every embedding.
    private final MemorySegment launchParams = arena.allocate(ValueLayout.ADDRESS, MAX_LAUNCH_PARAMS);
    private final MemorySegment launchSlots = arena.allocate(8L * MAX_LAUNCH_PARAMS, 8);
    private MemorySegment module;
    private MemorySegment conv1x1, conv2d, conv1x1Batch, conv2dBatch, bn, prelu, binary, gemm1;
    private MemorySegment vehicleIbn, vehicleMaxPool, vehicleNlScale, vehicleNlThetaScale, vehicleGem, vehicleL2;
    private boolean closed;

    private PhoenixCudaFaceOps(PhoenixCudaF32MatVec owner) throws Throwable {
        this.owner = owner;
        this.cuda = owner.sharedDriver();
        for (int i = 0; i < MAX_LAUNCH_PARAMS; i++) {
            launchParams.setAtIndex(ValueLayout.ADDRESS, i, launchSlots.asSlice((long) i * 8L, 8L));
        }
        PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(owner.sharedContext()), "cuCtxSetCurrent(face)");
        try (Arena call = Arena.ofConfined()) {
            byte[] bytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptx = call.allocate(bytes.length, 1);
            MemorySegment.copy(bytes, 0, ptx, ValueLayout.JAVA_BYTE, 0, bytes.length);
            MemorySegment out = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(out, ptx), "cuModuleLoadData(face-PTX)");
            module = out.get(ValueLayout.ADDRESS, 0);
            conv1x1 = fn(call, "kai_face_conv1x1_nchw_f32");
            conv2d = fn(call, "kai_face_conv2d_nchw_f32");
            conv1x1Batch = fn(call, "kai_face_conv1x1_nchw_batch_f32");
            conv2dBatch = fn(call, "kai_face_conv2d_nchw_batch_f32");
            bn = fn(call, "kai_face_bn_affine_f32");
            prelu = fn(call, "kai_face_prelu_f32");
            binary = fn(call, "kai_face_binary_f32");
            gemm1 = fn(call, "kai_face_gemm1_f32");
            vehicleIbn = fn(call, "kai_vehicle_ibn_nchw_f32");
            vehicleMaxPool = fn(call, "kai_vehicle_maxpool3x3_ceil_nchw_f32");
            vehicleNlScale = fn(call, "kai_vehicle_nonlocal_scale_inter1_f32");
            vehicleNlThetaScale = fn(call, "kai_vehicle_nonlocal_theta_scale_inter1_f32");
            vehicleGem = fn(call, "kai_vehicle_gem_nchw_f32");
            vehicleL2 = fn(call, "kai_vehicle_l2norm_f32");
        }
    }

    public static PhoenixCudaFaceOps open(PhoenixCudaF32MatVec owner) {
        try { return new PhoenixCudaFaceOps(owner); }
        catch (Throwable t) { throw new IllegalStateException("CUDA SFace primitive pack unavailable", t); }
    }

    private MemorySegment fn(Arena call, String name) throws Throwable {
        MemorySegment out = call.allocate(ValueLayout.ADDRESS);
        MemorySegment n = call.allocateFrom(name);
        PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(out, module, n), "cuModuleGetFunction("+name+")");
        return out.get(ValueLayout.ADDRESS, 0);
    }

    public synchronized void conv(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer b, PhoenixCudaBuffer y,
            int inC,int inH,int inW,int outC,int outH,int outW,int kh,int kw,int sh,int sw,
            int pt,int pl,int dh,int dw,int groups) {
        ensure();
        int n = Math.multiplyExact(outC, Math.multiplyExact(outH, outW));
        if(kh==1&&kw==1&&sh==1&&sw==1&&pt==0&&pl==0&&dh==1&&dw==1&&outH==inH&&outW==inW) {
            sl(0,x.deviceAddress()); sl(1,w.deviceAddress()); sl(2,b==null?0L:b.deviceAddress()); sl(3,y.deviceAddress());
            si(4,inC); si(5,inH); si(6,inW); si(7,outC); si(8,groups);
            launch(conv1x1,n,"face-conv1x1");
        } else {
            int z=0;
            sl(z++,x.deviceAddress()); sl(z++,w.deviceAddress()); sl(z++,b==null?0L:b.deviceAddress()); sl(z++,y.deviceAddress());
            int[] q={inC,inH,inW,outC,outH,outW,kh,kw,sh,sw,pt,pl,dh,dw,groups}; for(int v:q)si(z++,v);
            launch(conv2d,n,"face-conv2d");
        }
    }

    /** V6.32.0 physical NCHW batch convolution used by Vehicle Re-ID. */
    public synchronized void convBatch(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer b, PhoenixCudaBuffer y,
            int batch,int inC,int inH,int inW,int outC,int outH,int outW,int kh,int kw,int sh,int sw,
            int pt,int pl,int dh,int dw,int groups) {
        ensure();
        if(batch<=0) throw new IllegalArgumentException("batch");
        int n = Math.multiplyExact(batch, Math.multiplyExact(outC, Math.multiplyExact(outH, outW)));
        if(kh==1&&kw==1&&sh==1&&sw==1&&pt==0&&pl==0&&dh==1&&dw==1&&outH==inH&&outW==inW) {
            int z=0; sl(z++,x.deviceAddress()); sl(z++,w.deviceAddress()); sl(z++,b==null?0L:b.deviceAddress()); sl(z++,y.deviceAddress());
            int[] q={batch,inC,inH,inW,outC,groups}; for(int v:q)si(z++,v);
            launch(conv1x1Batch,n,"face-conv1x1-batch");
        } else {
            int z=0; sl(z++,x.deviceAddress()); sl(z++,w.deviceAddress()); sl(z++,b==null?0L:b.deviceAddress()); sl(z++,y.deviceAddress());
            int[] q={batch,inC,inH,inW,outC,outH,outW,kh,kw,sh,sw,pt,pl,dh,dw,groups}; for(int v:q)si(z++,v);
            launch(conv2dBatch,n,"face-conv2d-batch");
        }
    }

    public synchronized void batchNormAffine(PhoenixCudaBuffer x, PhoenixCudaBuffer mul, PhoenixCudaBuffer add,
            int elements,int channels,int inner) {
        ensure(); sl(0,x.deviceAddress()); sl(1,mul.deviceAddress()); sl(2,add.deviceAddress());
        si(3,elements); si(4,channels); si(5,inner); launch(bn,elements,"face-bn");
    }

    public synchronized void prelu(PhoenixCudaBuffer x, PhoenixCudaBuffer slope,int elements,int channels,int inner,int slopeN) {
        ensure(); sl(0,x.deviceAddress()); sl(1,slope.deviceAddress()); si(2,elements);
        si(3,channels); si(4,inner); si(5,slopeN); launch(prelu,elements,"face-prelu");
    }

    /** mode: 0=full,1=scalar,2=channel; op: 0=add,1=sub,2=mul. */
    public synchronized void binaryInPlace(PhoenixCudaBuffer x,PhoenixCudaBuffer rhs,int elements,int channels,int inner,int mode,int op) {
        ensure(); sl(0,x.deviceAddress()); sl(1,rhs.deviceAddress()); si(2,elements);
        si(3,channels); si(4,inner); si(5,mode); si(6,op); launch(binary,elements,"face-binary");
    }

    public synchronized void gemm1(PhoenixCudaBuffer aBuf,PhoenixCudaBuffer w,PhoenixCudaBuffer c,PhoenixCudaBuffer y,
            int k,int n,int wCols,boolean transB,float alpha,float beta,int cN) {
        ensure(); int z=0;
        sl(z++,aBuf.deviceAddress()); sl(z++,w.deviceAddress()); sl(z++,c==null?0L:c.deviceAddress()); sl(z++,y.deviceAddress());
        si(z++,k); si(z++,n); si(z++,wCols); si(z++,transB?1:0); sf(z++,alpha); sf(z++,beta); si(z++,cN);
        launch(gemm1,n,"face-gemm1");
    }

    /** V6.32.0 FastReID resident IBN, N=1. */
    public synchronized void vehicleIbn(PhoenixCudaBuffer x, PhoenixCudaBuffer inGamma, PhoenixCudaBuffer inBeta,
            PhoenixCudaBuffer bnMul, PhoenixCudaBuffer bnAdd, int channels, int h, int w, int half) {
        ensure(); int z=0; sl(z++,x.deviceAddress()); sl(z++,inGamma.deviceAddress()); sl(z++,inBeta.deviceAddress());
        sl(z++,bnMul.deviceAddress()); sl(z++,bnAdd.deviceAddress()); si(z++,channels); si(z++,h); si(z++,w); si(z++,half);
        launch(vehicleIbn,channels,"vehicle-ibn");
    }

    /** V6.32.0 FastReID resident ceil-mode max pool, N=1. */
    public synchronized void vehicleMaxPool3x3Ceil(PhoenixCudaBuffer x, PhoenixCudaBuffer y,
            int channels,int h,int w,int oh,int ow) {
        ensure(); int z=0; sl(z++,x.deviceAddress()); sl(z++,y.deviceAddress());
        si(z++,channels); si(z++,h); si(z++,w); si(z++,oh); si(z++,ow);
        launch(vehicleMaxPool,Math.multiplyExact(channels,Math.multiplyExact(oh,ow)),"vehicle-maxpool");
    }

    /** V6.32.0 FastReID NonLocal inter_channels=1, N=1. */
    public synchronized void vehicleNonLocalInter1(PhoenixCudaBuffer g, PhoenixCudaBuffer theta,
            PhoenixCudaBuffer phi, PhoenixCudaBuffer scale, PhoenixCudaBuffer y, int spatial) {
        ensure(); int z=0; sl(z++,g.deviceAddress()); sl(z++,phi.deviceAddress()); sl(z++,scale.deviceAddress()); si(z++,spatial);
        launch(vehicleNlScale,1,"vehicle-nonlocal-scale");
        z=0; sl(z++,theta.deviceAddress()); sl(z++,scale.deviceAddress()); sl(z++,y.deviceAddress()); si(z++,spatial);
        launch(vehicleNlThetaScale,spatial,"vehicle-nonlocal-theta-scale");
    }

    /** V6.32.0 FastReID GeM, N=1. */
    public synchronized void vehicleGem(PhoenixCudaBuffer x, PhoenixCudaBuffer y,
            int channels,int h,int w,float power) {
        ensure(); int z=0; sl(z++,x.deviceAddress()); sl(z++,y.deviceAddress()); si(z++,channels); si(z++,h); si(z++,w);
        sf(z++,power); sf(z++,1.0f/power); launch(vehicleGem,channels,"vehicle-gem");
    }

    /** V6.32.0 FastReID L2 normalization, N=1. */
    public synchronized void vehicleL2Normalize(PhoenixCudaBuffer x,int dims) {
        ensure(); sl(0,x.deviceAddress()); si(1,dims); launch(vehicleL2,1,"vehicle-l2norm");
    }

    public synchronized void synchronize() {
        ensure(); try { PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),"cuCtxSynchronize(face)"); }
        catch(Throwable t){throw fail(t);}
    }

    private void launch(MemorySegment fn,int elements,String op) {
        ensure(); int block=256,grid=(elements+block-1)/block;
        try { PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(fn,grid,1,1,block,1,1,0,MemorySegment.NULL,launchParams,MemorySegment.NULL),"cuLaunchKernel("+op+")"); }
        catch(Throwable t){throw fail(t);}
    }

    private void sl(int index,long value){launchSlots.set(ValueLayout.JAVA_LONG,(long)index*8L,value);}
    private void si(int index,int value){launchSlots.set(ValueLayout.JAVA_INT,(long)index*8L,value);}
    private void sf(int index,float value){launchSlots.set(ValueLayout.JAVA_FLOAT,(long)index*8L,value);}
    private static RuntimeException fail(Throwable t){return t instanceof RuntimeException r?r:new IllegalStateException(t);}
    private void ensure(){if(closed)throw new IllegalStateException("CUDA face ops closed");}

    @Override public synchronized void close(){if(closed)return;closed=true;try{if(module!=null&&!module.equals(MemorySegment.NULL))PhoenixCudaDriver.check((int)cuda.cuModuleUnload.invokeExact(module),"cuModuleUnload(face)");}catch(Throwable ignored){}arena.close();}
}
