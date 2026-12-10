package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * V6.32.0 Q2_K FFN specialization with fused Gate+Up V3 pair candidate.
 *
 * Two real candidates are exposed from one PTX module. Both stage each 256-float
 * activation tile once in shared memory and reuse it across multiple output rows:
 * V2A uses 64 rows/CTA, V2B uses 128 rows/CTA. The production bridge A/B tests
 * both variants against the certified generic All-Q kernel on the exact model
 * tensor. V6.32.0 also exposes a fused 64-row Gate+Up V3 kernel which reuses
 * the same 256-float shared activation tile for both Q2_K matrices in one launch.
 * No candidate receives authority unless numerical and performance gates pass.
 */
public final class PhoenixCudaQ2KFFN implements AutoCloseable {
    public enum Variant { V2A_64, V2B_128, V2C_32 }

    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.shared .align 4 .b8 kai_q2ffn_x64[1024];
.shared .align 4 .b8 kai_q2ffn_x128[1024];
.shared .align 4 .b8 kai_q2ffn_pair_x64[1024];

.visible .entry kai_matvec_q2k_ffn_v2a(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<10>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%tid.x; shl.b32 %r5,%r3,6; add.u32 %r6,%r5,%r4;
    setp.lt.u32 %p1,%r6,%r1;
    shr.u32 %r7,%r2,8; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0; mov.u64 %rd30,kai_q2ffn_x64;
Q2A_TILE:
    setp.ge.u32 %p2,%r9,%r7; @%p2 bra Q2A_STORE;
    shl.b32 %r10,%r9,8;
    add.u32 %r11,%r10,%r4; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r4,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,64; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,128; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,192; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    bar.sync 0; @!%p1 bra Q2A_AFTER;
    mul.wide.u32 %rd14,%r9,84; add.u64 %rd15,%rd5,%rd14; ld.global.u16 %h1,[%rd15+80]; ld.global.u16 %h2,[%rd15+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2; mov.u32 %r13,0;
Q2A_INNER:
    setp.ge.u32 %p3,%r13,256; @%p3 bra Q2A_AFTER;
    shr.u32 %r14,%r13,7; and.b32 %r15,%r13,127; shr.u32 %r16,%r15,5; shr.u32 %r17,%r15,4; and.b32 %r17,%r17,1; and.b32 %r18,%r15,15;
    shl.b32 %r19,%r14,5; shl.b32 %r20,%r17,4; add.u32 %r19,%r19,%r20; add.u32 %r19,%r19,%r18; cvt.u64.u32 %rd16,%r19; add.u64 %rd17,%rd15,%rd16; ld.global.u8 %r21,[%rd17+16]; shl.b32 %r22,%r16,1; shr.u32 %r21,%r21,%r22; and.b32 %r21,%r21,3;
    shl.b32 %r23,%r14,3; shl.b32 %r24,%r16,1; add.u32 %r23,%r23,%r24; add.u32 %r23,%r23,%r17; cvt.u64.u32 %rd18,%r23; add.u64 %rd19,%rd15,%rd18; ld.global.u8 %r25,[%rd19]; and.b32 %r26,%r25,15; shr.u32 %r27,%r25,4;
    cvt.rn.f32.u32 %f4,%r26; cvt.rn.f32.u32 %f5,%r27; cvt.rn.f32.u32 %f6,%r21; mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r13,4; add.u64 %rd21,%rd30,%rd20; ld.shared.f32 %f11,[%rd21]; fma.rn.f32 %f1,%f9,%f11,%f1; add.u32 %r13,%r13,1; bra Q2A_INNER;
Q2A_AFTER:
    bar.sync 0; add.u32 %r9,%r9,1; bra Q2A_TILE;
Q2A_STORE:
    @!%p1 bra Q2A_DONE; mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
Q2A_DONE: ret;
}

// V6.32.0 experimental 32-row CTA candidate.
.visible .entry kai_matvec_q2k_ffn_v2c(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<10>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%tid.x; shl.b32 %r5,%r3,5; add.u32 %r6,%r5,%r4;
    setp.lt.u32 %p1,%r6,%r1;
    shr.u32 %r7,%r2,8; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0; mov.u64 %rd30,kai_q2ffn_x64;
Q2C_TILE:
    setp.ge.u32 %p2,%r9,%r7; @%p2 bra Q2C_STORE;
    shl.b32 %r10,%r9,8;
    add.u32 %r11,%r10,%r4;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r4,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,32;
    add.u32 %r11,%r10,%r12;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r12,4;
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
    add.u32 %r12,%r4,96;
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
    add.u32 %r12,%r4,160;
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
    add.u32 %r12,%r4,224;
    add.u32 %r11,%r10,%r12;
    mul.wide.u32 %rd10,%r11,4;
    add.u64 %rd11,%rd2,%rd10;
    ld.global.f32 %f10,[%rd11];
    mul.wide.u32 %rd12,%r12,4;
    add.u64 %rd13,%rd30,%rd12;
    st.shared.f32 [%rd13],%f10;
    bar.sync 0; @!%p1 bra Q2C_AFTER;
    mul.wide.u32 %rd14,%r9,84; add.u64 %rd15,%rd5,%rd14; ld.global.u16 %h1,[%rd15+80]; ld.global.u16 %h2,[%rd15+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2; mov.u32 %r13,0;
Q2C_INNER:
    setp.ge.u32 %p3,%r13,256; @%p3 bra Q2C_AFTER;
    shr.u32 %r14,%r13,7; and.b32 %r15,%r13,127; shr.u32 %r16,%r15,5; shr.u32 %r17,%r15,4; and.b32 %r17,%r17,1; and.b32 %r18,%r15,15;
    shl.b32 %r19,%r14,5; shl.b32 %r20,%r17,4; add.u32 %r19,%r19,%r20; add.u32 %r19,%r19,%r18; cvt.u64.u32 %rd16,%r19; add.u64 %rd17,%rd15,%rd16; ld.global.u8 %r21,[%rd17+16]; shl.b32 %r22,%r16,1; shr.u32 %r21,%r21,%r22; and.b32 %r21,%r21,3;
    shl.b32 %r23,%r14,3; shl.b32 %r24,%r16,1; add.u32 %r23,%r23,%r24; add.u32 %r23,%r23,%r17; cvt.u64.u32 %rd18,%r23; add.u64 %rd19,%rd15,%rd18; ld.global.u8 %r25,[%rd19]; and.b32 %r26,%r25,15; shr.u32 %r27,%r25,4;
    cvt.rn.f32.u32 %f4,%r26; cvt.rn.f32.u32 %f5,%r27; cvt.rn.f32.u32 %f6,%r21; mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r13,4; add.u64 %rd21,%rd30,%rd20; ld.shared.f32 %f11,[%rd21]; fma.rn.f32 %f1,%f9,%f11,%f1; add.u32 %r13,%r13,1; bra Q2C_INNER;
Q2C_AFTER:
    bar.sync 0; add.u32 %r9,%r9,1; bra Q2C_TILE;
Q2C_STORE:
    @!%p1 bra Q2C_DONE; mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
Q2C_DONE: ret;
}

.visible .entry kai_matvec_q2k_ffn_v2b(
    .param .u64 p_matrix, .param .u64 p_vector, .param .u64 p_output,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<10>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_matrix]; ld.param.u64 %rd2,[p_vector]; ld.param.u64 %rd3,[p_output];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%tid.x; shl.b32 %r5,%r3,7; add.u32 %r6,%r5,%r4;
    setp.lt.u32 %p1,%r6,%r1;
    shr.u32 %r7,%r2,8; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd4,%r6,%r8; add.u64 %rd5,%rd1,%rd4;
    mov.f32 %f1,0f00000000; mov.u32 %r9,0; mov.u64 %rd30,kai_q2ffn_x128;
Q2B_TILE:
    setp.ge.u32 %p2,%r9,%r7; @%p2 bra Q2B_STORE;
    shl.b32 %r10,%r9,8;
    add.u32 %r11,%r10,%r4; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r4,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,128; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    bar.sync 0; @!%p1 bra Q2B_AFTER;
    mul.wide.u32 %rd14,%r9,84; add.u64 %rd15,%rd5,%rd14; ld.global.u16 %h1,[%rd15+80]; ld.global.u16 %h2,[%rd15+82]; cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2; mov.u32 %r13,0;
Q2B_INNER:
    setp.ge.u32 %p3,%r13,256; @%p3 bra Q2B_AFTER;
    shr.u32 %r14,%r13,7; and.b32 %r15,%r13,127; shr.u32 %r16,%r15,5; shr.u32 %r17,%r15,4; and.b32 %r17,%r17,1; and.b32 %r18,%r15,15;
    shl.b32 %r19,%r14,5; shl.b32 %r20,%r17,4; add.u32 %r19,%r19,%r20; add.u32 %r19,%r19,%r18; cvt.u64.u32 %rd16,%r19; add.u64 %rd17,%rd15,%rd16; ld.global.u8 %r21,[%rd17+16]; shl.b32 %r22,%r16,1; shr.u32 %r21,%r21,%r22; and.b32 %r21,%r21,3;
    shl.b32 %r23,%r14,3; shl.b32 %r24,%r16,1; add.u32 %r23,%r23,%r24; add.u32 %r23,%r23,%r17; cvt.u64.u32 %rd18,%r23; add.u64 %rd19,%rd15,%rd18; ld.global.u8 %r25,[%rd19]; and.b32 %r26,%r25,15; shr.u32 %r27,%r25,4;
    cvt.rn.f32.u32 %f4,%r26; cvt.rn.f32.u32 %f5,%r27; cvt.rn.f32.u32 %f6,%r21; mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.wide.u32 %rd20,%r13,4; add.u64 %rd21,%rd30,%rd20; ld.shared.f32 %f11,[%rd21]; fma.rn.f32 %f1,%f9,%f11,%f1; add.u32 %r13,%r13,1; bra Q2B_INNER;
Q2B_AFTER:
    bar.sync 0; add.u32 %r9,%r9,1; bra Q2B_TILE;
Q2B_STORE:
    @!%p1 bra Q2B_DONE; mul.wide.u32 %rd22,%r6,4; add.u64 %rd23,%rd3,%rd22; st.global.f32 [%rd23],%f1;
Q2B_DONE: ret;
}


.visible .entry kai_matvec_q2k_ffn_v3_pair64(
    .param .u64 p_matrix_a, .param .u64 p_matrix_b, .param .u64 p_vector,
    .param .u64 p_output_a, .param .u64 p_output_b,
    .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<10>;
    .reg .b16 %h<8>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<52>;
    .reg .f32 %f<28>;
    ld.param.u64 %rd1,[p_matrix_a]; ld.param.u64 %rd2,[p_matrix_b]; ld.param.u64 %rd3,[p_vector];
    ld.param.u64 %rd4,[p_output_a]; ld.param.u64 %rd5,[p_output_b];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%tid.x; shl.b32 %r5,%r3,6; add.u32 %r6,%r5,%r4;
    setp.lt.u32 %p1,%r6,%r1;
    shr.u32 %r7,%r2,8; mul.lo.u32 %r8,%r7,84; mul.wide.u32 %rd6,%r6,%r8;
    add.u64 %rd7,%rd1,%rd6; add.u64 %rd8,%rd2,%rd6;
    mov.f32 %f1,0f00000000; mov.f32 %f20,0f00000000; mov.u32 %r9,0; mov.u64 %rd30,kai_q2ffn_pair_x64;
Q2V3_TILE:
    setp.ge.u32 %p2,%r9,%r7; @%p2 bra Q2V3_STORE;
    shl.b32 %r10,%r9,8;
    add.u32 %r11,%r10,%r4; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd3,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r4,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,64; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd3,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,128; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd3,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    add.u32 %r12,%r4,192; add.u32 %r11,%r10,%r12; mul.wide.u32 %rd10,%r11,4; add.u64 %rd11,%rd3,%rd10; ld.global.f32 %f10,[%rd11]; mul.wide.u32 %rd12,%r12,4; add.u64 %rd13,%rd30,%rd12; st.shared.f32 [%rd13],%f10;
    bar.sync 0; @!%p1 bra Q2V3_AFTER;
    mul.wide.u32 %rd14,%r9,84; add.u64 %rd15,%rd7,%rd14; add.u64 %rd16,%rd8,%rd14;
    ld.global.u16 %h1,[%rd15+80]; ld.global.u16 %h2,[%rd15+82]; ld.global.u16 %h3,[%rd16+80]; ld.global.u16 %h4,[%rd16+82];
    cvt.f32.f16 %f2,%h1; cvt.f32.f16 %f3,%h2; cvt.f32.f16 %f12,%h3; cvt.f32.f16 %f13,%h4; mov.u32 %r13,0;
Q2V3_INNER:
    setp.ge.u32 %p3,%r13,256; @%p3 bra Q2V3_AFTER;
    shr.u32 %r14,%r13,7; and.b32 %r15,%r13,127; shr.u32 %r16,%r15,5; shr.u32 %r17,%r15,4; and.b32 %r17,%r17,1; and.b32 %r18,%r15,15;
    shl.b32 %r19,%r14,5; shl.b32 %r20,%r17,4; add.u32 %r19,%r19,%r20; add.u32 %r19,%r19,%r18; cvt.u64.u32 %rd17,%r19;
    add.u64 %rd18,%rd15,%rd17; add.u64 %rd19,%rd16,%rd17; ld.global.u8 %r21,[%rd18+16]; ld.global.u8 %r31,[%rd19+16];
    shl.b32 %r22,%r16,1; shr.u32 %r21,%r21,%r22; and.b32 %r21,%r21,3; shr.u32 %r31,%r31,%r22; and.b32 %r31,%r31,3;
    shl.b32 %r23,%r14,3; shl.b32 %r24,%r16,1; add.u32 %r23,%r23,%r24; add.u32 %r23,%r23,%r17; cvt.u64.u32 %rd20,%r23;
    add.u64 %rd21,%rd15,%rd20; add.u64 %rd22,%rd16,%rd20; ld.global.u8 %r25,[%rd21]; ld.global.u8 %r32,[%rd22];
    and.b32 %r26,%r25,15; shr.u32 %r27,%r25,4; and.b32 %r33,%r32,15; shr.u32 %r34,%r32,4;
    cvt.rn.f32.u32 %f4,%r26; cvt.rn.f32.u32 %f5,%r27; cvt.rn.f32.u32 %f6,%r21;
    cvt.rn.f32.u32 %f14,%r33; cvt.rn.f32.u32 %f15,%r34; cvt.rn.f32.u32 %f16,%r31;
    mul.f32 %f7,%f2,%f4; mul.f32 %f8,%f3,%f5; neg.f32 %f8,%f8; fma.rn.f32 %f9,%f7,%f6,%f8;
    mul.f32 %f17,%f12,%f14; mul.f32 %f18,%f13,%f15; neg.f32 %f18,%f18; fma.rn.f32 %f19,%f17,%f16,%f18;
    mul.wide.u32 %rd23,%r13,4; add.u64 %rd24,%rd30,%rd23; ld.shared.f32 %f11,[%rd24];
    fma.rn.f32 %f1,%f9,%f11,%f1; fma.rn.f32 %f20,%f19,%f11,%f20; add.u32 %r13,%r13,1; bra Q2V3_INNER;
Q2V3_AFTER:
    bar.sync 0; add.u32 %r9,%r9,1; bra Q2V3_TILE;
Q2V3_STORE:
    @!%p1 bra Q2V3_DONE; mul.wide.u32 %rd25,%r6,4; add.u64 %rd26,%rd4,%rd25; add.u64 %rd27,%rd5,%rd25; st.global.f32 [%rd26],%f1; st.global.f32 [%rd27],%f20;
Q2V3_DONE: ret;
}
""";

    private final PhoenixCudaDriver cuda;
    private final MemorySegment context;
    private final Arena arena = Arena.ofShared();
    private final Params params = new Params(arena);
    private final PairParams pairParams = new PairParams(arena);
    private MemorySegment module, fnA, fnB, fnC, fnPairV3;
    private boolean closed;

    private PhoenixCudaQ2KFFN(PhoenixCudaF32MatVec peer) throws Throwable {
        cuda=peer.sharedDriver(); context=peer.sharedContext();
        PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q2ffn-open)");
        try(Arena call=Arena.ofConfined()){
            byte[] ptx=(PTX+"\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptxMem=call.allocate(ptx.length,1); MemorySegment.copy(ptx,0,ptxMem,ValueLayout.JAVA_BYTE,0,ptx.length);
            MemorySegment moduleOut=call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)cuda.cuModuleLoadData.invokeExact(moduleOut,ptxMem),"cuModuleLoadData(q2ffn)");
            module=moduleOut.get(ValueLayout.ADDRESS,0);
            fnA=function(call,"kai_matvec_q2k_ffn_v2a"); fnB=function(call,"kai_matvec_q2k_ffn_v2b"); fnC=function(call,"kai_matvec_q2k_ffn_v2c"); fnPairV3=function(call,"kai_matvec_q2k_ffn_v3_pair64");
        }
    }
    private MemorySegment function(Arena call,String n) throws Throwable{
        byte[] b=(n+"\0").getBytes(StandardCharsets.US_ASCII); MemorySegment name=call.allocate(b.length,1); MemorySegment.copy(b,0,name,ValueLayout.JAVA_BYTE,0,b.length);
        MemorySegment out=call.allocate(ValueLayout.ADDRESS); PhoenixCudaDriver.check((int)cuda.cuModuleGetFunction.invokeExact(out,module,name),"cuModuleGetFunction("+n+")"); return out.get(ValueLayout.ADDRESS,0);
    }
    public static PhoenixCudaQ2KFFN openShared(PhoenixCudaF32MatVec peer){
        if(peer==null)throw new IllegalArgumentException("CUDA MatVec peer is null");
        try{return new PhoenixCudaQ2KFFN(peer);}catch(Throwable x){throw new IllegalStateException("CUDA Q2_K FFN specialization unavailable",x);}
    }
    public synchronized void launchNoSync(Variant variant,PhoenixCudaBuffer matrix,int rows,int cols,PhoenixCudaBuffer vector,PhoenixCudaBuffer output,String operation){
        ensureOpen(); validate(matrix,rows,cols,vector,output); params.set(matrix.address(),vector.address(),output.address(),rows,cols);
        int block=variant==Variant.V2B_128?128:variant==Variant.V2C_32?32:64, grid=(rows+block-1)/block; MemorySegment fn=variant==Variant.V2B_128?fnB:variant==Variant.V2C_32?fnC:fnA;
        try{PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(fn,grid,1,1,block,1,1,0,MemorySegment.NULL,params.params,MemorySegment.NULL),operation==null?"cuLaunchKernel(q2ffn)":operation);}catch(Throwable x){throw propagate(x);}
    }
    public synchronized void launchPairV3NoSync(PhoenixCudaBuffer matrixA,PhoenixCudaBuffer matrixB,int rows,int cols,
            PhoenixCudaBuffer vector,PhoenixCudaBuffer outputA,PhoenixCudaBuffer outputB,String operation){
        ensureOpen(); validate(matrixA,rows,cols,vector,outputA); validate(matrixB,rows,cols,vector,outputB);
        pairParams.set(matrixA.address(),matrixB.address(),vector.address(),outputA.address(),outputB.address(),rows,cols);
        int block=64, grid=(rows+block-1)/block;
        try{PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(fnPairV3,grid,1,1,block,1,1,0,MemorySegment.NULL,pairParams.params,MemorySegment.NULL),operation==null?"cuLaunchKernel(q2ffn-v3-pair64)":operation);}catch(Throwable x){throw propagate(x);}
    }
    private static void validate(PhoenixCudaBuffer matrix,int rows,int cols,PhoenixCudaBuffer vector,PhoenixCudaBuffer output){
        if(matrix==null||vector==null||output==null||!matrix.resident()||!vector.resident()||!output.resident())throw new IllegalArgumentException("Q2 FFN resident buffer unavailable");
        if(rows<=0||cols<=0||(cols&255)!=0||vector.byteSize()<(long)cols*4||output.byteSize()<(long)rows*4)throw new IllegalArgumentException("Q2 FFN shape/buffer mismatch "+rows+"x"+cols);
    }
    private void ensureOpen(){if(closed)throw new IllegalStateException("Q2 FFN module closed");try{PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q2ffn)");}catch(Throwable x){throw propagate(x);}}
    private static RuntimeException propagate(Throwable x){return x instanceof RuntimeException r?r:new IllegalStateException(x);}
    private static final class Params{
        final MemorySegment matrix,vector,output,rows,cols,params;
        Params(Arena a){matrix=a.allocate(ValueLayout.JAVA_LONG);vector=a.allocate(ValueLayout.JAVA_LONG);output=a.allocate(ValueLayout.JAVA_LONG);rows=a.allocate(ValueLayout.JAVA_INT);cols=a.allocate(ValueLayout.JAVA_INT);params=a.allocate(5L*ValueLayout.ADDRESS.byteSize(),ValueLayout.ADDRESS.byteAlignment());params.setAtIndex(ValueLayout.ADDRESS,0,matrix);params.setAtIndex(ValueLayout.ADDRESS,1,vector);params.setAtIndex(ValueLayout.ADDRESS,2,output);params.setAtIndex(ValueLayout.ADDRESS,3,rows);params.setAtIndex(ValueLayout.ADDRESS,4,cols);}
        void set(long m,long v,long o,int r,int c){matrix.set(ValueLayout.JAVA_LONG,0,m);vector.set(ValueLayout.JAVA_LONG,0,v);output.set(ValueLayout.JAVA_LONG,0,o);rows.set(ValueLayout.JAVA_INT,0,r);cols.set(ValueLayout.JAVA_INT,0,c);}
    }
    private static final class PairParams{
        final MemorySegment matrixA,matrixB,vector,outputA,outputB,rows,cols,params;
        PairParams(Arena a){matrixA=a.allocate(ValueLayout.JAVA_LONG);matrixB=a.allocate(ValueLayout.JAVA_LONG);vector=a.allocate(ValueLayout.JAVA_LONG);outputA=a.allocate(ValueLayout.JAVA_LONG);outputB=a.allocate(ValueLayout.JAVA_LONG);rows=a.allocate(ValueLayout.JAVA_INT);cols=a.allocate(ValueLayout.JAVA_INT);params=a.allocate(7L*ValueLayout.ADDRESS.byteSize(),ValueLayout.ADDRESS.byteAlignment());params.setAtIndex(ValueLayout.ADDRESS,0,matrixA);params.setAtIndex(ValueLayout.ADDRESS,1,matrixB);params.setAtIndex(ValueLayout.ADDRESS,2,vector);params.setAtIndex(ValueLayout.ADDRESS,3,outputA);params.setAtIndex(ValueLayout.ADDRESS,4,outputB);params.setAtIndex(ValueLayout.ADDRESS,5,rows);params.setAtIndex(ValueLayout.ADDRESS,6,cols);}
        void set(long a,long b,long v,long oa,long ob,int r,int c){matrixA.set(ValueLayout.JAVA_LONG,0,a);matrixB.set(ValueLayout.JAVA_LONG,0,b);vector.set(ValueLayout.JAVA_LONG,0,v);outputA.set(ValueLayout.JAVA_LONG,0,oa);outputB.set(ValueLayout.JAVA_LONG,0,ob);rows.set(ValueLayout.JAVA_INT,0,r);cols.set(ValueLayout.JAVA_INT,0,c);}
    }
    @Override public synchronized void close(){if(closed)return;closed=true;try{if(module!=null&&module!=MemorySegment.NULL){PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(q2ffn-close)");cuda.cuModuleUnload.invokeExact(module);}}catch(Throwable ignored){}try{arena.close();}catch(Throwable ignored){}}
}
