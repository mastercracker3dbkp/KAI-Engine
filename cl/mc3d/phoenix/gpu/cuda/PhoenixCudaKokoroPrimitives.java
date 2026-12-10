package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * Kokoro-specific resident F32 primitives for the Java AVVA runtime.
 *
 * <p>v6.44.0 keeps Kokoro graph semantics in AVVA. This class only provides
 * graph-agnostic CUDA operations that can be chained on the same default stream
 * without intermediate host synchronization. All buffers are supplied by the
 * caller and remain owned by the enclosing {@link PhoenixCudaKokoroSession}.</p>
 */
public final class PhoenixCudaKokoroPrimitives implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_kokoro_fill_f32(
    .param .u64 p_x, .param .u32 p_n, .param .f32 p_value)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<5>; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[p_x]; ld.param.u32 %r1,[p_n]; ld.param.f32 %f1,[p_value];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
    mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra KFILL_DONE;
    mul.wide.u32 %rd2,%r5,4; add.u64 %rd3,%rd1,%rd2; st.global.f32 [%rd3],%f1;
KFILL_DONE: ret;
}

.visible .entry kai_kokoro_leaky_relu_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n, .param .f32 p_slope)
{
    .reg .pred %p<3>; .reg .b32 %r<6>; .reg .b64 %rd<7>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n]; ld.param.f32 %f3,[p_slope];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KLEAKY_DONE; mul.wide.u32 %rd3,%r5,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f1,[%rd4];
    setp.ge.f32 %p2,%f1,0f00000000; @%p2 bra KLEAKY_STORE; mul.f32 %f1,%f1,%f3;
KLEAKY_STORE: st.global.f32 [%rd5],%f1;
KLEAKY_DONE: ret;
}

.visible .entry kai_kokoro_sigmoid_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<7>; .reg .f32 %f<7>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KSIG_DONE; mul.wide.u32 %rd3,%r5,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f1,[%rd4];
    neg.f32 %f2,%f1; mul.f32 %f2,%f2,0f3FB8AA3B; ex2.approx.f32 %f3,%f2;
    add.f32 %f4,%f3,0f3F800000; rcp.approx.f32 %f5,%f4; st.global.f32 [%rd5],%f5;
KSIG_DONE: ret;
}

.visible .entry kai_kokoro_tanh_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<7>; .reg .f32 %f<10>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KTANH_DONE; mul.wide.u32 %rd3,%r5,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f1,[%rd4];
    mul.f32 %f2,%f1,0fC0000000; mul.f32 %f2,%f2,0f3FB8AA3B; ex2.approx.f32 %f3,%f2;
    add.f32 %f4,%f3,0f3F800000; rcp.approx.f32 %f5,%f4; mul.f32 %f6,%f5,0f40000000;
    add.f32 %f7,%f6,0fBF800000; st.global.f32 [%rd5],%f7;
KTANH_DONE: ret;
}

.visible .entry kai_kokoro_exp_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<7>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KEXP_DONE; mul.wide.u32 %rd3,%r5,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f1,[%rd4];
    mul.f32 %f2,%f1,0f3FB8AA3B; ex2.approx.f32 %f3,%f2; st.global.f32 [%rd5],%f3;
KEXP_DONE: ret;
}

.visible .entry kai_kokoro_sin_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<7>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KSIN_DONE; mul.wide.u32 %rd3,%r5,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f1,[%rd4];
    sin.approx.f32 %f2,%f1; st.global.f32 [%rd5],%f2;
KSIN_DONE: ret;
}

.visible .entry kai_kokoro_snake_f32(
    .param .u64 p_x, .param .u64 p_alpha, .param .u64 p_out,
    .param .u32 p_channels, .param .u32 p_time)
{
    .reg .pred %p<3>; .reg .b32 %r<10>; .reg .b64 %rd<10>; .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_alpha]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_channels]; ld.param.u32 %r2,[p_time]; mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    mul.lo.u32 %r7,%r1,%r2; setp.ge.u32 %p1,%r6,%r7; @%p1 bra KSNAKE_DONE;
    div.u32 %r8,%r6,%r2; mul.wide.u32 %rd4,%r6,4; mul.wide.u32 %rd5,%r8,4;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; add.u64 %rd8,%rd3,%rd4;
    ld.global.f32 %f1,[%rd6]; ld.global.f32 %f2,[%rd7]; max.f32 %f2,%f2,0f358637BD;
    mul.f32 %f3,%f1,%f2; sin.approx.f32 %f4,%f3; mul.f32 %f5,%f4,%f4;
    rcp.approx.f32 %f6,%f2; fma.rn.f32 %f7,%f5,%f6,%f1; st.global.f32 [%rd8],%f7;
KSNAKE_DONE: ret;
}

.visible .entry kai_kokoro_instance_norm_f32(
    .param .u64 p_x, .param .u64 p_weight, .param .u64 p_bias, .param .u64 p_out,
    .param .u32 p_channels, .param .u32 p_time, .param .u32 p_has_weight,
    .param .u32 p_has_bias, .param .f32 p_eps)
{
    .reg .pred %p<6>; .reg .b32 %r<14>; .reg .b64 %rd<16>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_weight]; ld.param.u64 %rd3,[p_bias]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_channels]; ld.param.u32 %r2,[p_time]; ld.param.u32 %r3,[p_has_weight];
    ld.param.u32 %r4,[p_has_bias]; ld.param.f32 %f10,[p_eps]; mov.u32 %r5,%ctaid.x;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KIN_DONE; mul.lo.u32 %r6,%r5,%r2;
    mov.f32 %f1,0f00000000; mov.u32 %r7,0;
KIN_MEAN: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KIN_MEAN_DONE; add.u32 %r8,%r6,%r7;
    mul.wide.u32 %rd5,%r8,4; add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6]; add.f32 %f1,%f1,%f2;
    add.u32 %r7,%r7,1; bra KIN_MEAN;
KIN_MEAN_DONE: cvt.rn.f32.u32 %f3,%r2; div.rn.f32 %f1,%f1,%f3; mov.f32 %f4,0f00000000; mov.u32 %r7,0;
KIN_VAR: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KIN_VAR_DONE; add.u32 %r8,%r6,%r7;
    mul.wide.u32 %rd5,%r8,4; add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6]; sub.f32 %f5,%f2,%f1;
    fma.rn.f32 %f4,%f5,%f5,%f4; add.u32 %r7,%r7,1; bra KIN_VAR;
KIN_VAR_DONE: div.rn.f32 %f4,%f4,%f3; add.f32 %f4,%f4,%f10; rsqrt.approx.f32 %f6,%f4;
    mov.f32 %f7,0f3F800000; mov.f32 %f8,0f00000000; setp.eq.u32 %p3,%r3,0; @%p3 bra KIN_BIAS;
    mul.wide.u32 %rd7,%r5,4; add.u64 %rd8,%rd2,%rd7; ld.global.f32 %f7,[%rd8];
KIN_BIAS: setp.eq.u32 %p4,%r4,0; @%p4 bra KIN_WRITE_PREP; mul.wide.u32 %rd9,%r5,4; add.u64 %rd10,%rd3,%rd9; ld.global.f32 %f8,[%rd10];
KIN_WRITE_PREP: mov.u32 %r7,0;
KIN_WRITE: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KIN_DONE; add.u32 %r8,%r6,%r7;
    mul.wide.u32 %rd5,%r8,4; add.u64 %rd6,%rd1,%rd5; add.u64 %rd11,%rd4,%rd5; ld.global.f32 %f2,[%rd6];
    sub.f32 %f9,%f2,%f1; mul.f32 %f9,%f9,%f6; fma.rn.f32 %f9,%f9,%f7,%f8; st.global.f32 [%rd11],%f9;
    add.u32 %r7,%r7,1; bra KIN_WRITE;
KIN_DONE: ret;
}

.visible .entry kai_kokoro_layer_norm_rows_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_rows, .param .u32 p_cols, .param .f32 p_eps)
{
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .b64 %rd<12>; .reg .f32 %f<10>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    ld.param.f32 %f8,[p_eps]; mov.u32 %r3,%ctaid.x; setp.ge.u32 %p1,%r3,%r1; @%p1 bra KLN_DONE;
    mul.lo.u32 %r4,%r3,%r2; mov.f32 %f1,0f00000000; mov.u32 %r5,0;
KLN_MEAN: setp.ge.u32 %p2,%r5,%r2; @%p2 bra KLN_MEAN_DONE; add.u32 %r6,%r4,%r5;
    mul.wide.u32 %rd3,%r6,4; add.u64 %rd4,%rd1,%rd3; ld.global.f32 %f2,[%rd4]; add.f32 %f1,%f1,%f2;
    add.u32 %r5,%r5,1; bra KLN_MEAN;
KLN_MEAN_DONE: cvt.rn.f32.u32 %f3,%r2; div.rn.f32 %f1,%f1,%f3; mov.f32 %f4,0f00000000; mov.u32 %r5,0;
KLN_VAR: setp.ge.u32 %p2,%r5,%r2; @%p2 bra KLN_VAR_DONE; add.u32 %r6,%r4,%r5;
    mul.wide.u32 %rd3,%r6,4; add.u64 %rd4,%rd1,%rd3; ld.global.f32 %f2,[%rd4]; sub.f32 %f5,%f2,%f1;
    fma.rn.f32 %f4,%f5,%f5,%f4; add.u32 %r5,%r5,1; bra KLN_VAR;
KLN_VAR_DONE: div.rn.f32 %f4,%f4,%f3; add.f32 %f4,%f4,%f8; rsqrt.approx.f32 %f6,%f4; mov.u32 %r5,0;
KLN_WRITE: setp.ge.u32 %p2,%r5,%r2; @%p2 bra KLN_DONE; add.u32 %r6,%r4,%r5; mul.wide.u32 %rd3,%r6,4;
    add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3; ld.global.f32 %f2,[%rd4]; sub.f32 %f7,%f2,%f1;
    mul.f32 %f7,%f7,%f6; st.global.f32 [%rd5],%f7; add.u32 %r5,%r5,1; bra KLN_WRITE;
KLN_DONE: ret;
}

.visible .entry kai_kokoro_channel_affine_f32(
    .param .u64 p_x, .param .u64 p_gamma, .param .u64 p_beta, .param .u64 p_out,
    .param .u32 p_channels, .param .u32 p_time, .param .u32 p_add_one)
{
    .reg .pred %p<2>; .reg .b32 %r<11>; .reg .b64 %rd<12>; .reg .f32 %f<6>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_gamma]; ld.param.u64 %rd3,[p_beta]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_channels]; ld.param.u32 %r2,[p_time]; ld.param.u32 %r3,[p_add_one];
    mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.s32 %r7,%r4,%r5,%r6;
    mul.lo.u32 %r8,%r1,%r2; setp.ge.u32 %p1,%r7,%r8; @%p1 bra KCAF_DONE; div.u32 %r9,%r7,%r2;
    mul.wide.u32 %rd5,%r7,4; mul.wide.u32 %rd6,%r9,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd4,%rd5;
    add.u64 %rd9,%rd2,%rd6; add.u64 %rd10,%rd3,%rd6; ld.global.f32 %f1,[%rd7]; ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10]; cvt.rn.f32.u32 %f4,%r3; add.f32 %f2,%f2,%f4; fma.rn.f32 %f5,%f1,%f2,%f3;
    st.global.f32 [%rd8],%f5;
KCAF_DONE: ret;
}

.visible .entry kai_kokoro_feature_affine_rows_f32(
    .param .u64 p_x, .param .u64 p_gamma, .param .u64 p_beta, .param .u64 p_out,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_add_one)
{
    .reg .pred %p<2>; .reg .b32 %r<11>; .reg .b64 %rd<12>; .reg .f32 %f<6>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_gamma]; ld.param.u64 %rd3,[p_beta]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols]; ld.param.u32 %r3,[p_add_one];
    mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.s32 %r7,%r4,%r5,%r6;
    mul.lo.u32 %r8,%r1,%r2; setp.ge.u32 %p1,%r7,%r8; @%p1 bra KFA_DONE; rem.u32 %r9,%r7,%r2;
    mul.wide.u32 %rd5,%r7,4; mul.wide.u32 %rd6,%r9,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd4,%rd5;
    add.u64 %rd9,%rd2,%rd6; add.u64 %rd10,%rd3,%rd6; ld.global.f32 %f1,[%rd7]; ld.global.f32 %f2,[%rd9];
    ld.global.f32 %f3,[%rd10]; cvt.rn.f32.u32 %f4,%r3; add.f32 %f2,%f2,%f4; fma.rn.f32 %f5,%f1,%f2,%f3;
    st.global.f32 [%rd8],%f5;
KFA_DONE: ret;
}

.visible .entry kai_kokoro_concat_style_rows_f32(
    .param .u64 p_x, .param .u64 p_style, .param .u64 p_out,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_style_cols)
{
    .reg .pred %p<4>; .reg .b32 %r<16>; .reg .b64 %rd<12>; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_style]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols]; ld.param.u32 %r3,[p_style_cols]; add.u32 %r4,%r2,%r3;
    mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.s32 %r8,%r5,%r6,%r7;
    mul.lo.u32 %r9,%r1,%r4; setp.ge.u32 %p1,%r8,%r9; @%p1 bra KCAT_DONE; div.u32 %r10,%r8,%r4; rem.u32 %r11,%r8,%r4;
    setp.lt.u32 %p2,%r11,%r2; @!%p2 bra KCAT_STYLE; mul.lo.u32 %r12,%r10,%r2; add.u32 %r12,%r12,%r11;
    mul.wide.u32 %rd4,%r12,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f1,[%rd5]; bra KCAT_STORE;
KCAT_STYLE: sub.u32 %r13,%r11,%r2; mul.wide.u32 %rd6,%r13,4; add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f1,[%rd7];
KCAT_STORE: mul.wide.u32 %rd8,%r8,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
KCAT_DONE: ret;
}

.visible .entry kai_kokoro_nearest2_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_channels, .param .u32 p_time)
{
    .reg .pred %p<2>; .reg .b32 %r<12>; .reg .b64 %rd<10>; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_channels]; ld.param.u32 %r2,[p_time];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    mul.lo.u32 %r7,%r1,%r2; setp.ge.u32 %p1,%r6,%r7; @%p1 bra KN2_DONE; div.u32 %r8,%r6,%r2;
    rem.u32 %r9,%r6,%r2; shl.b32 %r10,%r2,1; mul.lo.u32 %r11,%r8,%r10; shl.b32 %r9,%r9,1; add.u32 %r11,%r11,%r9;
    mul.wide.u32 %rd3,%r6,4; mul.wide.u32 %rd4,%r11,4; add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4;
    ld.global.f32 %f1,[%rd5]; st.global.f32 [%rd6],%f1; st.global.f32 [%rd6+4],%f1;
KN2_DONE: ret;
}

.visible .entry kai_kokoro_add_scaled_f32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_out, .param .u32 p_n, .param .f32 p_scale)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<9>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b]; ld.param.u64 %rd3,[p_out]; ld.param.u32 %r1,[p_n]; ld.param.f32 %f3,[p_scale];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra KADD_DONE; mul.wide.u32 %rd4,%r5,4; add.u64 %rd5,%rd1,%rd4;
    add.u64 %rd6,%rd2,%rd4; add.u64 %rd7,%rd3,%rd4; ld.global.f32 %f1,[%rd5]; ld.global.f32 %f2,[%rd6];
    add.f32 %f1,%f1,%f2; mul.f32 %f1,%f1,%f3; st.global.f32 [%rd7],%f1;
KADD_DONE: ret;
}

.visible .entry kai_kokoro_lstm_gates_f32(
    .param .u64 p_input, .param .u64 p_wih, .param .u64 p_whh,
    .param .u64 p_bih, .param .u64 p_bhh, .param .u64 p_h, .param .u64 p_gates,
    .param .u32 p_input_offset, .param .u32 p_input_size, .param .u32 p_hidden)
{
    .reg .pred %p<4>; .reg .b32 %r<18>; .reg .b64 %rd<20>; .reg .f32 %f<7>;
    ld.param.u64 %rd1,[p_input]; ld.param.u64 %rd2,[p_wih]; ld.param.u64 %rd3,[p_whh];
    ld.param.u64 %rd4,[p_bih]; ld.param.u64 %rd5,[p_bhh]; ld.param.u64 %rd6,[p_h]; ld.param.u64 %rd7,[p_gates];
    ld.param.u32 %r1,[p_input_offset]; ld.param.u32 %r2,[p_input_size]; ld.param.u32 %r3,[p_hidden];
    mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.s32 %r7,%r4,%r5,%r6;
    shl.b32 %r8,%r3,2; setp.ge.u32 %p1,%r7,%r8; @%p1 bra KLSTM_G_DONE;
    mul.wide.u32 %rd8,%r7,4; add.u64 %rd9,%rd4,%rd8; add.u64 %rd10,%rd5,%rd8;
    ld.global.f32 %f1,[%rd9]; ld.global.f32 %f2,[%rd10]; add.f32 %f1,%f1,%f2;
    mul.lo.u32 %r9,%r7,%r2; mov.u32 %r10,0;
KLSTM_G_I: setp.ge.u32 %p2,%r10,%r2; @%p2 bra KLSTM_G_H; add.u32 %r11,%r1,%r10;
    mul.wide.u32 %rd11,%r11,4; add.u64 %rd12,%rd1,%rd11; add.u32 %r12,%r9,%r10; mul.wide.u32 %rd13,%r12,4;
    add.u64 %rd14,%rd2,%rd13; ld.global.f32 %f3,[%rd12]; ld.global.f32 %f4,[%rd14]; fma.rn.f32 %f1,%f3,%f4,%f1;
    add.u32 %r10,%r10,1; bra KLSTM_G_I;
KLSTM_G_H: mul.lo.u32 %r13,%r7,%r3; mov.u32 %r10,0;
KLSTM_G_HL: setp.ge.u32 %p2,%r10,%r3; @%p2 bra KLSTM_G_STORE; mul.wide.u32 %rd11,%r10,4;
    add.u64 %rd12,%rd6,%rd11; add.u32 %r14,%r13,%r10; mul.wide.u32 %rd13,%r14,4; add.u64 %rd14,%rd3,%rd13;
    ld.global.f32 %f3,[%rd12]; ld.global.f32 %f4,[%rd14]; fma.rn.f32 %f1,%f3,%f4,%f1; add.u32 %r10,%r10,1; bra KLSTM_G_HL;
KLSTM_G_STORE: add.u64 %rd15,%rd7,%rd8; st.global.f32 [%rd15],%f1;
KLSTM_G_DONE: ret;
}

.visible .entry kai_kokoro_lstm_step_f32(
    .param .u64 p_gates, .param .u64 p_h, .param .u64 p_c, .param .u64 p_out,
    .param .u32 p_out_offset, .param .u32 p_hidden)
{
    .reg .pred %p<2>; .reg .b32 %r<14>; .reg .b64 %rd<18>; .reg .f32 %f<24>;
    ld.param.u64 %rd1,[p_gates]; ld.param.u64 %rd2,[p_h]; ld.param.u64 %rd3,[p_c]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_out_offset]; ld.param.u32 %r2,[p_hidden]; mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5; setp.ge.u32 %p1,%r6,%r2; @%p1 bra KLSTM_S_DONE;
    add.u32 %r7,%r6,%r2; shl.b32 %r8,%r2,1; add.u32 %r8,%r8,%r6; mad.lo.s32 %r9,%r2,3,%r6;
    mul.wide.u32 %rd5,%r6,4; mul.wide.u32 %rd6,%r7,4; mul.wide.u32 %rd7,%r8,4; mul.wide.u32 %rd8,%r9,4;
    add.u64 %rd9,%rd1,%rd5; add.u64 %rd10,%rd1,%rd6; add.u64 %rd11,%rd1,%rd7; add.u64 %rd12,%rd1,%rd8;
    ld.global.f32 %f1,[%rd9]; ld.global.f32 %f2,[%rd10]; ld.global.f32 %f3,[%rd11]; ld.global.f32 %f4,[%rd12];
    neg.f32 %f5,%f1; mul.f32 %f5,%f5,0f3FB8AA3B; ex2.approx.f32 %f6,%f5; add.f32 %f6,%f6,0f3F800000; rcp.approx.f32 %f7,%f6;
    neg.f32 %f8,%f2; mul.f32 %f8,%f8,0f3FB8AA3B; ex2.approx.f32 %f9,%f8; add.f32 %f9,%f9,0f3F800000; rcp.approx.f32 %f10,%f9;
    mul.f32 %f11,%f3,0fC0000000; mul.f32 %f11,%f11,0f3FB8AA3B; ex2.approx.f32 %f12,%f11; add.f32 %f12,%f12,0f3F800000;
    rcp.approx.f32 %f13,%f12; mul.f32 %f13,%f13,0f40000000; add.f32 %f13,%f13,0fBF800000;
    neg.f32 %f14,%f4; mul.f32 %f14,%f14,0f3FB8AA3B; ex2.approx.f32 %f15,%f14; add.f32 %f15,%f15,0f3F800000; rcp.approx.f32 %f16,%f15;
    add.u64 %rd13,%rd3,%rd5; ld.global.f32 %f17,[%rd13]; mul.f32 %f18,%f10,%f17; fma.rn.f32 %f18,%f7,%f13,%f18;
    mul.f32 %f19,%f18,0fC0000000; mul.f32 %f19,%f19,0f3FB8AA3B; ex2.approx.f32 %f20,%f19; add.f32 %f20,%f20,0f3F800000;
    rcp.approx.f32 %f21,%f20; mul.f32 %f21,%f21,0f40000000; add.f32 %f21,%f21,0fBF800000; mul.f32 %f22,%f16,%f21;
    add.u64 %rd14,%rd2,%rd5; st.global.f32 [%rd13],%f18; st.global.f32 [%rd14],%f22;
    add.u32 %r10,%r1,%r6; mul.wide.u32 %rd15,%r10,4; add.u64 %rd16,%rd4,%rd15; st.global.f32 [%rd16],%f22;
KLSTM_S_DONE: ret;
}

.shared .align 4 .b8 kokoro_attn_softmax_shared[1024];
.visible .entry kai_kokoro_attention_qk_f32(
    .param .u64 p_q, .param .u64 p_k, .param .u64 p_scores,
    .param .u32 p_tokens, .param .u32 p_hidden, .param .u32 p_heads, .param .f32 p_scale)
{
    .reg .pred %p<3>; .reg .b32 %r<24>; .reg .b64 %rd<14>; .reg .f32 %f<6>;
    ld.param.u64 %rd1,[p_q]; ld.param.u64 %rd2,[p_k]; ld.param.u64 %rd3,[p_scores];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_hidden]; ld.param.u32 %r3,[p_heads]; ld.param.f32 %f4,[p_scale];
    mov.u32 %r4,%ctaid.y; mul.lo.u32 %r5,%r1,%r3; setp.ge.u32 %p1,%r4,%r5; @%p1 bra KAQK_DONE;
    div.u32 %r6,%r4,%r3; rem.u32 %r7,%r4,%r3; div.u32 %r8,%r2,%r3;
    mov.u32 %r9,%ctaid.x; mov.u32 %r10,%ntid.x; mov.u32 %r11,%tid.x; mad.lo.s32 %r12,%r9,%r10,%r11;
    setp.ge.u32 %p2,%r12,%r1; @%p2 bra KAQK_DONE;
    mul.lo.u32 %r13,%r6,%r2; mul.lo.u32 %r14,%r12,%r2; mul.lo.u32 %r15,%r7,%r8;
    add.u32 %r13,%r13,%r15; add.u32 %r14,%r14,%r15;
    mov.f32 %f1,0f00000000; mov.u32 %r16,0;
KAQK_D: setp.ge.u32 %p2,%r16,%r8; @%p2 bra KAQK_STORE;
    add.u32 %r17,%r13,%r16; add.u32 %r18,%r14,%r16; mul.wide.u32 %rd4,%r17,4; mul.wide.u32 %rd5,%r18,4;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; ld.global.f32 %f2,[%rd6]; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r16,%r16,1; bra KAQK_D;
KAQK_STORE:
    mul.f32 %f1,%f1,%f4; mul.lo.u32 %r19,%r4,%r1; add.u32 %r19,%r19,%r12; mul.wide.u32 %rd8,%r19,4;
    add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
KAQK_DONE: ret;
}

.visible .entry kai_kokoro_softmax_rows_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .b64 %rd<14>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; setp.ge.u32 %p1,%r3,%r1; @%p1 bra KSMR_DONE; mov.u32 %r4,%tid.x; mov.u32 %r5,%ntid.x;
    mov.u64 %rd3,kokoro_attn_softmax_shared; mul.lo.u32 %r6,%r3,%r2; mov.f32 %f1,0fFF7FFFFF; mov.u32 %r7,%r4;
KSMR_MAX_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KSMR_MAX_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; max.f32 %f1,%f1,%f2; add.u32 %r7,%r7,%r5; bra KSMR_MAX_LOOP;
KSMR_MAX_DONE: mul.wide.u32 %rd6,%r4,4; add.u64 %rd7,%rd3,%rd6; st.shared.f32 [%rd7],%f1; bar.sync 0; mov.u32 %r9,128;
KSMR_MAX_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra KSMR_MAX_READY; setp.ge.u32 %p4,%r4,%r9; @%p4 bra KSMR_MAX_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f3,[%rd7]; ld.shared.f32 %f4,[%rd9];
    max.f32 %f3,%f3,%f4; st.shared.f32 [%rd7],%f3;
KSMR_MAX_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra KSMR_MAX_REDUCE;
KSMR_MAX_READY: ld.shared.f32 %f5,[%rd3]; mov.f32 %f6,0f00000000; mov.u32 %r7,%r4;
KSMR_EXP_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KSMR_EXP_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd1,%rd4; add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f2,[%rd5]; sub.f32 %f7,%f2,%f5;
    mul.f32 %f7,%f7,0f3FB8AA3B; ex2.approx.f32 %f8,%f7; st.global.f32 [%rd10],%f8; add.f32 %f6,%f6,%f8;
    add.u32 %r7,%r7,%r5; bra KSMR_EXP_LOOP;
KSMR_EXP_DONE: st.shared.f32 [%rd7],%f6; bar.sync 0; mov.u32 %r9,128;
KSMR_SUM_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra KSMR_SUM_READY; setp.ge.u32 %p4,%r4,%r9; @%p4 bra KSMR_SUM_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f9,[%rd7]; ld.shared.f32 %f10,[%rd9];
    add.f32 %f9,%f9,%f10; st.shared.f32 [%rd7],%f9;
KSMR_SUM_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra KSMR_SUM_REDUCE;
KSMR_SUM_READY: ld.shared.f32 %f11,[%rd3]; rcp.approx.f32 %f12,%f11; mov.u32 %r7,%r4;
KSMR_NORM_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra KSMR_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f8,[%rd10]; mul.f32 %f8,%f8,%f12; st.global.f32 [%rd10],%f8;
    add.u32 %r7,%r7,%r5; bra KSMR_NORM_LOOP;
KSMR_DONE: ret;
}

.visible .entry kai_kokoro_attention_v_f32(
    .param .u64 p_prob, .param .u64 p_v, .param .u64 p_out,
    .param .u32 p_tokens, .param .u32 p_hidden, .param .u32 p_heads)
{
    .reg .pred %p<3>; .reg .b32 %r<26>; .reg .b64 %rd<14>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_prob]; ld.param.u64 %rd2,[p_v]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_hidden]; ld.param.u32 %r3,[p_heads];
    mov.u32 %r4,%ctaid.y; mul.lo.u32 %r5,%r1,%r3; setp.ge.u32 %p1,%r4,%r5; @%p1 bra KAV_DONE;
    div.u32 %r6,%r4,%r3; rem.u32 %r7,%r4,%r3; div.u32 %r8,%r2,%r3;
    mov.u32 %r9,%ctaid.x; mov.u32 %r10,%ntid.x; mov.u32 %r11,%tid.x; mad.lo.s32 %r12,%r9,%r10,%r11;
    setp.ge.u32 %p2,%r12,%r8; @%p2 bra KAV_DONE;
    mov.f32 %f1,0f00000000; mov.u32 %r13,0; mul.lo.u32 %r14,%r4,%r1; mul.lo.u32 %r15,%r7,%r8; add.u32 %r15,%r15,%r12;
KAV_LOOP: setp.ge.u32 %p2,%r13,%r1; @%p2 bra KAV_STORE;
    add.u32 %r18,%r14,%r13; mul.wide.u32 %rd4,%r18,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5];
    mul.lo.u32 %r19,%r13,%r2; add.u32 %r19,%r19,%r15;
    mul.wide.u32 %rd6,%r19,4; add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r13,%r13,1; bra KAV_LOOP;
KAV_STORE:
    mul.lo.u32 %r20,%r6,%r2; add.u32 %r20,%r20,%r15; mul.wide.u32 %rd8,%r20,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
KAV_DONE: ret;
}

""";

    private final PhoenixCudaDriver cuda;
    private final Arena arena = Arena.ofShared();
    private final MemorySegment context;
    private MemorySegment module;
    private MemorySegment fill;
    private MemorySegment leakyRelu;
    private MemorySegment sigmoid;
    private MemorySegment tanh;
    private MemorySegment exp;
    private MemorySegment sin;
    private MemorySegment snake;
    private MemorySegment instanceNorm;
    private MemorySegment layerNormRows;
    private MemorySegment channelAffine;
    private MemorySegment featureAffineRows;
    private MemorySegment concatStyleRows;
    private MemorySegment nearest2;
    private MemorySegment addScaled;
    private MemorySegment lstmGates;
    private MemorySegment lstmStep;
    private MemorySegment attentionQk;
    private MemorySegment attentionSoftmaxRows;
    private MemorySegment attentionV;
    private boolean closed;

    private PhoenixCudaKokoroPrimitives(PhoenixCudaF32MatVec peer) throws Throwable {
        if (peer == null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        this.cuda = peer.sharedDriver();
        this.context = peer.sharedContext();
        PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context),
                "cuCtxSetCurrent(kokoro-primitives)");
        try (Arena call = Arena.ofConfined()) {
            byte[] bytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptx = call.allocate(bytes.length, 1);
            MemorySegment.copy(bytes, 0, ptx, ValueLayout.JAVA_BYTE, 0, bytes.length);
            MemorySegment out = call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(out, ptx),
                    "cuModuleLoadData(kokoro-primitives)");
            module = out.get(ValueLayout.ADDRESS, 0);
            fill = function(call, "kai_kokoro_fill_f32");
            leakyRelu = function(call, "kai_kokoro_leaky_relu_f32");
            sigmoid = function(call, "kai_kokoro_sigmoid_f32");
            tanh = function(call, "kai_kokoro_tanh_f32");
            exp = function(call, "kai_kokoro_exp_f32");
            sin = function(call, "kai_kokoro_sin_f32");
            snake = function(call, "kai_kokoro_snake_f32");
            instanceNorm = function(call, "kai_kokoro_instance_norm_f32");
            layerNormRows = function(call, "kai_kokoro_layer_norm_rows_f32");
            channelAffine = function(call, "kai_kokoro_channel_affine_f32");
            featureAffineRows = function(call, "kai_kokoro_feature_affine_rows_f32");
            concatStyleRows = function(call, "kai_kokoro_concat_style_rows_f32");
            nearest2 = function(call, "kai_kokoro_nearest2_f32");
            addScaled = function(call, "kai_kokoro_add_scaled_f32");
            lstmGates = function(call, "kai_kokoro_lstm_gates_f32");
            lstmStep = function(call, "kai_kokoro_lstm_step_f32");
            attentionQk = function(call, "kai_kokoro_attention_qk_f32");
            attentionSoftmaxRows = function(call, "kai_kokoro_softmax_rows_f32");
            attentionV = function(call, "kai_kokoro_attention_v_f32");
        }
    }

    public static PhoenixCudaKokoroPrimitives openShared(PhoenixCudaF32MatVec peer) {
        try { return new PhoenixCudaKokoroPrimitives(peer); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    public void fillNoSync(PhoenixCudaBuffer x, int elements, float value) {
        require(x, elements, "fill");
        try (Arena call=Arena.ofConfined()) {
            MemorySegment p=params(call,3);
            setLong(call,p,0,x.deviceAddress()); setInt(call,p,1,elements); setFloat(call,p,2,value);
            launch(fill,(elements+255)/256,256,p,"cuLaunchKernel(kokoro-fill)");
        } catch(Throwable failure){ throw propagate(failure); }
    }

    public void leakyReluNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int elements, float slope) {
        require(x,elements,"leaky-x"); require(out,elements,"leaky-out");
        launchUnaryScalar(leakyRelu,x,out,elements,slope,"kokoro-leaky");
    }

    public void sigmoidNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int elements) {
        launchUnary(sigmoid,x,out,elements,"kokoro-sigmoid");
    }

    public void tanhNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int elements) {
        launchUnary(tanh,x,out,elements,"kokoro-tanh");
    }

    public void expNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int elements) {
        launchUnary(exp,x,out,elements,"kokoro-exp");
    }

    public void sinNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int elements) {
        launchUnary(sin,x,out,elements,"kokoro-sin");
    }

    public void snakeNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer alpha, PhoenixCudaBuffer out,
            int channels, int time) {
        int n=Math.multiplyExact(channels,time); require(x,n,"snake-x"); require(alpha,channels,"snake-alpha"); require(out,n,"snake-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,5);
            setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,alpha.deviceAddress()); setLong(call,p,2,out.deviceAddress());
            setInt(call,p,3,channels); setInt(call,p,4,time);
            launch(snake,(n+255)/256,256,p,"cuLaunchKernel(kokoro-snake)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void instanceNormNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer weight, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int channels, int time, float eps) {
        int n=Math.multiplyExact(channels,time); require(x,n,"instanceNorm-x"); require(out,n,"instanceNorm-out");
        if(weight!=null)require(weight,channels,"instanceNorm-weight"); if(bias!=null)require(bias,channels,"instanceNorm-bias");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,9);
            setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,weight==null?0L:weight.deviceAddress());
            setLong(call,p,2,bias==null?0L:bias.deviceAddress()); setLong(call,p,3,out.deviceAddress());
            setInt(call,p,4,channels); setInt(call,p,5,time); setInt(call,p,6,weight==null?0:1); setInt(call,p,7,bias==null?0:1); setFloat(call,p,8,eps);
            launch(instanceNorm,channels,1,p,"cuLaunchKernel(kokoro-instance-norm)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void layerNormRowsNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int rows, int cols, float eps) {
        int n=Math.multiplyExact(rows,cols); require(x,n,"layerNorm-x"); require(out,n,"layerNorm-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,5); setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,out.deviceAddress());
            setInt(call,p,2,rows); setInt(call,p,3,cols); setFloat(call,p,4,eps);
            launch(layerNormRows,rows,1,p,"cuLaunchKernel(kokoro-layer-norm-rows)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /** Applies ((addOne?1:0)+gamma[c])*x[c,t]+beta[c]. */
    public void channelAffineNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer gamma, PhoenixCudaBuffer beta,
            PhoenixCudaBuffer out, int channels, int time, boolean addOne) {
        int n=Math.multiplyExact(channels,time); require(x,n,"affine-x"); require(gamma,channels,"affine-gamma");
        require(beta,channels,"affine-beta"); require(out,n,"affine-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,7); setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,gamma.deviceAddress());
            setLong(call,p,2,beta.deviceAddress()); setLong(call,p,3,out.deviceAddress()); setInt(call,p,4,channels); setInt(call,p,5,time); setInt(call,p,6,addOne?1:0);
            launch(channelAffine,(n+255)/256,256,p,"cuLaunchKernel(kokoro-channel-affine)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void featureAffineRowsNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer gamma, PhoenixCudaBuffer beta,
            PhoenixCudaBuffer out, int rows, int cols, boolean addOne) {
        int n=Math.multiplyExact(rows,cols); require(x,n,"feature-affine-x"); require(gamma,cols,"feature-affine-gamma");
        require(beta,cols,"feature-affine-beta"); require(out,n,"feature-affine-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,7); setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,gamma.deviceAddress());
            setLong(call,p,2,beta.deviceAddress()); setLong(call,p,3,out.deviceAddress()); setInt(call,p,4,rows); setInt(call,p,5,cols); setInt(call,p,6,addOne?1:0);
            launch(featureAffineRows,(n+255)/256,256,p,"cuLaunchKernel(kokoro-feature-affine-rows)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void concatStyleRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer style,PhoenixCudaBuffer out,
            int rows,int cols,int styleCols){
        int in=Math.multiplyExact(rows,cols), totalCols=Math.addExact(cols,styleCols), n=Math.multiplyExact(rows,totalCols);
        require(x,in,"concat-style-x");require(style,styleCols,"concat-style-style");require(out,n,"concat-style-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,6);setLong(call,p,0,x.deviceAddress());setLong(call,p,1,style.deviceAddress());setLong(call,p,2,out.deviceAddress());
            setInt(call,p,3,rows);setInt(call,p,4,cols);setInt(call,p,5,styleCols);launch(concatStyleRows,(n+255)/256,256,p,"cuLaunchKernel(kokoro-concat-style-rows)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void nearest2NoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer out, int channels, int time) {
        int n=Math.multiplyExact(channels,time); require(x,n,"nearest2-x"); require(out,Math.multiplyExact(n,2),"nearest2-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,4); setLong(call,p,0,x.deviceAddress()); setLong(call,p,1,out.deviceAddress()); setInt(call,p,2,channels); setInt(call,p,3,time);
            launch(nearest2,(n+255)/256,256,p,"cuLaunchKernel(kokoro-nearest2)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void addScaledNoSync(PhoenixCudaBuffer a, PhoenixCudaBuffer b, PhoenixCudaBuffer out, int elements, float scale) {
        require(a,elements,"add-a"); require(b,elements,"add-b"); require(out,elements,"add-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,5); setLong(call,p,0,a.deviceAddress()); setLong(call,p,1,b.deviceAddress()); setLong(call,p,2,out.deviceAddress());
            setInt(call,p,3,elements); setFloat(call,p,4,scale); launch(addScaled,(elements+255)/256,256,p,"cuLaunchKernel(kokoro-add-scaled)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void lstmGatesNoSync(PhoenixCudaBuffer input, PhoenixCudaBuffer wih, PhoenixCudaBuffer whh,
            PhoenixCudaBuffer bih, PhoenixCudaBuffer bhh, PhoenixCudaBuffer h, PhoenixCudaBuffer gates,
            int inputOffset, int inputSize, int hidden) {
        if(inputOffset<0||inputSize<=0||hidden<=0)throw new IllegalArgumentException("Kokoro LSTM geometry");
        require(input,inputOffset+inputSize,"lstm-input"); require(wih,Math.multiplyExact(4*hidden,inputSize),"lstm-wih");
        require(whh,Math.multiplyExact(4*hidden,hidden),"lstm-whh"); require(bih,4*hidden,"lstm-bih"); require(bhh,4*hidden,"lstm-bhh");
        require(h,hidden,"lstm-h"); require(gates,4*hidden,"lstm-gates");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,10); setLong(call,p,0,input.deviceAddress()); setLong(call,p,1,wih.deviceAddress()); setLong(call,p,2,whh.deviceAddress());
            setLong(call,p,3,bih.deviceAddress()); setLong(call,p,4,bhh.deviceAddress()); setLong(call,p,5,h.deviceAddress()); setLong(call,p,6,gates.deviceAddress());
            setInt(call,p,7,inputOffset); setInt(call,p,8,inputSize); setInt(call,p,9,hidden);
            int gateCount=Math.multiplyExact(4,hidden); launch(lstmGates,(gateCount+127)/128,128,p,"cuLaunchKernel(kokoro-lstm-gates)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public void lstmStepNoSync(PhoenixCudaBuffer gates, PhoenixCudaBuffer h, PhoenixCudaBuffer c,
            PhoenixCudaBuffer out, int outOffset, int hidden) {
        if(outOffset<0||hidden<=0)throw new IllegalArgumentException("Kokoro LSTM step geometry");
        require(gates,4*hidden,"lstm-gates"); require(h,hidden,"lstm-h"); require(c,hidden,"lstm-c"); require(out,outOffset+hidden,"lstm-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=params(call,6); setLong(call,p,0,gates.deviceAddress()); setLong(call,p,1,h.deviceAddress()); setLong(call,p,2,c.deviceAddress());
            setLong(call,p,3,out.deviceAddress()); setInt(call,p,4,outOffset); setInt(call,p,5,hidden);
            launch(lstmStep,(hidden+127)/128,128,p,"cuLaunchKernel(kokoro-lstm-step)");
        }catch(Throwable failure){throw propagate(failure);}
    }


    /**
     * Bidirectional multi-head self-attention for row-major [tokens,hidden] Q/K/V.
     * QK, row-softmax and P*V remain on the same default stream with no host fence.
     */
    public void selfAttentionNoSync(PhoenixCudaBuffer q, PhoenixCudaBuffer k, PhoenixCudaBuffer v,
            PhoenixCudaBuffer scores, PhoenixCudaBuffer out, int tokens, int hidden, int heads) {
        if(tokens<=0||hidden<=0||heads<=0||hidden%heads!=0)
            throw new IllegalArgumentException("Kokoro attention geometry");
        int n=Math.multiplyExact(tokens,hidden), rows=Math.multiplyExact(tokens,heads);
        int scoreElements=Math.multiplyExact(rows,tokens), dim=hidden/heads;
        require(q,n,"attention-q"); require(k,n,"attention-k"); require(v,n,"attention-v");
        require(scores,scoreElements,"attention-scores"); require(out,n,"attention-out");
        try(Arena call=Arena.ofConfined()){
            MemorySegment qk=params(call,7);
            setLong(call,qk,0,q.deviceAddress()); setLong(call,qk,1,k.deviceAddress()); setLong(call,qk,2,scores.deviceAddress());
            setInt(call,qk,3,tokens); setInt(call,qk,4,hidden); setInt(call,qk,5,heads); setFloat(call,qk,6,(float)(1.0/Math.sqrt(dim)));
            launch2D(attentionQk,(tokens+127)/128,rows,128,qk,"cuLaunchKernel(kokoro-attention-qk)");
            MemorySegment sm=params(call,4);
            setLong(call,sm,0,scores.deviceAddress()); setLong(call,sm,1,scores.deviceAddress()); setInt(call,sm,2,rows); setInt(call,sm,3,tokens);
            launch(attentionSoftmaxRows,rows,256,sm,"cuLaunchKernel(kokoro-attention-softmax)");
            MemorySegment av=params(call,6);
            setLong(call,av,0,scores.deviceAddress()); setLong(call,av,1,v.deviceAddress()); setLong(call,av,2,out.deviceAddress());
            setInt(call,av,3,tokens); setInt(call,av,4,hidden); setInt(call,av,5,heads);
            launch2D(attentionV,(dim+127)/128,rows,128,av,"cuLaunchKernel(kokoro-attention-v)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    private void launchUnary(MemorySegment kernel,PhoenixCudaBuffer x,PhoenixCudaBuffer out,int elements,String op){
        require(x,elements,op+"-x");require(out,elements,op+"-out");
        try(Arena call=Arena.ofConfined()){MemorySegment p=params(call,3);setLong(call,p,0,x.deviceAddress());setLong(call,p,1,out.deviceAddress());setInt(call,p,2,elements);launch(kernel,(elements+255)/256,256,p,"cuLaunchKernel("+op+")");}
        catch(Throwable failure){throw propagate(failure);}
    }
    private void launchUnaryScalar(MemorySegment kernel,PhoenixCudaBuffer x,PhoenixCudaBuffer out,int elements,float scalar,String op){
        require(x,elements,op+"-x");require(out,elements,op+"-out");
        try(Arena call=Arena.ofConfined()){MemorySegment p=params(call,4);setLong(call,p,0,x.deviceAddress());setLong(call,p,1,out.deviceAddress());setInt(call,p,2,elements);setFloat(call,p,3,scalar);launch(kernel,(elements+255)/256,256,p,"cuLaunchKernel("+op+")");}
        catch(Throwable failure){throw propagate(failure);}
    }
    private void launch(MemorySegment kernel,int grid,int block,MemorySegment params,String op)throws Throwable{
        ensureOpen();
        PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(kernel,grid,1,1,block,1,1,0,MemorySegment.NULL,params,MemorySegment.NULL),op);
    }
    private void launch2D(MemorySegment kernel,int gridX,int gridY,int block,MemorySegment params,String op)throws Throwable{
        ensureOpen();
        PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(kernel,gridX,gridY,1,block,1,1,0,MemorySegment.NULL,params,MemorySegment.NULL),op);
    }
    private MemorySegment function(Arena call,String name)throws Throwable{
        MemorySegment out=call.allocate(ValueLayout.ADDRESS);
        PhoenixCudaDriver.check((int)cuda.cuModuleGetFunction.invokeExact(out,module,call.allocateFrom(name)),"cuModuleGetFunction("+name+")");
        return out.get(ValueLayout.ADDRESS,0);
    }
    private static MemorySegment params(Arena a,int n){return a.allocate(ValueLayout.ADDRESS,n);}
    private static void setLong(Arena a,MemorySegment p,int i,long v){MemorySegment q=a.allocate(ValueLayout.JAVA_LONG);q.set(ValueLayout.JAVA_LONG,0,v);p.setAtIndex(ValueLayout.ADDRESS,i,q);}
    private static void setInt(Arena a,MemorySegment p,int i,int v){MemorySegment q=a.allocate(ValueLayout.JAVA_INT);q.set(ValueLayout.JAVA_INT,0,v);p.setAtIndex(ValueLayout.ADDRESS,i,q);}
    private static void setFloat(Arena a,MemorySegment p,int i,float v){MemorySegment q=a.allocate(ValueLayout.JAVA_FLOAT);q.set(ValueLayout.JAVA_FLOAT,0,v);p.setAtIndex(ValueLayout.ADDRESS,i,q);}
    private static void require(PhoenixCudaBuffer b,int elements,String name){if(elements<0||b==null||!b.resident()||b.byteSize()<(long)elements*Float.BYTES)throw new IllegalArgumentException("Kokoro CUDA "+name+" buffer mismatch");}
    private void ensureOpen(){if(closed)throw new IllegalStateException("Kokoro CUDA primitives are closed");}
    private static RuntimeException propagate(Throwable t){return t instanceof RuntimeException r?r:new IllegalStateException(t);}

    @Override public synchronized void close(){
        if(closed)return;closed=true;
        try{if(module!=null&&module!=MemorySegment.NULL)PhoenixCudaDriver.check((int)cuda.cuModuleUnload.invokeExact(module),"cuModuleUnload(kokoro-primitives)");}
        catch(Throwable failure){throw propagate(failure);}finally{module=MemorySegment.NULL;arena.close();}
    }
}
