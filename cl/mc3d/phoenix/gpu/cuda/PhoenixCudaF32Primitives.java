package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * CUDA F32 primitive pack. Shadow probes still use an isolated context;
 * V6.32.0 additionally allows the production Attention instance to load this
 * PTX module into the already-certified MatVec context for resident QKV handoff.
 * The shared instance never owns or destroys the MatVec context/driver.
 */
public final class PhoenixCudaF32Primitives implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_residual_f32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<8>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_n]; mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1;
    @%p1 bra RES_DONE; mul.wide.u32 %rd4,%r5,4; add.u64 %rd5,%rd1,%rd4;
    add.u64 %rd6,%rd2,%rd4; add.u64 %rd7,%rd3,%rd4; ld.global.f32 %f1,[%rd5];
    ld.global.f32 %f2,[%rd6]; add.f32 %f1,%f1,%f2; st.global.f32 [%rd7],%f1;
RES_DONE: ret;
}

.visible .entry kai_silu_mul_f32(
    .param .u64 p_gate, .param .u64 p_up, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<8>; .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_gate]; ld.param.u64 %rd2,[p_up]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_n]; mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1;
    @%p1 bra SILU_DONE; mul.wide.u32 %rd4,%r5,4; add.u64 %rd5,%rd1,%rd4;
    add.u64 %rd6,%rd2,%rd4; add.u64 %rd7,%rd3,%rd4; ld.global.f32 %f1,[%rd5];
    ld.global.f32 %f2,[%rd6]; neg.f32 %f3,%f1; mul.f32 %f3,%f3,0f3FB8AA3B;
    ex2.approx.f32 %f4,%f3; add.f32 %f5,%f4,0f3F800000; rcp.approx.f32 %f6,%f5;
    mul.f32 %f7,%f1,%f6; mul.f32 %f8,%f7,%f2; st.global.f32 [%rd7],%f8;
SILU_DONE: ret;
}

.visible .entry kai_rope_pairs_f32(
    .param .u64 p_x, .param .u64 p_cos, .param .u64 p_sin,
    .param .u64 p_out, .param .u32 p_pairs)
{
    .reg .pred %p<2>; .reg .b32 %r<8>; .reg .b64 %rd<14>; .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_cos]; ld.param.u64 %rd3,[p_sin];
    ld.param.u64 %rd4,[p_out]; ld.param.u32 %r1,[p_pairs]; mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.s32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p1,%r5,%r1; @%p1 bra ROPE_DONE; shl.b32 %r6,%r5,1;
    mul.wide.u32 %rd5,%r6,4; add.u64 %rd6,%rd1,%rd5; add.u64 %rd7,%rd4,%rd5;
    mul.wide.u32 %rd8,%r5,4; add.u64 %rd9,%rd2,%rd8; add.u64 %rd10,%rd3,%rd8;
    ld.global.f32 %f1,[%rd6]; ld.global.f32 %f2,[%rd6+4]; ld.global.f32 %f3,[%rd9];
    ld.global.f32 %f4,[%rd10]; mul.f32 %f5,%f1,%f3; mul.f32 %f6,%f2,%f4;
    sub.f32 %f7,%f5,%f6; mul.f32 %f5,%f1,%f4; mul.f32 %f6,%f2,%f3;
    add.f32 %f8,%f5,%f6; st.global.f32 [%rd7],%f7; st.global.f32 [%rd7+4],%f8;
ROPE_DONE: ret;
}

.shared .align 4 .b8 rms_shared[1024];
.visible .entry kai_rmsnorm_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_out,
    .param .u32 p_n, .param .f32 p_eps)
{
    .reg .pred %p<5>; .reg .b32 %r<10>; .reg .b64 %rd<12>; .reg .f32 %f<12>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_n]; ld.param.f32 %f9,[p_eps]; mov.u32 %r2,%tid.x;
    mov.u32 %r3,%ntid.x; mov.u64 %rd4,rms_shared; mov.f32 %f1,0f00000000;
    mov.u32 %r4,%r2;
RMS_SUM_LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra RMS_SUM_DONE;
    mul.wide.u32 %rd5,%r4,4; add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6];
    fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r4,%r4,%r3; bra RMS_SUM_LOOP;
RMS_SUM_DONE: mul.wide.u32 %rd5,%r2,4; add.u64 %rd6,%rd4,%rd5; st.shared.f32 [%rd6],%f1;
    bar.sync 0; mov.u32 %r5,128;
RMS_REDUCE: setp.eq.u32 %p2,%r5,0; @%p2 bra RMS_REDUCED; setp.ge.u32 %p3,%r2,%r5;
    @%p3 bra RMS_REDUCE_SKIP; add.u32 %r6,%r2,%r5; mul.wide.u32 %rd7,%r6,4;
    add.u64 %rd8,%rd4,%rd7; ld.shared.f32 %f3,[%rd6]; ld.shared.f32 %f4,[%rd8];
    add.f32 %f3,%f3,%f4; st.shared.f32 [%rd6],%f3;
RMS_REDUCE_SKIP: bar.sync 0; shr.u32 %r5,%r5,1; bra RMS_REDUCE;
RMS_REDUCED: setp.ne.u32 %p4,%r2,0; @%p4 bra RMS_INV_READY;
    ld.shared.f32 %f5,[%rd4]; cvt.rn.f32.u32 %f6,%r1; div.rn.f32 %f5,%f5,%f6;
    add.f32 %f5,%f5,%f9; rsqrt.approx.f32 %f7,%f5; st.shared.f32 [%rd4],%f7;
RMS_INV_READY: bar.sync 0; ld.shared.f32 %f7,[%rd4]; mov.u32 %r4,%r2;
RMS_WRITE: setp.ge.u32 %p1,%r4,%r1; @%p1 bra RMS_DONE;
    mul.wide.u32 %rd5,%r4,4; add.u64 %rd6,%rd1,%rd5; add.u64 %rd9,%rd2,%rd5;
    add.u64 %rd10,%rd3,%rd5; ld.global.f32 %f2,[%rd6]; ld.global.f32 %f8,[%rd9];
    mul.f32 %f10,%f2,%f7; mul.f32 %f10,%f10,%f8; st.global.f32 [%rd10],%f10;
    add.u32 %r4,%r4,%r3; bra RMS_WRITE;
RMS_DONE: ret;
}

.shared .align 4 .b8 softmax_shared[1024];
.visible .entry kai_softmax_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<5>; .reg .b32 %r<10>; .reg .b64 %rd<10>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%tid.x; mov.u32 %r3,%ntid.x; mov.u64 %rd3,softmax_shared;
    mov.f32 %f1,0fFF7FFFFF; mov.u32 %r4,%r2;
SM_MAX_LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra SM_MAX_DONE; mul.wide.u32 %rd4,%r4,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; max.f32 %f1,%f1,%f2;
    add.u32 %r4,%r4,%r3; bra SM_MAX_LOOP;
SM_MAX_DONE: mul.wide.u32 %rd4,%r2,4; add.u64 %rd5,%rd3,%rd4; st.shared.f32 [%rd5],%f1;
    bar.sync 0; mov.u32 %r5,128;
SM_MAX_REDUCE: setp.eq.u32 %p2,%r5,0; @%p2 bra SM_MAX_READY; setp.ge.u32 %p3,%r2,%r5;
    @%p3 bra SM_MAX_SKIP; add.u32 %r6,%r2,%r5; mul.wide.u32 %rd6,%r6,4; add.u64 %rd7,%rd3,%rd6;
    ld.shared.f32 %f3,[%rd5]; ld.shared.f32 %f4,[%rd7]; max.f32 %f3,%f3,%f4; st.shared.f32 [%rd5],%f3;
SM_MAX_SKIP: bar.sync 0; shr.u32 %r5,%r5,1; bra SM_MAX_REDUCE;
SM_MAX_READY: ld.shared.f32 %f5,[%rd3]; mov.f32 %f6,0f00000000; mov.u32 %r4,%r2;
SM_EXP_LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra SM_EXP_DONE; mul.wide.u32 %rd4,%r4,4;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd4; ld.global.f32 %f2,[%rd6];
    sub.f32 %f7,%f2,%f5; mul.f32 %f7,%f7,0f3FB8AA3B; ex2.approx.f32 %f8,%f7;
    st.global.f32 [%rd7],%f8; add.f32 %f6,%f6,%f8; add.u32 %r4,%r4,%r3; bra SM_EXP_LOOP;
SM_EXP_DONE: st.shared.f32 [%rd5],%f6; bar.sync 0; mov.u32 %r5,128;
SM_SUM_REDUCE: setp.eq.u32 %p2,%r5,0; @%p2 bra SM_SUM_READY; setp.ge.u32 %p3,%r2,%r5;
    @%p3 bra SM_SUM_SKIP; add.u32 %r6,%r2,%r5; mul.wide.u32 %rd6,%r6,4; add.u64 %rd7,%rd3,%rd6;
    ld.shared.f32 %f9,[%rd5]; ld.shared.f32 %f10,[%rd7]; add.f32 %f9,%f9,%f10; st.shared.f32 [%rd5],%f9;
SM_SUM_SKIP: bar.sync 0; shr.u32 %r5,%r5,1; bra SM_SUM_REDUCE;
SM_SUM_READY: ld.shared.f32 %f11,[%rd3]; rcp.approx.f32 %f12,%f11; mov.u32 %r4,%r2;
SM_NORM_LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra SM_DONE; mul.wide.u32 %rd4,%r4,4;
    add.u64 %rd7,%rd2,%rd4; ld.global.f32 %f8,[%rd7]; mul.f32 %f8,%f8,%f12;
    st.global.f32 [%rd7],%f8; add.u32 %r4,%r4,%r3; bra SM_NORM_LOOP;
SM_DONE: ret;
}

.shared .align 4 .b8 dot_shared[1024];
.visible .entry kai_dot_f32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<4>; .reg .b32 %r<9>; .reg .b64 %rd<10>; .reg .f32 %f<8>;
    ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_n]; mov.u32 %r2,%tid.x; mov.u32 %r3,%ntid.x; mov.u64 %rd4,dot_shared;
    mov.f32 %f1,0f00000000; mov.u32 %r4,%r2;
DOT_LOOP: setp.ge.u32 %p1,%r4,%r1; @%p1 bra DOT_LOCAL_DONE; mul.wide.u32 %rd5,%r4,4;
    add.u64 %rd6,%rd1,%rd5; add.u64 %rd7,%rd2,%rd5; ld.global.f32 %f2,[%rd6];
    ld.global.f32 %f3,[%rd7]; fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r4,%r4,%r3; bra DOT_LOOP;
DOT_LOCAL_DONE: mul.wide.u32 %rd5,%r2,4; add.u64 %rd6,%rd4,%rd5; st.shared.f32 [%rd6],%f1;
    bar.sync 0; mov.u32 %r5,128;
DOT_REDUCE: setp.eq.u32 %p2,%r5,0; @%p2 bra DOT_REDUCED; setp.ge.u32 %p3,%r2,%r5;
    @%p3 bra DOT_SKIP; add.u32 %r6,%r2,%r5; mul.wide.u32 %rd7,%r6,4; add.u64 %rd8,%rd4,%rd7;
    ld.shared.f32 %f4,[%rd6]; ld.shared.f32 %f5,[%rd8]; add.f32 %f4,%f4,%f5; st.shared.f32 [%rd6],%f4;
DOT_SKIP: bar.sync 0; shr.u32 %r5,%r5,1; bra DOT_REDUCE;
DOT_REDUCED: setp.ne.u32 %p3,%r2,0; @%p3 bra DOT_DONE; ld.shared.f32 %f6,[%rd4]; st.global.f32 [%rd3],%f6;
DOT_DONE: ret;
}


.visible .entry kai_attention_qk_batch_f32(
    .param .u64 p_query, .param .u64 p_keys, .param .u64 p_out,
    .param .u32 p_tokens, .param .u32 p_dim, .param .f32 p_scale)
{
    .reg .pred %p<3>; .reg .b32 %r<12>; .reg .b64 %rd<14>; .reg .f32 %f<6>;
    ld.param.u64 %rd1,[p_query]; ld.param.u64 %rd2,[p_keys]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_dim]; ld.param.f32 %f4,[p_scale];
    mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x;
    mad.lo.s32 %r6,%r3,%r4,%r5; setp.ge.u32 %p1,%r6,%r1; @%p1 bra AQK_DONE;
    mov.f32 %f1,0f00000000; mov.u32 %r7,0;
AQK_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra AQK_STORE;
    mul.wide.u32 %rd4,%r7,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5];
    mul.lo.u32 %r8,%r6,%r2; add.u32 %r8,%r8,%r7; mul.wide.u32 %rd6,%r8,4;
    add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f3,[%rd7]; fma.rn.f32 %f1,%f2,%f3,%f1;
    add.u32 %r7,%r7,1; bra AQK_LOOP;
AQK_STORE: mul.f32 %f1,%f1,%f4; mul.wide.u32 %rd8,%r6,4; add.u64 %rd9,%rd3,%rd8;
    st.global.f32 [%rd9],%f1;
AQK_DONE: ret;
}

.visible .entry kai_attention_v_f32(
    .param .u64 p_prob, .param .u64 p_values, .param .u64 p_out,
    .param .u32 p_tokens, .param .u32 p_dim)
{
    .reg .pred %p<3>; .reg .b32 %r<10>; .reg .b64 %rd<14>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_prob]; ld.param.u64 %rd2,[p_values]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_dim]; mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.s32 %r6,%r3,%r4,%r5;
    setp.ge.u32 %p1,%r6,%r2; @%p1 bra AV_DONE; mov.f32 %f1,0f00000000; mov.u32 %r7,0;
AV_LOOP: setp.ge.u32 %p2,%r7,%r1; @%p2 bra AV_STORE; mul.wide.u32 %rd4,%r7,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; mul.lo.u32 %r8,%r7,%r2;
    add.u32 %r8,%r8,%r6; mul.wide.u32 %rd6,%r8,4; add.u64 %rd7,%rd2,%rd6;
    ld.global.f32 %f3,[%rd7]; fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r7,%r7,1; bra AV_LOOP;
AV_STORE: mul.wide.u32 %rd8,%r6,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
AV_DONE: ret;
}


.visible .entry kai_rope_heads_f32(
    .param .u64 p_x, .param .u64 p_cos, .param .u64 p_sin,
    .param .u32 p_heads, .param .u32 p_head_dim, .param .u32 p_rope_dims, .param .u32 p_neox)
{
    .reg .pred %p<5>; .reg .b32 %r<20>; .reg .b64 %rd<16>; .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_cos]; ld.param.u64 %rd3,[p_sin];
    ld.param.u32 %r1,[p_heads]; ld.param.u32 %r2,[p_head_dim]; ld.param.u32 %r3,[p_rope_dims]; ld.param.u32 %r4,[p_neox];
    shr.u32 %r5,%r3,1; mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x;
    mad.lo.s32 %r9,%r6,%r7,%r8; mul.lo.u32 %r10,%r1,%r5; setp.ge.u32 %p1,%r9,%r10; @%p1 bra RH_DONE;
    div.u32 %r11,%r9,%r5; rem.u32 %r12,%r9,%r5; mul.lo.u32 %r13,%r11,%r2;
    setp.ne.u32 %p2,%r4,0; @%p2 bra RH_NEOX;
    shl.b32 %r14,%r12,1; add.u32 %r15,%r13,%r14; add.u32 %r16,%r15,1; bra RH_INDEX;
RH_NEOX:
    add.u32 %r15,%r13,%r12; add.u32 %r16,%r15,%r5;
RH_INDEX:
    mul.wide.u32 %rd4,%r15,4; mul.wide.u32 %rd5,%r16,4; add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd1,%rd5;
    mul.wide.u32 %rd8,%r12,4; add.u64 %rd9,%rd2,%rd8; add.u64 %rd10,%rd3,%rd8;
    ld.global.f32 %f1,[%rd6]; ld.global.f32 %f2,[%rd7]; ld.global.f32 %f3,[%rd9]; ld.global.f32 %f4,[%rd10];
    mul.f32 %f5,%f1,%f3; mul.f32 %f6,%f2,%f4; sub.f32 %f7,%f5,%f6;
    mul.f32 %f5,%f1,%f4; mul.f32 %f6,%f2,%f3; add.f32 %f8,%f5,%f6;
    st.global.f32 [%rd6],%f7; st.global.f32 [%rd7],%f8;
RH_DONE: ret;
}

.visible .entry kai_kv_append_headmajor_f32(
    .param .u64 p_k, .param .u64 p_v, .param .u64 p_kcache, .param .u64 p_vcache,
    .param .u32 p_position, .param .u32 p_capacity, .param .u32 p_kv_heads, .param .u32 p_dim)
{
    .reg .pred %p<2>; .reg .b32 %r<18>; .reg .b64 %rd<14>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_k]; ld.param.u64 %rd2,[p_v]; ld.param.u64 %rd3,[p_kcache]; ld.param.u64 %rd4,[p_vcache];
    ld.param.u32 %r1,[p_position]; ld.param.u32 %r2,[p_capacity]; ld.param.u32 %r3,[p_kv_heads]; ld.param.u32 %r4,[p_dim];
    mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.s32 %r8,%r5,%r6,%r7;
    mul.lo.u32 %r9,%r3,%r4; setp.ge.u32 %p1,%r8,%r9; @%p1 bra KVA_DONE;
    div.u32 %r10,%r8,%r4; rem.u32 %r11,%r8,%r4; mul.lo.u32 %r12,%r10,%r2; add.u32 %r12,%r12,%r1;
    mul.lo.u32 %r12,%r12,%r4; add.u32 %r12,%r12,%r11;
    mul.wide.u32 %rd5,%r8,4; mul.wide.u32 %rd6,%r12,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd2,%rd5;
    add.u64 %rd9,%rd3,%rd6; add.u64 %rd10,%rd4,%rd6; ld.global.f32 %f1,[%rd7]; ld.global.f32 %f2,[%rd8];
    st.global.f32 [%rd9],%f1; st.global.f32 [%rd10],%f2;
KVA_DONE: ret;
}

.visible .entry kai_attention_qk_gqa_f32(
    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_scores,
    .param .u32 p_tokens, .param .u32 p_capacity, .param .u32 p_qheads,
    .param .u32 p_kvheads, .param .u32 p_dim, .param .f32 p_scale)
{
    .reg .pred %p<3>; .reg .b32 %r<24>; .reg .b64 %rd<16>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_q]; ld.param.u64 %rd2,[p_kcache]; ld.param.u64 %rd3,[p_scores];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_capacity]; ld.param.u32 %r3,[p_qheads]; ld.param.u32 %r4,[p_kvheads];
    ld.param.u32 %r5,[p_dim]; ld.param.f32 %f4,[p_scale]; mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x;
    mad.lo.s32 %r9,%r6,%r7,%r8; mul.lo.u32 %r10,%r3,%r1; setp.ge.u32 %p1,%r9,%r10; @%p1 bra GQK_DONE;
    div.u32 %r11,%r9,%r1; rem.u32 %r12,%r9,%r1; div.u32 %r13,%r3,%r4; div.u32 %r14,%r11,%r13;
    mul.lo.u32 %r15,%r11,%r5; mul.lo.u32 %r16,%r14,%r2; add.u32 %r16,%r16,%r12; mul.lo.u32 %r16,%r16,%r5;
    mov.f32 %f1,0f00000000; mov.u32 %r17,0;
GQK_LOOP: setp.ge.u32 %p2,%r17,%r5; @%p2 bra GQK_STORE;
    add.u32 %r18,%r15,%r17; add.u32 %r19,%r16,%r17; mul.wide.u32 %rd4,%r18,4; mul.wide.u32 %rd5,%r19,4;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; ld.global.f32 %f2,[%rd6]; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r17,%r17,1; bra GQK_LOOP;
GQK_STORE: mul.f32 %f1,%f1,%f4; mul.wide.u32 %rd8,%r9,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GQK_DONE: ret;
}

.shared .align 4 .b8 softmax_rows_shared[1024];
.visible .entry kai_softmax_rows_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .b64 %rd<14>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mov.u32 %r3,%ctaid.x; setp.ge.u32 %p1,%r3,%r1; @%p1 bra SMR_DONE; mov.u32 %r4,%tid.x; mov.u32 %r5,%ntid.x;
    mov.u64 %rd3,softmax_rows_shared; mul.lo.u32 %r6,%r3,%r2; mov.f32 %f1,0fFF7FFFFF; mov.u32 %r7,%r4;
SMR_MAX_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra SMR_MAX_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; max.f32 %f1,%f1,%f2; add.u32 %r7,%r7,%r5; bra SMR_MAX_LOOP;
SMR_MAX_DONE: mul.wide.u32 %rd6,%r4,4; add.u64 %rd7,%rd3,%rd6; st.shared.f32 [%rd7],%f1; bar.sync 0; mov.u32 %r9,128;
SMR_MAX_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra SMR_MAX_READY; setp.ge.u32 %p4,%r4,%r9; @%p4 bra SMR_MAX_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f3,[%rd7]; ld.shared.f32 %f4,[%rd9];
    max.f32 %f3,%f3,%f4; st.shared.f32 [%rd7],%f3;
SMR_MAX_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra SMR_MAX_REDUCE;
SMR_MAX_READY: ld.shared.f32 %f5,[%rd3]; mov.f32 %f6,0f00000000; mov.u32 %r7,%r4;
SMR_EXP_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra SMR_EXP_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd1,%rd4; add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f2,[%rd5]; sub.f32 %f7,%f2,%f5;
    mul.f32 %f7,%f7,0f3FB8AA3B; ex2.approx.f32 %f8,%f7; st.global.f32 [%rd10],%f8; add.f32 %f6,%f6,%f8;
    add.u32 %r7,%r7,%r5; bra SMR_EXP_LOOP;
SMR_EXP_DONE: st.shared.f32 [%rd7],%f6; bar.sync 0; mov.u32 %r9,128;
SMR_SUM_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra SMR_SUM_READY; setp.ge.u32 %p4,%r4,%r9; @%p4 bra SMR_SUM_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f9,[%rd7]; ld.shared.f32 %f10,[%rd9];
    add.f32 %f9,%f9,%f10; st.shared.f32 [%rd7],%f9;
SMR_SUM_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra SMR_SUM_REDUCE;
SMR_SUM_READY: ld.shared.f32 %f11,[%rd3]; rcp.approx.f32 %f12,%f11; mov.u32 %r7,%r4;
SMR_NORM_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra SMR_DONE; add.u32 %r8,%r6,%r7; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f8,[%rd10]; mul.f32 %f8,%f8,%f12; st.global.f32 [%rd10],%f8;
    add.u32 %r7,%r7,%r5; bra SMR_NORM_LOOP;
SMR_DONE: ret;
}

.visible .entry kai_attention_v_gqa_f32(
    .param .u64 p_prob, .param .u64 p_vcache, .param .u64 p_out,
    .param .u32 p_tokens, .param .u32 p_capacity, .param .u32 p_qheads,
    .param .u32 p_kvheads, .param .u32 p_dim)
{
    .reg .pred %p<3>; .reg .b32 %r<24>; .reg .b64 %rd<16>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_prob]; ld.param.u64 %rd2,[p_vcache]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_capacity]; ld.param.u32 %r3,[p_qheads]; ld.param.u32 %r4,[p_kvheads]; ld.param.u32 %r5,[p_dim];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x; mad.lo.s32 %r9,%r6,%r7,%r8;
    mul.lo.u32 %r10,%r3,%r5; setp.ge.u32 %p1,%r9,%r10; @%p1 bra GAV_DONE;
    div.u32 %r11,%r9,%r5; rem.u32 %r12,%r9,%r5; div.u32 %r13,%r3,%r4; div.u32 %r14,%r11,%r13;
    mul.lo.u32 %r15,%r11,%r1; mul.lo.u32 %r16,%r14,%r2; mul.lo.u32 %r16,%r16,%r5; add.u32 %r16,%r16,%r12;
    mov.f32 %f1,0f00000000; mov.u32 %r17,0;
GAV_LOOP: setp.ge.u32 %p2,%r17,%r1; @%p2 bra GAV_STORE; add.u32 %r18,%r15,%r17; mul.wide.u32 %rd4,%r18,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; mul.lo.u32 %r19,%r17,%r5; add.u32 %r19,%r16,%r19;
    mul.wide.u32 %rd6,%r19,4; add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f3,[%rd7]; fma.rn.f32 %f1,%f2,%f3,%f1;
    add.u32 %r17,%r17,1; bra GAV_LOOP;
GAV_STORE: mul.wide.u32 %rd8,%r9,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GAV_DONE: ret;
}



// V6.32.0 row-batched RMSNorm: one CUDA block per row, shared reduction per row.
.visible .entry kai_rmsnorm_rows_f32(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_out,
    .param .u32 p_rows, .param .u32 p_cols, .param .f32 p_eps)
{
    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .b64 %rd<16>; .reg .f32 %f<12>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols]; ld.param.f32 %f9,[p_eps];
    mov.u32 %r3,%ctaid.x; setp.ge.u32 %p1,%r3,%r1; @%p1 bra RMSR_DONE;
    mov.u32 %r4,%tid.x; mov.u32 %r5,%ntid.x; mov.u64 %rd4,rms_shared;
    mul.lo.u32 %r6,%r3,%r2; mov.f32 %f1,0f00000000; mov.u32 %r7,%r4;
RMSR_SUM_LOOP: setp.ge.u32 %p2,%r7,%r2; @%p2 bra RMSR_SUM_DONE;
    add.u32 %r8,%r6,%r7; mul.wide.u32 %rd5,%r8,4; add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6];
    fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r7,%r7,%r5; bra RMSR_SUM_LOOP;
RMSR_SUM_DONE: mul.wide.u32 %rd7,%r4,4; add.u64 %rd8,%rd4,%rd7; st.shared.f32 [%rd8],%f1;
    bar.sync 0; mov.u32 %r9,128;
RMSR_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra RMSR_REDUCED; setp.ge.u32 %p4,%r4,%r9; @%p4 bra RMSR_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd9,%r10,4; add.u64 %rd10,%rd4,%rd9;
    ld.shared.f32 %f3,[%rd8]; ld.shared.f32 %f4,[%rd10]; add.f32 %f3,%f3,%f4; st.shared.f32 [%rd8],%f3;
RMSR_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra RMSR_REDUCE;
RMSR_REDUCED: setp.ne.u32 %p5,%r4,0; @%p5 bra RMSR_INV_READY;
    ld.shared.f32 %f5,[%rd4]; cvt.rn.f32.u32 %f6,%r2; div.rn.f32 %f5,%f5,%f6;
    add.f32 %f5,%f5,%f9; rsqrt.approx.f32 %f7,%f5; st.shared.f32 [%rd4],%f7;
RMSR_INV_READY: bar.sync 0; ld.shared.f32 %f7,[%rd4]; mov.u32 %r7,%r4;
RMSR_WRITE: setp.ge.u32 %p2,%r7,%r2; @%p2 bra RMSR_DONE;
    add.u32 %r8,%r6,%r7; mul.wide.u32 %rd5,%r8,4; add.u64 %rd6,%rd1,%rd5; add.u64 %rd11,%rd3,%rd5;
    mul.wide.u32 %rd12,%r7,4; add.u64 %rd13,%rd2,%rd12;
    ld.global.f32 %f2,[%rd6]; ld.global.f32 %f8,[%rd13]; mul.f32 %f10,%f2,%f7; mul.f32 %f10,%f10,%f8;
    st.global.f32 [%rd11],%f10; add.u32 %r7,%r7,%r5; bra RMSR_WRITE;
RMSR_DONE: ret;
}

// V6.32.0 full-batch IM-RoPE. Trig layout is [batch][ropeDims/2].
.visible .entry kai_mrope_heads_batch_f32(
    .param .u64 p_x, .param .u64 p_cos, .param .u64 p_sin,
    .param .u32 p_batch, .param .u32 p_heads, .param .u32 p_head_dim,
    .param .u32 p_rope_dims, .param .u32 p_neox)
{
    .reg .pred %p<5>; .reg .b32 %r<28>; .reg .b64 %rd<18>; .reg .f32 %f<9>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_cos]; ld.param.u64 %rd3,[p_sin];
    ld.param.u32 %r1,[p_batch]; ld.param.u32 %r2,[p_heads]; ld.param.u32 %r3,[p_head_dim];
    ld.param.u32 %r4,[p_rope_dims]; ld.param.u32 %r5,[p_neox]; shr.u32 %r6,%r4,1;
    mov.u32 %r7,%ctaid.x; mov.u32 %r8,%ntid.x; mov.u32 %r9,%tid.x; mad.lo.s32 %r10,%r7,%r8,%r9;
    mul.lo.u32 %r11,%r1,%r2; mul.lo.u32 %r11,%r11,%r6; setp.ge.u32 %p1,%r10,%r11; @%p1 bra MRHB_DONE;
    div.u32 %r12,%r10,%r6; rem.u32 %r13,%r10,%r6; rem.u32 %r14,%r12,%r2; div.u32 %r15,%r12,%r2;
    mul.lo.u32 %r16,%r15,%r2; add.u32 %r16,%r16,%r14; mul.lo.u32 %r16,%r16,%r3;
    setp.ne.u32 %p2,%r5,0; @%p2 bra MRHB_NEOX; shl.b32 %r17,%r13,1; add.u32 %r18,%r16,%r17; add.u32 %r19,%r18,1; bra MRHB_INDEX;
MRHB_NEOX: add.u32 %r18,%r16,%r13; add.u32 %r19,%r18,%r6;
MRHB_INDEX: mul.lo.u32 %r20,%r15,%r6; add.u32 %r20,%r20,%r13;
    mul.wide.u32 %rd4,%r18,4; mul.wide.u32 %rd5,%r19,4; add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd1,%rd5;
    mul.wide.u32 %rd8,%r20,4; add.u64 %rd9,%rd2,%rd8; add.u64 %rd10,%rd3,%rd8;
    ld.global.f32 %f1,[%rd6]; ld.global.f32 %f2,[%rd7]; ld.global.f32 %f3,[%rd9]; ld.global.f32 %f4,[%rd10];
    mul.f32 %f5,%f1,%f3; mul.f32 %f6,%f2,%f4; sub.f32 %f7,%f5,%f6;
    mul.f32 %f5,%f1,%f4; mul.f32 %f6,%f2,%f3; add.f32 %f8,%f5,%f6;
    st.global.f32 [%rd6],%f7; st.global.f32 [%rd7],%f8;
MRHB_DONE: ret;
}

// V6.32.0 batch KV append for causal prefill. Source layout [batch][kvHead][dim],
// destination layout [kvHead][capacity][dim].
.visible .entry kai_kv_append_batch_headmajor_f32(
    .param .u64 p_k, .param .u64 p_v, .param .u64 p_kcache, .param .u64 p_vcache,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_kvheads, .param .u32 p_dim)
{
    .reg .pred %p<2>; .reg .b32 %r<24>; .reg .b64 %rd<14>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_k]; ld.param.u64 %rd2,[p_v]; ld.param.u64 %rd3,[p_kcache]; ld.param.u64 %rd4,[p_vcache];
    ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch]; ld.param.u32 %r3,[p_capacity];
    ld.param.u32 %r4,[p_kvheads]; ld.param.u32 %r5,[p_dim]; mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x;
    mad.lo.s32 %r9,%r6,%r7,%r8; mul.lo.u32 %r10,%r4,%r5; mul.lo.u32 %r11,%r2,%r10;
    setp.ge.u32 %p1,%r9,%r11; @%p1 bra KVAB_DONE;
    div.u32 %r12,%r9,%r10; rem.u32 %r13,%r9,%r10; div.u32 %r14,%r13,%r5; rem.u32 %r15,%r13,%r5;
    add.u32 %r16,%r1,%r12; mul.lo.u32 %r17,%r14,%r3; add.u32 %r17,%r17,%r16; mul.lo.u32 %r17,%r17,%r5; add.u32 %r17,%r17,%r15;
    mul.wide.u32 %rd5,%r9,4; mul.wide.u32 %rd6,%r17,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd2,%rd5;
    add.u64 %rd9,%rd3,%rd6; add.u64 %rd10,%rd4,%rd6; ld.global.f32 %f1,[%rd7]; ld.global.f32 %f2,[%rd8];
    st.global.f32 [%rd9],%f1; st.global.f32 [%rd10],%f2;
KVAB_DONE: ret;
}

// V6.32.0 true prefill QK grid: grid spans query-token x q-head x key-position.
.visible .entry kai_attention_qk_gqa_prefill_f32(
    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_scores,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim, .param .f32 p_scale)
{
    .reg .pred %p<4>; .reg .b32 %r<28>; .reg .b64 %rd<18>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_q]; ld.param.u64 %rd2,[p_kcache]; ld.param.u64 %rd3,[p_scores];
    ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch]; ld.param.u32 %r3,[p_capacity];
    ld.param.u32 %r4,[p_qheads]; ld.param.u32 %r5,[p_kvheads]; ld.param.u32 %r6,[p_dim]; ld.param.f32 %f4,[p_scale];
    mov.u32 %r7,%ctaid.x; mov.u32 %r8,%ntid.x; mov.u32 %r9,%tid.x; mad.lo.s32 %r10,%r7,%r8,%r9;
    mul.lo.u32 %r11,%r4,%r3; mul.lo.u32 %r12,%r2,%r11; setp.ge.u32 %p1,%r10,%r12; @%p1 bra GQPB_DONE;
    div.u32 %r13,%r10,%r11; rem.u32 %r14,%r10,%r11; div.u32 %r15,%r14,%r3; rem.u32 %r16,%r14,%r3;
    add.u32 %r17,%r1,%r13; setp.gt.u32 %p2,%r16,%r17; @%p2 bra GQPB_DONE;
    div.u32 %r18,%r4,%r5; div.u32 %r19,%r15,%r18;
    mul.lo.u32 %r20,%r13,%r4; add.u32 %r20,%r20,%r15; mul.lo.u32 %r20,%r20,%r6;
    mul.lo.u32 %r21,%r19,%r3; add.u32 %r21,%r21,%r16; mul.lo.u32 %r21,%r21,%r6;
    mov.f32 %f1,0f00000000; mov.u32 %r22,0;
GQPB_LOOP: setp.ge.u32 %p3,%r22,%r6; @%p3 bra GQPB_STORE;
    add.u32 %r23,%r20,%r22; add.u32 %r24,%r21,%r22; mul.wide.u32 %rd4,%r23,4; mul.wide.u32 %rd5,%r24,4;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; ld.global.f32 %f2,[%rd6]; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r22,%r22,1; bra GQPB_LOOP;
GQPB_STORE: mul.f32 %f1,%f1,%f4; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GQPB_DONE: ret;
}

// V6.32.0 row-softmax with causal row length start+queryToken+1.
.visible .entry kai_softmax_rows_causal_f32(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_start, .param .u32 p_batch,
    .param .u32 p_qheads, .param .u32 p_capacity)
{
    .reg .pred %p<7>; .reg .b32 %r<20>; .reg .b64 %rd<16>; .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_out]; ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch];
    ld.param.u32 %r3,[p_qheads]; ld.param.u32 %r4,[p_capacity]; mov.u32 %r5,%ctaid.x; mul.lo.u32 %r6,%r2,%r3;
    setp.ge.u32 %p1,%r5,%r6; @%p1 bra SMRC_DONE; div.u32 %r7,%r5,%r3; add.u32 %r8,%r1,%r7; add.u32 %r8,%r8,1;
    mov.u32 %r9,%tid.x; mov.u32 %r10,%ntid.x; mov.u64 %rd3,softmax_rows_shared; mul.lo.u32 %r11,%r5,%r4;
    mov.f32 %f1,0fFF7FFFFF; mov.u32 %r12,%r9;
SMRC_MAX_LOOP: setp.ge.u32 %p2,%r12,%r8; @%p2 bra SMRC_MAX_DONE; add.u32 %r13,%r11,%r12; mul.wide.u32 %rd4,%r13,4;
    add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; max.f32 %f1,%f1,%f2; add.u32 %r12,%r12,%r10; bra SMRC_MAX_LOOP;
SMRC_MAX_DONE: mul.wide.u32 %rd6,%r9,4; add.u64 %rd7,%rd3,%rd6; st.shared.f32 [%rd7],%f1; bar.sync 0; mov.u32 %r14,128;
SMRC_MAX_REDUCE: setp.eq.u32 %p3,%r14,0; @%p3 bra SMRC_MAX_READY; setp.ge.u32 %p4,%r9,%r14; @%p4 bra SMRC_MAX_SKIP;
    add.u32 %r15,%r9,%r14; mul.wide.u32 %rd8,%r15,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f3,[%rd7]; ld.shared.f32 %f4,[%rd9]; max.f32 %f3,%f3,%f4; st.shared.f32 [%rd7],%f3;
SMRC_MAX_SKIP: bar.sync 0; shr.u32 %r14,%r14,1; bra SMRC_MAX_REDUCE;
SMRC_MAX_READY: ld.shared.f32 %f5,[%rd3]; mov.f32 %f6,0f00000000; mov.u32 %r12,%r9;
SMRC_EXP_LOOP: setp.ge.u32 %p2,%r12,%r8; @%p2 bra SMRC_EXP_DONE; add.u32 %r13,%r11,%r12; mul.wide.u32 %rd4,%r13,4;
    add.u64 %rd5,%rd1,%rd4; add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f2,[%rd5]; sub.f32 %f7,%f2,%f5;
    mul.f32 %f7,%f7,0f3FB8AA3B; ex2.approx.f32 %f8,%f7; st.global.f32 [%rd10],%f8; add.f32 %f6,%f6,%f8; add.u32 %r12,%r12,%r10; bra SMRC_EXP_LOOP;
SMRC_EXP_DONE: st.shared.f32 [%rd7],%f6; bar.sync 0; mov.u32 %r14,128;
SMRC_SUM_REDUCE: setp.eq.u32 %p3,%r14,0; @%p3 bra SMRC_SUM_READY; setp.ge.u32 %p4,%r9,%r14; @%p4 bra SMRC_SUM_SKIP;
    add.u32 %r15,%r9,%r14; mul.wide.u32 %rd8,%r15,4; add.u64 %rd9,%rd3,%rd8; ld.shared.f32 %f9,[%rd7]; ld.shared.f32 %f10,[%rd9]; add.f32 %f9,%f9,%f10; st.shared.f32 [%rd7],%f9;
SMRC_SUM_SKIP: bar.sync 0; shr.u32 %r14,%r14,1; bra SMRC_SUM_REDUCE;
SMRC_SUM_READY: ld.shared.f32 %f11,[%rd3]; rcp.approx.f32 %f12,%f11; mov.u32 %r12,%r9;
SMRC_NORM_LOOP: setp.ge.u32 %p2,%r12,%r8; @%p2 bra SMRC_DONE; add.u32 %r13,%r11,%r12; mul.wide.u32 %rd4,%r13,4;
    add.u64 %rd10,%rd2,%rd4; ld.global.f32 %f8,[%rd10]; mul.f32 %f8,%f8,%f12; st.global.f32 [%rd10],%f8; add.u32 %r12,%r12,%r10; bra SMRC_NORM_LOOP;
SMRC_DONE: ret;
}

// V6.32.0 true prefill P*V grid: grid spans query-token x q-head x dim.
.visible .entry kai_attention_v_gqa_prefill_f32(
    .param .u64 p_prob, .param .u64 p_vcache, .param .u64 p_out,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim)
{
    .reg .pred %p<3>; .reg .b32 %r<28>; .reg .b64 %rd<18>; .reg .f32 %f<4>;
    ld.param.u64 %rd1,[p_prob]; ld.param.u64 %rd2,[p_vcache]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch]; ld.param.u32 %r3,[p_capacity]; ld.param.u32 %r4,[p_qheads];
    ld.param.u32 %r5,[p_kvheads]; ld.param.u32 %r6,[p_dim]; mov.u32 %r7,%ctaid.x; mov.u32 %r8,%ntid.x; mov.u32 %r9,%tid.x;
    mad.lo.s32 %r10,%r7,%r8,%r9; mul.lo.u32 %r11,%r4,%r6; mul.lo.u32 %r12,%r2,%r11; setp.ge.u32 %p1,%r10,%r12; @%p1 bra GAVB_DONE;
    div.u32 %r13,%r10,%r11; rem.u32 %r14,%r10,%r11; div.u32 %r15,%r14,%r6; rem.u32 %r16,%r14,%r6;
    div.u32 %r17,%r4,%r5; div.u32 %r18,%r15,%r17; add.u32 %r19,%r1,%r13; add.u32 %r19,%r19,1;
    mul.lo.u32 %r20,%r13,%r4; add.u32 %r20,%r20,%r15; mul.lo.u32 %r20,%r20,%r3;
    mul.lo.u32 %r21,%r18,%r3; mul.lo.u32 %r21,%r21,%r6; add.u32 %r21,%r21,%r16;
    mov.f32 %f1,0f00000000; mov.u32 %r22,0;
GAVB_LOOP: setp.ge.u32 %p2,%r22,%r19; @%p2 bra GAVB_STORE; add.u32 %r23,%r20,%r22; mul.wide.u32 %rd4,%r23,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5];
    mul.lo.u32 %r24,%r22,%r6; add.u32 %r24,%r21,%r24; mul.wide.u32 %rd6,%r24,4; add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r22,%r22,1; bra GAVB_LOOP;
GAVB_STORE: mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GAVB_DONE: ret;
}

.visible .entry kai_bias_inplace_f32(
    .param .u64 p_x, .param .u64 p_bias, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<6>; .reg .b64 %rd<8>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_bias]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
    mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra BIAS_DONE;
    mul.wide.u32 %rd3,%r5,4; add.u64 %rd4,%rd1,%rd3; add.u64 %rd5,%rd2,%rd3;
    ld.global.f32 %f1,[%rd4]; ld.global.f32 %f2,[%rd5]; add.f32 %f1,%f1,%f2; st.global.f32 [%rd4],%f1;
BIAS_DONE: ret;
}

.shared .align 4 .b8 head_rms_shared[1024];
.visible .entry kai_rmsnorm_heads_weighted_inplace_f32(
    .param .u64 p_x, .param .u64 p_weight, .param .u32 p_heads,
    .param .u32 p_dim, .param .f32 p_eps)
{
    .reg .pred %p<6>; .reg .b32 %r<14>; .reg .b64 %rd<14>; .reg .f32 %f<12>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_weight]; ld.param.u32 %r1,[p_heads];
    ld.param.u32 %r2,[p_dim]; ld.param.f32 %f8,[p_eps]; mov.u32 %r3,%ctaid.x;
    setp.ge.u32 %p1,%r3,%r1; @%p1 bra HRMS_DONE; mov.u32 %r4,%tid.x; mov.u32 %r5,%ntid.x;
    mov.u64 %rd3,head_rms_shared; mul.lo.u32 %r6,%r3,%r2; mov.f32 %f1,0f00000000; mov.u32 %r7,%r4;
HRMS_SUM: setp.ge.u32 %p2,%r7,%r2; @%p2 bra HRMS_SUM_DONE; add.u32 %r8,%r6,%r7;
    mul.wide.u32 %rd4,%r8,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5];
    fma.rn.f32 %f1,%f2,%f2,%f1; add.u32 %r7,%r7,%r5; bra HRMS_SUM;
HRMS_SUM_DONE: mul.wide.u32 %rd6,%r4,4; add.u64 %rd7,%rd3,%rd6; st.shared.f32 [%rd7],%f1;
    bar.sync 0; mov.u32 %r9,128;
HRMS_REDUCE: setp.eq.u32 %p3,%r9,0; @%p3 bra HRMS_READY; setp.ge.u32 %p4,%r4,%r9; @%p4 bra HRMS_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8;
    ld.shared.f32 %f3,[%rd7]; ld.shared.f32 %f4,[%rd9]; add.f32 %f3,%f3,%f4; st.shared.f32 [%rd7],%f3;
HRMS_SKIP: bar.sync 0; shr.u32 %r9,%r9,1; bra HRMS_REDUCE;
HRMS_READY: ld.shared.f32 %f5,[%rd3]; cvt.rn.f32.u32 %f6,%r2; div.rn.f32 %f5,%f5,%f6;
    add.f32 %f5,%f5,%f8; rsqrt.approx.f32 %f7,%f5; mov.u32 %r7,%r4;
HRMS_APPLY: setp.ge.u32 %p5,%r7,%r2; @%p5 bra HRMS_DONE; add.u32 %r8,%r6,%r7;
    mul.wide.u32 %rd4,%r8,4; add.u64 %rd5,%rd1,%rd4; mul.wide.u32 %rd10,%r7,4;
    add.u64 %rd11,%rd2,%rd10; ld.global.f32 %f2,[%rd5]; ld.global.f32 %f9,[%rd11];
    mul.f32 %f10,%f2,%f7; mul.f32 %f10,%f10,%f9; st.global.f32 [%rd5],%f10;
    add.u32 %r7,%r7,%r5; bra HRMS_APPLY;
HRMS_DONE: ret;
}

.shared .align 4 .b8 primitive_argmax_values[1024];
.shared .align 4 .b8 primitive_argmax_indices[1024];

// -------------------------------------------------------------------------
// V6.32.0 Qwen3-VL vision production candidates.
// CPU remains the numerical failover authority; these kernels are promoted
// only after full real-layer certification in KAI.
// -------------------------------------------------------------------------

.shared .align 4 .b8 vision_ln_shared[2048];
.visible .entry kai_layernorm_rows_f32(
    .param .u64 p_x, .param .u64 p_gamma, .param .u64 p_beta, .param .u64 p_out,
    .param .u32 p_rows, .param .u32 p_cols, .param .f32 p_eps)
{
    .reg .pred %p<8>; .reg .b32 %r<20>; .reg .b64 %rd<18>; .reg .f32 %f<18>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_gamma]; ld.param.u64 %rd3,[p_beta]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols]; ld.param.f32 %f10,[p_eps];
    mov.u32 %r3,%ctaid.x; setp.ge.u32 %p1,%r3,%r1; @%p1 bra VLN_DONE;
    mov.u32 %r4,%tid.x; mov.u32 %r5,%ntid.x; mov.u64 %rd5,vision_ln_shared;
    mul.lo.u32 %r6,%r3,%r2; mov.f32 %f1,0f00000000; mov.f32 %f2,0f00000000; mov.u32 %r7,%r4;
VLN_SUM:
    setp.ge.u32 %p2,%r7,%r2; @%p2 bra VLN_SUM_DONE;
    add.u32 %r8,%r6,%r7; mul.wide.u32 %rd6,%r8,4; add.u64 %rd7,%rd1,%rd6; ld.global.f32 %f3,[%rd7];
    add.f32 %f1,%f1,%f3; fma.rn.f32 %f2,%f3,%f3,%f2; add.u32 %r7,%r7,%r5; bra VLN_SUM;
VLN_SUM_DONE:
    mul.wide.u32 %rd8,%r4,4; add.u64 %rd9,%rd5,%rd8; st.shared.f32 [%rd9],%f1;
    add.u64 %rd10,%rd9,1024; st.shared.f32 [%rd10],%f2; bar.sync 0; mov.u32 %r9,128;
VLN_REDUCE:
    setp.eq.u32 %p3,%r9,0; @%p3 bra VLN_REDUCED; setp.ge.u32 %p4,%r4,%r9; @%p4 bra VLN_SKIP;
    add.u32 %r10,%r4,%r9; mul.wide.u32 %rd11,%r10,4; add.u64 %rd12,%rd5,%rd11; add.u64 %rd13,%rd12,1024;
    ld.shared.f32 %f4,[%rd9]; ld.shared.f32 %f5,[%rd12]; add.f32 %f4,%f4,%f5; st.shared.f32 [%rd9],%f4;
    ld.shared.f32 %f6,[%rd10]; ld.shared.f32 %f7,[%rd13]; add.f32 %f6,%f6,%f7; st.shared.f32 [%rd10],%f6;
VLN_SKIP:
    bar.sync 0; shr.u32 %r9,%r9,1; bra VLN_REDUCE;
VLN_REDUCED:
    setp.ne.u32 %p5,%r4,0; @%p5 bra VLN_STATS_READY;
    ld.shared.f32 %f4,[%rd5]; ld.shared.f32 %f6,[%rd5+1024]; cvt.rn.f32.u32 %f8,%r2;
    div.rn.f32 %f4,%f4,%f8; div.rn.f32 %f6,%f6,%f8; mul.f32 %f9,%f4,%f4; sub.f32 %f6,%f6,%f9;
    max.f32 %f6,%f6,0f00000000; add.f32 %f6,%f6,%f10; rsqrt.approx.f32 %f11,%f6;
    st.shared.f32 [%rd5],%f4; st.shared.f32 [%rd5+1024],%f11;
VLN_STATS_READY:
    bar.sync 0; ld.shared.f32 %f12,[%rd5]; ld.shared.f32 %f13,[%rd5+1024]; mov.u32 %r7,%r4;
VLN_WRITE:
    setp.ge.u32 %p6,%r7,%r2; @%p6 bra VLN_DONE;
    add.u32 %r8,%r6,%r7; mul.wide.u32 %rd6,%r8,4; add.u64 %rd7,%rd1,%rd6; add.u64 %rd14,%rd4,%rd6;
    mul.wide.u32 %rd15,%r7,4; add.u64 %rd16,%rd2,%rd15; add.u64 %rd17,%rd3,%rd15;
    ld.global.f32 %f3,[%rd7]; ld.global.f32 %f14,[%rd16]; ld.global.f32 %f15,[%rd17];
    sub.f32 %f16,%f3,%f12; mul.f32 %f16,%f16,%f13; fma.rn.f32 %f16,%f16,%f14,%f15;
    st.global.f32 [%rd14],%f16; add.u32 %r7,%r7,%r5; bra VLN_WRITE;
VLN_DONE: ret;
}

.visible .entry kai_gelu_inplace_f32(
    .param .u64 p_x, .param .u32 p_n)
{
    .reg .pred %p<2>; .reg .b32 %r<8>; .reg .b64 %rd<6>; .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_x]; ld.param.u32 %r1,[p_n]; mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
    mad.lo.s32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra VGELU_DONE;
    mul.wide.u32 %rd2,%r5,4; add.u64 %rd3,%rd1,%rd2; ld.global.f32 %f1,[%rd3];
    mul.f32 %f2,%f1,%f1; mul.f32 %f3,%f2,%f1; fma.rn.f32 %f4,%f3,0f3D372713,%f1;
    mul.f32 %f4,%f4,0f3F4C422A; max.f32 %f4,%f4,0fC1200000; min.f32 %f4,%f4,0f41200000;
    mul.f32 %f5,%f4,0f4038AA3B; ex2.approx.f32 %f6,%f5; sub.f32 %f7,%f6,0f3F800000;
    add.f32 %f8,%f6,0f3F800000; div.rn.f32 %f9,%f7,%f8; add.f32 %f10,%f9,0f3F800000;
    mul.f32 %f10,%f10,0f3F000000; mul.f32 %f11,%f1,%f10; st.global.f32 [%rd3],%f11;
VGELU_DONE: ret;
}

.visible .entry kai_bias_rows_inplace_f32(
    .param .u64 p_x, .param .u64 p_bias, .param .u32 p_rows, .param .u32 p_cols)
{
    .reg .pred %p<2>; .reg .b32 %r<10>; .reg .b64 %rd<8>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_bias]; ld.param.u32 %r1,[p_rows]; ld.param.u32 %r2,[p_cols];
    mul.lo.u32 %r3,%r1,%r2; mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x;
    mad.lo.s32 %r7,%r4,%r5,%r6; setp.ge.u32 %p1,%r7,%r3; @%p1 bra VBRS_DONE;
    rem.u32 %r8,%r7,%r2; mul.wide.u32 %rd3,%r7,4; mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4; ld.global.f32 %f1,[%rd5]; ld.global.f32 %f2,[%rd6];
    add.f32 %f1,%f1,%f2; st.global.f32 [%rd5],%f1;
VBRS_DONE: ret;
}

// In-place Qwen3-VL vision M-RoPE over fused [Q|K|V].
// freq has headDim/2 precomputed theta values. Q/K use NeoX half layout.
.visible .entry kai_vision_mrope_fused_qkv_f32(
    .param .u64 p_qkv, .param .u64 p_freq,
    .param .u32 p_hidden, .param .u32 p_heads,
    .param .u32 p_grid_w, .param .u32 p_grid_h, .param .u32 p_merge)
{
    .reg .pred %p<3>; .reg .b32 %r<40>; .reg .b64 %rd<20>; .reg .f32 %f<16>;
    ld.param.u64 %rd1,[p_qkv]; ld.param.u64 %rd2,[p_freq]; ld.param.u32 %r1,[p_hidden]; ld.param.u32 %r2,[p_heads];
    ld.param.u32 %r3,[p_grid_w]; ld.param.u32 %r4,[p_grid_h]; ld.param.u32 %r5,[p_merge];
    div.u32 %r6,%r1,%r2; shr.u32 %r7,%r6,1; mul.lo.u32 %r8,%r3,%r4;
    mul.lo.u32 %r9,%r2,%r7; mul.lo.u32 %r10,%r8,%r9;
    mov.u32 %r11,%ctaid.x; mov.u32 %r12,%ntid.x; mov.u32 %r13,%tid.x; mad.lo.s32 %r14,%r11,%r12,%r13;
    setp.ge.u32 %p1,%r14,%r10; @%p1 bra VMROPE_DONE;
    div.u32 %r15,%r14,%r9; rem.u32 %r16,%r14,%r9; div.u32 %r17,%r16,%r7; rem.u32 %r18,%r16,%r7;
    mul.lo.u32 %r19,%r5,%r5; div.u32 %r20,%r15,%r19; rem.u32 %r21,%r15,%r19; div.u32 %r22,%r3,%r5;
    div.u32 %r23,%r20,%r22; rem.u32 %r24,%r20,%r22; mul.lo.u32 %r23,%r23,%r5; mul.lo.u32 %r24,%r24,%r5;
    div.u32 %r25,%r21,%r5; rem.u32 %r26,%r21,%r5; add.u32 %r27,%r23,%r25; add.u32 %r28,%r24,%r26;
    shr.u32 %r29,%r7,1; setp.lt.u32 %p2,%r18,%r29; selp.u32 %r30,%r27,%r28,%p2;
    mul.wide.u32 %rd3,%r18,4; add.u64 %rd4,%rd2,%rd3; ld.global.f32 %f1,[%rd4]; cvt.rn.f32.u32 %f2,%r30;
    mul.f32 %f3,%f1,%f2; cos.approx.f32 %f4,%f3; sin.approx.f32 %f5,%f3;
    mul.lo.u32 %r31,%r1,3; mul.lo.u32 %r32,%r15,%r31; mul.lo.u32 %r33,%r17,%r6; add.u32 %r34,%r32,%r33;
    add.u32 %r35,%r34,%r18; add.u32 %r36,%r35,%r7;
    mul.wide.u32 %rd5,%r35,4; mul.wide.u32 %rd6,%r36,4; add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd1,%rd6;
    ld.global.f32 %f6,[%rd7]; ld.global.f32 %f7,[%rd8]; mul.f32 %f8,%f6,%f4; mul.f32 %f9,%f7,%f5;
    sub.f32 %f10,%f8,%f9; mul.f32 %f8,%f6,%f5; mul.f32 %f9,%f7,%f4; add.f32 %f11,%f8,%f9;
    st.global.f32 [%rd7],%f10; st.global.f32 [%rd8],%f11;
    add.u32 %r35,%r35,%r1; add.u32 %r36,%r36,%r1; mul.wide.u32 %rd9,%r35,4; mul.wide.u32 %rd10,%r36,4;
    add.u64 %rd11,%rd1,%rd9; add.u64 %rd12,%rd1,%rd10; ld.global.f32 %f6,[%rd11]; ld.global.f32 %f7,[%rd12];
    mul.f32 %f8,%f6,%f4; mul.f32 %f9,%f7,%f5; sub.f32 %f10,%f8,%f9;
    mul.f32 %f8,%f6,%f5; mul.f32 %f9,%f7,%f4; add.f32 %f11,%f8,%f9;
    st.global.f32 [%rd11],%f10; st.global.f32 [%rd12],%f11;
VMROPE_DONE: ret;
}

.visible .entry kai_vision_attention_qk_f32(
    .param .u64 p_qkv, .param .u64 p_scores,
    .param .u32 p_tokens, .param .u32 p_hidden, .param .u32 p_heads, .param .f32 p_scale)
{
    .reg .pred %p<3>; .reg .b32 %r<24>; .reg .b64 %rd<14>; .reg .f32 %f<6>;
    ld.param.u64 %rd1,[p_qkv]; ld.param.u64 %rd2,[p_scores]; ld.param.u32 %r1,[p_tokens];
    ld.param.u32 %r2,[p_hidden]; ld.param.u32 %r3,[p_heads]; ld.param.f32 %f4,[p_scale];
    mov.u32 %r4,%ctaid.y; mul.lo.u32 %r5,%r1,%r3; setp.ge.u32 %p1,%r4,%r5; @%p1 bra VAQK_DONE;
    div.u32 %r6,%r4,%r3; rem.u32 %r7,%r4,%r3; div.u32 %r8,%r2,%r3;
    mov.u32 %r9,%ctaid.x; mov.u32 %r10,%ntid.x; mov.u32 %r11,%tid.x; mad.lo.s32 %r12,%r9,%r10,%r11;
    setp.ge.u32 %p2,%r12,%r1; @%p2 bra VAQK_DONE;
    mul.lo.u32 %r13,%r2,3; mul.lo.u32 %r14,%r6,%r13; mul.lo.u32 %r15,%r7,%r8; add.u32 %r14,%r14,%r15;
    mul.lo.u32 %r16,%r12,%r13; add.u32 %r16,%r16,%r2; add.u32 %r16,%r16,%r15;
    mov.f32 %f1,0f00000000; mov.u32 %r17,0;
VAQK_D:
    setp.ge.u32 %p2,%r17,%r8; @%p2 bra VAQK_STORE;
    add.u32 %r18,%r14,%r17; add.u32 %r19,%r16,%r17; mul.wide.u32 %rd3,%r18,4; mul.wide.u32 %rd4,%r19,4;
    add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd1,%rd4; ld.global.f32 %f2,[%rd5]; ld.global.f32 %f3,[%rd6];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r17,%r17,1; bra VAQK_D;
VAQK_STORE:
    mul.f32 %f1,%f1,%f4; mul.lo.u32 %r20,%r4,%r1; add.u32 %r20,%r20,%r12; mul.wide.u32 %rd7,%r20,4;
    add.u64 %rd8,%rd2,%rd7; st.global.f32 [%rd8],%f1;
VAQK_DONE: ret;
}

.visible .entry kai_vision_attention_v_f32(
    .param .u64 p_prob, .param .u64 p_qkv, .param .u64 p_out,
    .param .u32 p_tokens, .param .u32 p_hidden, .param .u32 p_heads)
{
    .reg .pred %p<3>; .reg .b32 %r<26>; .reg .b64 %rd<14>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_prob]; ld.param.u64 %rd2,[p_qkv]; ld.param.u64 %rd3,[p_out];
    ld.param.u32 %r1,[p_tokens]; ld.param.u32 %r2,[p_hidden]; ld.param.u32 %r3,[p_heads];
    mov.u32 %r4,%ctaid.y; mul.lo.u32 %r5,%r1,%r3; setp.ge.u32 %p1,%r4,%r5; @%p1 bra VAV_DONE;
    div.u32 %r6,%r4,%r3; rem.u32 %r7,%r4,%r3; div.u32 %r8,%r2,%r3;
    mov.u32 %r9,%ctaid.x; mov.u32 %r10,%ntid.x; mov.u32 %r11,%tid.x; mad.lo.s32 %r12,%r9,%r10,%r11;
    setp.ge.u32 %p2,%r12,%r8; @%p2 bra VAV_DONE;
    mov.f32 %f1,0f00000000; mov.u32 %r13,0; mul.lo.u32 %r14,%r4,%r1; mul.lo.u32 %r15,%r7,%r8; add.u32 %r15,%r15,%r12;
    mul.lo.u32 %r16,%r2,3; mul.lo.u32 %r17,%r2,2;
VAV_LOOP:
    setp.ge.u32 %p2,%r13,%r1; @%p2 bra VAV_STORE;
    add.u32 %r18,%r14,%r13; mul.wide.u32 %rd4,%r18,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f2,[%rd5];
    mul.lo.u32 %r19,%r13,%r16; add.u32 %r19,%r19,%r17; add.u32 %r19,%r19,%r15;
    mul.wide.u32 %rd6,%r19,4; add.u64 %rd7,%rd2,%rd6; ld.global.f32 %f3,[%rd7];
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r13,%r13,1; bra VAV_LOOP;
VAV_STORE:
    mul.lo.u32 %r20,%r6,%r2; add.u32 %r20,%r20,%r15; mul.wide.u32 %rd8,%r20,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
VAV_DONE: ret;
}

.visible .entry kai_argmax_f32(
    .param .u64 p_input, .param .u64 p_index, .param .u32 p_n)
{
    .reg .pred %p<8>; .reg .b32 %r<16>; .reg .b64 %rd<12>; .reg .f32 %f<5>;
    ld.param.u64 %rd1,[p_input]; ld.param.u64 %rd2,[p_index]; ld.param.u32 %r1,[p_n];
    mov.u32 %r2,%tid.x; mov.u32 %r3,%ntid.x; mov.u64 %rd3,primitive_argmax_values;
    mov.u64 %rd4,primitive_argmax_indices; mov.f32 %f1,0fFF7FFFFF; mov.u32 %r4,0xffffffff; mov.u32 %r5,%r2;
PARG_SCAN: setp.ge.u32 %p1,%r5,%r1; @%p1 bra PARG_SCAN_DONE; mul.wide.u32 %rd5,%r5,4;
    add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6]; setp.gt.f32 %p2,%f2,%f1; @%p2 bra PARG_UPDATE;
    setp.ne.f32 %p3,%f2,%f1; @%p3 bra PARG_NEXT; setp.lt.u32 %p4,%r5,%r4; @!%p4 bra PARG_NEXT;
PARG_UPDATE: mov.f32 %f1,%f2; mov.u32 %r4,%r5;
PARG_NEXT: add.u32 %r5,%r5,%r3; bra PARG_SCAN;
PARG_SCAN_DONE: mul.wide.u32 %rd7,%r2,4; add.u64 %rd8,%rd3,%rd7; add.u64 %rd9,%rd4,%rd7;
    st.shared.f32 [%rd8],%f1; st.shared.u32 [%rd9],%r4; bar.sync 0; mov.u32 %r6,128;
PARG_REDUCE: setp.eq.u32 %p5,%r6,0; @%p5 bra PARG_REDUCED; setp.ge.u32 %p6,%r2,%r6; @%p6 bra PARG_SKIP;
    add.u32 %r7,%r2,%r6; mul.wide.u32 %rd10,%r7,4; add.u64 %rd5,%rd3,%rd10; add.u64 %rd6,%rd4,%rd10;
    ld.shared.f32 %f2,[%rd8]; ld.shared.u32 %r8,[%rd9]; ld.shared.f32 %f3,[%rd5]; ld.shared.u32 %r9,[%rd6];
    setp.gt.f32 %p2,%f3,%f2; @%p2 bra PARG_RUPDATE; setp.ne.f32 %p3,%f3,%f2; @%p3 bra PARG_SKIP;
    setp.lt.u32 %p4,%r9,%r8; @!%p4 bra PARG_SKIP;
PARG_RUPDATE: st.shared.f32 [%rd8],%f3; st.shared.u32 [%rd9],%r9;
PARG_SKIP: bar.sync 0; shr.u32 %r6,%r6,1; bra PARG_REDUCE;
PARG_REDUCED: setp.ne.u32 %p7,%r2,0; @%p7 bra PARG_DONE; ld.shared.u32 %r10,[%rd4]; st.global.u32 [%rd2],%r10;
PARG_DONE: ret;
}
""";

    private final PhoenixCudaDriver cuda;
    private final Arena arena = Arena.ofShared();
    private MemorySegment context;
    private MemorySegment module;
    private MemorySegment residual;
    private MemorySegment siluMul;
    private MemorySegment rope;
    private MemorySegment rmsNorm;
    private MemorySegment softmax;
    private MemorySegment dot;
    private MemorySegment attentionQKBatch;
    private MemorySegment attentionV;
    private MemorySegment ropeHeads;
    private MemorySegment kvAppendHeadMajor;
    private MemorySegment attentionQKGqa;
    private MemorySegment softmaxRows;
    private MemorySegment attentionVGqa;
    private MemorySegment biasInPlace;
    private MemorySegment headRmsNormInPlace;
    private MemorySegment rmsNormRows;
    private MemorySegment kvAppendBatchHeadMajor;
    private MemorySegment attentionQKGqaPrefill;
    private MemorySegment softmaxRowsCausal;
    private MemorySegment attentionVGqaPrefill;
    private MemorySegment mropeHeadsBatch;
    private MemorySegment visionLayerNormRows;
    private MemorySegment visionGeluInPlace;
    private MemorySegment visionBiasRowsInPlace;
    private MemorySegment visionMropeFusedQkv;
    private MemorySegment visionAttentionQk;
    private MemorySegment visionAttentionV;
    private MemorySegment argmax;
    // V6.32.0 hot-path parameter blocks. Rewritten in place for every block.
    private final HotResidualParams hotResidualParams = new HotResidualParams(arena);
    private final HotResidualParams hotSiluMulParams = new HotResidualParams(arena);
    private final HotRmsNormParams hotRmsNormParams = new HotRmsNormParams(arena);
    private final boolean ownsContext;
    private final boolean ownsDriver;
    private boolean closed;

    private PhoenixCudaF32Primitives(PhoenixCudaDriver cuda, MemorySegment sharedContext,
            boolean ownsContext, boolean ownsDriver) throws Throwable {
        this.cuda = cuda;
        this.ownsContext = ownsContext;
        this.ownsDriver = ownsDriver;
        try {
            PhoenixCudaDriver.check((int) cuda.cuInit.invokeExact(0), "cuInit");
            try (Arena call = Arena.ofConfined()) {
                if (sharedContext == null || sharedContext == MemorySegment.NULL) {
                    MemorySegment deviceOut = call.allocate(ValueLayout.JAVA_INT);
                    PhoenixCudaDriver.check((int) cuda.cuDeviceGet.invokeExact(deviceOut, 0), "cuDeviceGet");
                    MemorySegment contextOut = call.allocate(ValueLayout.ADDRESS);
                    PhoenixCudaDriver.check((int) cuda.cuCtxCreate.invokeExact(
                            contextOut, 0, deviceOut.get(ValueLayout.JAVA_INT, 0)), "cuCtxCreate");
                    context = contextOut.get(ValueLayout.ADDRESS, 0);
                } else {
                    context = sharedContext;
                    PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context),
                            "cuCtxSetCurrent(primitives-shared-open)");
                }
                byte[] ptxBytes = (PTX + "\0").getBytes(StandardCharsets.US_ASCII);
                MemorySegment ptx = call.allocate(ptxBytes.length, 1);
                MemorySegment.copy(ptxBytes, 0, ptx, ValueLayout.JAVA_BYTE, 0, ptxBytes.length);
                MemorySegment moduleOut = call.allocate(ValueLayout.ADDRESS);
                PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(moduleOut, ptx), "cuModuleLoadData(primitives)");
                module = moduleOut.get(ValueLayout.ADDRESS, 0);
                residual = function(call, "kai_residual_f32");
                siluMul = function(call, "kai_silu_mul_f32");
                rope = function(call, "kai_rope_pairs_f32");
                rmsNorm = function(call, "kai_rmsnorm_f32");
                softmax = function(call, "kai_softmax_f32");
                dot = function(call, "kai_dot_f32");
                attentionQKBatch = function(call, "kai_attention_qk_batch_f32");
                attentionV = function(call, "kai_attention_v_f32");
                ropeHeads = function(call, "kai_rope_heads_f32");
                kvAppendHeadMajor = function(call, "kai_kv_append_headmajor_f32");
                attentionQKGqa = function(call, "kai_attention_qk_gqa_f32");
                softmaxRows = function(call, "kai_softmax_rows_f32");
                attentionVGqa = function(call, "kai_attention_v_gqa_f32");
                biasInPlace = function(call, "kai_bias_inplace_f32");
                headRmsNormInPlace = function(call, "kai_rmsnorm_heads_weighted_inplace_f32");
                rmsNormRows = function(call, "kai_rmsnorm_rows_f32");
                mropeHeadsBatch = function(call, "kai_mrope_heads_batch_f32");
                kvAppendBatchHeadMajor = function(call, "kai_kv_append_batch_headmajor_f32");
                attentionQKGqaPrefill = function(call, "kai_attention_qk_gqa_prefill_f32");
                softmaxRowsCausal = function(call, "kai_softmax_rows_causal_f32");
                attentionVGqaPrefill = function(call, "kai_attention_v_gqa_prefill_f32");
                visionLayerNormRows = function(call, "kai_layernorm_rows_f32");
                visionGeluInPlace = function(call, "kai_gelu_inplace_f32");
                visionBiasRowsInPlace = function(call, "kai_bias_rows_inplace_f32");
                visionMropeFusedQkv = function(call, "kai_vision_mrope_fused_qkv_f32");
                visionAttentionQk = function(call, "kai_vision_attention_qk_f32");
                visionAttentionV = function(call, "kai_vision_attention_v_f32");
                argmax = function(call, "kai_argmax_f32");
            }
        } catch (Throwable failure) {
            // Shadow probes must never poison the already-certified production path.
            if (ownsContext) {
                try { if (context != null && context != MemorySegment.NULL) cuda.cuCtxDestroy.invokeExact(context); }
                catch (Throwable ignored) { }
            }
            throw failure;
        }
    }

    public static PhoenixCudaF32Primitives open() {
        PhoenixCudaDriver driver = null;
        try {
            driver = PhoenixCudaDriver.open();
            return new PhoenixCudaF32Primitives(driver, null, true, true);
        } catch (Throwable failure) {
            if (driver != null) try { driver.close(); } catch (Throwable ignored) { }
            throw new IllegalStateException("CUDA F32 primitive pack unavailable", failure);
        }
    }

    /** V6.32.0 production handoff: load primitive PTX into the MatVec context. */
    public static PhoenixCudaF32Primitives openShared(PhoenixCudaF32MatVec peer) {
        if (peer == null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        try {
            return new PhoenixCudaF32Primitives(peer.sharedDriver(), peer.sharedContext(), false, false);
        } catch (Throwable failure) {
            throw new IllegalStateException("CUDA shared primitive pack unavailable", failure);
        }
    }

    public Buffer upload(float[] values) {
        ensureOpen();
        long bytes = Math.multiplyExact((long) values.length, 4L);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            MemorySegment out = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(out, bytes), "cuMemAlloc(primitive)");
            long ptr = out.get(ValueLayout.JAVA_LONG, 0);
            try {
                PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(ptr, host, bytes), "cuMemcpyHtoD(primitive)");
                return new Buffer(this, ptr, bytes);
            } catch (Throwable failure) {
                free(ptr);
                throw failure;
            }
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /**
     * v6.54.41: read VRAM in THIS existing MatVec/Attention CUDA context,
     * rather than creating a new diagnostic context (which would perturb VRAM).
     * Returns {-1,-1} if the driver cannot supply a snapshot. This never
     * synchronizes the command stream or changes inference behavior.
     */
    public long[] deviceMemoryBytes() {
        try (Arena call = Arena.ofConfined()) {
            ensureOpen();
            MemorySegment freeOut = call.allocate(ValueLayout.JAVA_LONG);
            MemorySegment totalOut = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemGetInfo.invokeExact(freeOut,totalOut),"cuMemGetInfo(primitives)");
            return new long[]{freeOut.get(ValueLayout.JAVA_LONG,0),totalOut.get(ValueLayout.JAVA_LONG,0)};
        } catch (Throwable failure) { return new long[]{-1L,-1L}; }
    }

    /** v6.54.43: package-only access for opt-in PTX sidecar; it never owns the CUDA context. */
    PhoenixCudaDriver experimentalDriver() { ensureOpen(); return cuda; }
    MemorySegment experimentalContext() { ensureOpen(); return context; }

    /** Bytes rather than floats: required for genuine GPU FP16 buffers. */
    public Buffer allocateBytes(long bytes) {
        ensureOpen();
        if (bytes <= 0) throw new IllegalArgumentException("bytes must be > 0");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment out = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(out, bytes), "cuMemAlloc(experimental-half)");
            return new Buffer(this, out.get(ValueLayout.JAVA_LONG, 0), bytes);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** v6.54.43: async D2D copy with byte offsets (supports FP16 caches, no host staging). */
    public void copyDeviceToDeviceAsyncBytes(Buffer source, long sourceOffset,
            Buffer destination, long destinationOffset, long bytes) {
        ensureOwner(source); ensureOwner(destination);
        if (sourceOffset < 0 || destinationOffset < 0 || bytes < 0
                || sourceOffset > source.bytes || destinationOffset > destination.bytes
                || bytes > source.bytes - sourceOffset || bytes > destination.bytes - destinationOffset)
            throw new IllegalArgumentException("CUDA byte copy exceeds buffer");
        if (bytes == 0) return;
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoDAsync.invokeExact(
                    destination.address + destinationOffset,source.address + sourceOffset,
                    bytes,MemorySegment.NULL),"cuMemcpyDtoDAsync(fp16-kv)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public Buffer allocateFloats(int elements) {
        ensureOpen();
        if (elements <= 0) throw new IllegalArgumentException("elements must be > 0");
        long bytes = Math.multiplyExact((long) elements, 4L);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment out = call.allocate(ValueLayout.JAVA_LONG);
            PhoenixCudaDriver.check((int) cuda.cuMemAlloc.invokeExact(out, bytes), "cuMemAlloc(primitive-output)");
            return new Buffer(this, out.get(ValueLayout.JAVA_LONG, 0), bytes);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** Non-owning alias for a MatVec allocation in the exact same CUDA context. */
    public Buffer alias(PhoenixCudaBuffer source) {
        ensureOpen();
        if (source == null || !source.resident()) throw new IllegalArgumentException("CUDA external buffer unavailable");
        return new Buffer(this, source.address(), source.byteSize(), false);
    }

    /** V6.32.0 non-owning F32 slice alias used by resident batched prefill. */
    public Buffer aliasSlice(PhoenixCudaBuffer source, int elementOffset, int elements) {
        ensureOpen();
        if (source == null || !source.resident() || elementOffset < 0 || elements <= 0)
            throw new IllegalArgumentException("CUDA external slice unavailable");
        long offset = Math.multiplyExact((long) elementOffset, Float.BYTES);
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (offset + bytes > source.byteSize()) throw new IllegalArgumentException("CUDA external slice exceeds buffer");
        return new Buffer(this, source.address() + offset, bytes, false);
    }

    /** V6.32.0 non-owning slice of an existing primitive allocation. */
    public Buffer slice(Buffer source, int elementOffset, int elements) {
        ensureOwner(source);
        if (elementOffset < 0 || elements <= 0) throw new IllegalArgumentException("invalid CUDA primitive slice");
        long offset = Math.multiplyExact((long) elementOffset, Float.BYTES);
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (offset + bytes > source.bytes) throw new IllegalArgumentException("CUDA primitive slice exceeds buffer");
        return new Buffer(this, source.address + offset, bytes, false);
    }

    public void copyFrom(float[] values, Buffer destination) {
        ensureOwner(destination);
        long bytes = Math.multiplyExact((long) values.length, 4L);
        if (destination.bytes < bytes) throw new IllegalArgumentException("primitive copy exceeds buffer");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyHtoD.invokeExact(
                    destination.address, host, bytes), "cuMemcpyHtoD(primitive-reuse)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /**
     * V6.32.0 queues a device-to-device slice copy on the CUDA default stream.
     * Unlike cuMemcpyDtoD, the Async API does not create a host-side barrier;
     * ordering is inherited from the same default stream used by KAI kernels.
     */
    public void copyDeviceToDeviceAsync(Buffer source, int sourceElementOffset,
            Buffer destination, int destinationElementOffset, int elements) {
        ensureOwner(source); ensureOwner(destination);
        if (sourceElementOffset < 0 || destinationElementOffset < 0 || elements < 0)
            throw new IllegalArgumentException("negative CUDA device copy geometry");
        long sourceByteOffset = Math.multiplyExact((long)sourceElementOffset, 4L);
        long destinationByteOffset = Math.multiplyExact((long)destinationElementOffset, 4L);
        long bytes = Math.multiplyExact((long)elements, 4L);
        if (sourceByteOffset + bytes > source.bytes || destinationByteOffset + bytes > destination.bytes)
            throw new IllegalArgumentException("async device copy exceeds buffer");
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoDAsync.invokeExact(
                    destination.address + destinationByteOffset,
                    source.address + sourceByteOffset, bytes, MemorySegment.NULL),
                    "cuMemcpyDtoDAsync(kv-token-staging)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** V6.32.0 device-to-device handoff inside the shared production context. */
    public void copyTo(Buffer source, PhoenixCudaBuffer destination, int elements) {
        ensureOwner(source);
        if (destination == null || !destination.resident()) {
            throw new IllegalArgumentException("CUDA destination unavailable");
        }
        long bytes = Math.multiplyExact((long) elements, 4L);
        if (source.bytes < bytes || destination.byteSize() < bytes) {
            throw new IllegalArgumentException("device copy exceeds buffer");
        }
        try {
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoD.invokeExact(
                    destination.address(), source.address, bytes), "cuMemcpyDtoD(attention-to-o)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public float[] download(Buffer source, int elements) {
        ensureOwner(source);
        long bytes = Math.multiplyExact((long) elements, 4L);
        if (source.bytes < bytes) throw new IllegalArgumentException("download exceeds buffer");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocate(bytes, 4);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(host, source.address, bytes), "cuMemcpyDtoH(primitive)");
            return host.toArray(ValueLayout.JAVA_FLOAT);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public void residual(Buffer a, Buffer b, Buffer out, int n) {
        launch1D4(residual, a, b, out, n, "cuLaunchKernel(residual)");
    }

    /** V6.32.0 queues residual on the current default stream without synchronizing. */
    public void residualNoSync(Buffer a, Buffer b, Buffer out, int n) {
        launch1D4NoSync(residual, a, b, out, n, "cuLaunchKernel(residual-nosync)");
    }

    /** V6.32.0 allocation-free residual launch for same-context MatVec buffers. */
    public synchronized void residualNoSyncHot(
            PhoenixCudaBuffer a, PhoenixCudaBuffer b, PhoenixCudaBuffer out, int n) {
        validateExternalF32(a, n); validateExternalF32(b, n); validateExternalF32(out, n);
        hotResidualParams.set(a.address(), b.address(), out.address(), n);
        int block = 256;
        int grid = (n + block - 1) / block;
        try {
            launchNoSync(residual, grid, block, hotResidualParams.params,
                    "cuLaunchKernel(residual-nosync-hot)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    public void siluMul(Buffer gate, Buffer up, Buffer out, int n) {
        launch1D4(siluMul, gate, up, out, n, "cuLaunchKernel(silu-mul)");
    }

    /** V6.32.0 allocation-free no-sync SiLU*Up for generic resident Q* FFN chains. */
    public synchronized void siluMulNoSyncHot(
            PhoenixCudaBuffer gate, PhoenixCudaBuffer up, PhoenixCudaBuffer out, int n) {
        validateExternalF32(gate,n); validateExternalF32(up,n); validateExternalF32(out,n);
        hotSiluMulParams.set(gate.address(),up.address(),out.address(),n);
        int block=256, grid=(n+block-1)/block;
        try { launchNoSync(siluMul,grid,block,hotSiluMulParams.params,"cuLaunchKernel(silu-mul-nosync-hot)"); }
        catch(Throwable failure){ throw propagate(failure); }
    }

    public void ropePairs(Buffer x, Buffer cos, Buffer sin, Buffer out, int pairs) {
        ensureOwner(x); ensureOwner(cos); ensureOwner(sin); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, x.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, cos.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, sin.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, pairs));
            launch(rope, (pairs + 255) / 256, 256, params, "cuLaunchKernel(rope)");
        }
    }

    public void rmsNorm(Buffer x, Buffer weight, Buffer out, int n, float eps) {
        ensureOwner(x); ensureOwner(weight); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, x.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, weight.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, n));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarFloat(call, eps));
            launch(rmsNorm, 1, 256, params, "cuLaunchKernel(rmsnorm)");
        }
    }

    /** V6.32.0 queues RMSNorm without synchronizing; caller owns the fence. */
    public void rmsNormNoSync(Buffer x, Buffer weight, Buffer out, int n, float eps) {
        ensureOwner(x); ensureOwner(weight); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, x.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, weight.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, n));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarFloat(call, eps));
            try { launchNoSync(rmsNorm, 1, 256, params, "cuLaunchKernel(rmsnorm-nosync)"); }
            catch (Throwable failure) { throw propagate(failure); }
        }
    }


    /** V6.32.0 row-batched RMSNorm used by resident prefill FFN. */
    public void rmsNormRowsNoSyncHot(PhoenixCudaBuffer x, PhoenixCudaBuffer weight,
            PhoenixCudaBuffer out, int rows, int cols, float eps) {
        int n=Math.multiplyExact(rows,cols);
        validateExternalF32(x,n); validateExternalF32(weight,cols); validateExternalF32(out,n);
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,6);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address()));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,weight.address()));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,out.address()));
            p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,rows));
            p.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,cols));
            p.setAtIndex(ValueLayout.ADDRESS,5,scalarFloat(call,eps));
            launchNoSync(rmsNormRows,rows,256,p,"cuLaunchKernel(rmsnorm-rows-nosync)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /** V6.32.0 apply all token-specific IM-RoPE tables with one kernel. */
    public void mropeHeadsBatchInPlaceNoSync(Buffer x,Buffer cosBatch,Buffer sinBatch,
            int batch,int heads,int headDim,int ropeDims,boolean neox){
        ensureOwner(x);ensureOwner(cosBatch);ensureOwner(sinBatch);
        int half=ropeDims/2;long elems=(long)batch*heads*headDim,trig=(long)batch*half;
        if(batch<=0||heads<=0||headDim<=0||ropeDims<=0||(ropeDims&1)!=0||ropeDims>headDim
                ||x.bytes<elems*4L||cosBatch.bytes<trig*4L||sinBatch.bytes<trig*4L)
            throw new IllegalArgumentException("invalid batched IM-RoPE geometry");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,8);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address)); p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,cosBatch.address));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,sinBatch.address)); p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,batch));
            p.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,heads)); p.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,headDim));
            p.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,ropeDims)); p.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,neox?1:0));
            long pairs=(long)batch*heads*half;launchNoSync(mropeHeadsBatch,(int)((pairs+255L)/256L),256,p,"cuLaunchKernel(mrope-heads-batch)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /** V6.32.0 apply a token-specific RoPE table without queuing GQA. */
    public void ropeHeadsInPlaceNoSync(Buffer x, Buffer cos, Buffer sin,
            int heads,int headDim,int ropeDims,boolean neox){
        ensureOwner(x);ensureOwner(cos);ensureOwner(sin);
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,7);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,cos.address));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,sin.address));
            p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,heads));
            p.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,headDim));
            p.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,ropeDims));
            p.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,neox?1:0));
            int pairs=Math.multiplyExact(heads,ropeDims/2);
            launchNoSync(ropeHeads,(pairs+255)/256,256,p,"cuLaunchKernel(prefill-mrope-heads)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /**
     * V6.32.0 true causal-GQA microbatch. Q/K are already M-RoPE transformed.
     * One KV-append, one QK grid, one causal row-softmax and one P*V grid replace
     * the former per-token GQA launch sequence.
     */
    public void causalGqaPrefillMicroBatchNoSync(Buffer q,Buffer k,Buffer v,
            Buffer kvK,Buffer kvV,Buffer scores,Buffer probabilities,Buffer out,
            int startPosition,int batch,int capacity,int qHeads,int kvHeads,int headDim){
        ensureOwner(q);ensureOwner(k);ensureOwner(v);ensureOwner(kvK);ensureOwner(kvV);
        ensureOwner(scores);ensureOwner(probabilities);ensureOwner(out);
        if(startPosition<0||batch<=0||startPosition+batch>capacity||qHeads<=0||kvHeads<=0||qHeads%kvHeads!=0||headDim<=0)
            throw new IllegalArgumentException("invalid causal GQA prefill microbatch");
        long qRows=(long)batch*qHeads*headDim,kvRows=(long)batch*kvHeads*headDim,scoreRows=(long)batch*qHeads*capacity;
        if(q.bytes<qRows*4L||k.bytes<kvRows*4L||v.bytes<kvRows*4L||scores.bytes<scoreRows*4L||probabilities.bytes<scoreRows*4L||out.bytes<qRows*4L)
            throw new IllegalArgumentException("causal GQA prefill buffer mismatch");
        try(Arena call=Arena.ofConfined()){
            MemorySegment ap=call.allocate(ValueLayout.ADDRESS,9);
            ap.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,k.address)); ap.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,v.address));
            ap.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,kvK.address)); ap.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,kvV.address));
            ap.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,startPosition)); ap.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,batch));
            ap.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,capacity)); ap.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,kvHeads)); ap.setAtIndex(ValueLayout.ADDRESS,8,scalarInt(call,headDim));
            int appendCount=Math.multiplyExact(Math.multiplyExact(batch,kvHeads),headDim);
            launchNoSync(kvAppendBatchHeadMajor,(appendCount+255)/256,256,ap,"cuLaunchKernel(kv-append-batch-headmajor)");

            MemorySegment qk=call.allocate(ValueLayout.ADDRESS,10);
            qk.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,q.address)); qk.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvK.address)); qk.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,scores.address));
            qk.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,startPosition)); qk.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,batch)); qk.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,capacity));
            qk.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,qHeads)); qk.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,kvHeads)); qk.setAtIndex(ValueLayout.ADDRESS,8,scalarInt(call,headDim));
            qk.setAtIndex(ValueLayout.ADDRESS,9,scalarFloat(call,(float)(1.0/Math.sqrt(headDim))));
            long qkCount=(long)batch*qHeads*capacity; launchNoSync(attentionQKGqaPrefill,(int)((qkCount+255L)/256L),256,qk,"cuLaunchKernel(attention-qk-gqa-prefill)");

            MemorySegment sm=call.allocate(ValueLayout.ADDRESS,6);
            sm.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,scores.address)); sm.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,probabilities.address));
            sm.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,startPosition)); sm.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,batch));
            sm.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,qHeads)); sm.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,capacity));
            launchNoSync(softmaxRowsCausal,Math.multiplyExact(batch,qHeads),256,sm,"cuLaunchKernel(softmax-rows-causal)");

            MemorySegment av=call.allocate(ValueLayout.ADDRESS,9);
            av.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,probabilities.address)); av.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvV.address)); av.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,out.address));
            av.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,startPosition)); av.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,batch)); av.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,capacity));
            av.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,qHeads)); av.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,kvHeads)); av.setAtIndex(ValueLayout.ADDRESS,8,scalarInt(call,headDim));
            int outCount=Math.multiplyExact(Math.multiplyExact(batch,qHeads),headDim);
            launchNoSync(attentionVGqaPrefill,(outCount+255)/256,256,av,"cuLaunchKernel(attention-v-gqa-prefill)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /**
     * V6.32.0 resident BatchN preparation. Q/K/V are contiguous [batch][rows]
     * projection outputs. Bias is broadcast per row and Q/K head RMSNorm is
     * applied to batch*heads without introducing a host fence.
     */
    public void prepareQkvBatchInPlaceNoSync(Buffer q, Buffer k, Buffer v,
            Buffer qBias, Buffer kBias, Buffer vBias, Buffer qNorm, Buffer kNorm,
            int batch, int qHeads, int kvHeads, int headDim, float eps) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v);
        if (batch <= 0 || qHeads <= 0 || kvHeads <= 0 || headDim <= 0)
            throw new IllegalArgumentException("invalid batched QKV preparation geometry");
        int qRows = Math.multiplyExact(qHeads, headDim);
        int kvRows = Math.multiplyExact(kvHeads, headDim);
        if (q.bytes < Math.multiplyExact(Math.multiplyExact((long) batch, qRows), Float.BYTES)
                || k.bytes < Math.multiplyExact(Math.multiplyExact((long) batch, kvRows), Float.BYTES)
                || v.bytes < Math.multiplyExact(Math.multiplyExact((long) batch, kvRows), Float.BYTES))
            throw new IllegalArgumentException("batched QKV preparation buffer mismatch");
        if (qBias != null) visionBiasRowsInPlaceNoSync(q, qBias, batch, qRows);
        if (kBias != null) visionBiasRowsInPlaceNoSync(k, kBias, batch, kvRows);
        if (vBias != null) visionBiasRowsInPlaceNoSync(v, vBias, batch, kvRows);
        try (Arena call = Arena.ofConfined()) {
            if (qNorm != null) { ensureOwner(qNorm); queueHeadRms(call, q, qNorm, Math.multiplyExact(batch, qHeads), headDim, eps); }
            if (kNorm != null) { ensureOwner(kNorm); queueHeadRms(call, k, kNorm, Math.multiplyExact(batch, kvHeads), headDim, eps); }
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** V6.32.0 allocation-free RMSNorm launch for same-context MatVec buffers. */
    public synchronized void rmsNormNoSyncHot(
            PhoenixCudaBuffer x, PhoenixCudaBuffer weight, PhoenixCudaBuffer out, int n, float eps) {
        validateExternalF32(x, n); validateExternalF32(weight, n); validateExternalF32(out, n);
        hotRmsNormParams.set(x.address(), weight.address(), out.address(), n, eps);
        try {
            launchNoSync(rmsNorm, 1, 256, hotRmsNormParams.params,
                    "cuLaunchKernel(rmsnorm-nosync-hot)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** Explicit fence for V6.32.0 composed no-sync primitive chains. */
    public void synchronize() {
        ensureOpen();
        try { PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize(primitives-explicit)"); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    public void softmax(Buffer x, Buffer out, int n) {
        ensureOwner(x); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 3);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, x.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarInt(call, n));
            launch(softmax, 1, 256, params, "cuLaunchKernel(softmax)");
        }
    }

    public void dot(Buffer a, Buffer b, Buffer outScalar, int n) {
        ensureOwner(a); ensureOwner(b); ensureOwner(outScalar);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 4);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, a.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, b.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, outScalar.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, n));
            launch(dot, 1, 256, params, "cuLaunchKernel(dot)");
        }
    }

    /** V6.32.0 batched Q·K core used by Attention Pipeline Shadow V1. */
    public void attentionQKBatch(Buffer query, Buffer keys, Buffer scores,
            int tokens, int dim, float scale) {
        ensureOwner(query); ensureOwner(keys); ensureOwner(scores);
        requireAttentionBuffers(query, keys, null, scores, null, null, tokens, dim);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 6);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, query.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, keys.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, scores.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, tokens));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, dim));
            params.setAtIndex(ValueLayout.ADDRESS, 5, scalarFloat(call, scale));
            launch(attentionQKBatch, (tokens + 127) / 128, 128, params, "cuLaunchKernel(attention-qk-batch)");
        }
    }

    /**
     * V6.32.0 one-sync attention core graph: Q·K(batch) -> softmax -> P·V.
     * Inputs and intermediate scores/probabilities remain resident for the
     * complete graph. This is exposed first to the shadow pipeline gate.
     */
    public void attentionPipeline(Buffer query, Buffer keys, Buffer values,
            Buffer scores, Buffer probabilities, Buffer out,
            int tokens, int dim, float scale) {
        ensureOwner(query); ensureOwner(keys); ensureOwner(values);
        ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        requireAttentionBuffers(query, keys, values, scores, probabilities, out, tokens, dim);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment qk = call.allocate(ValueLayout.ADDRESS, 6);
            qk.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, query.address));
            qk.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, keys.address));
            qk.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, scores.address));
            qk.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, tokens));
            qk.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, dim));
            qk.setAtIndex(ValueLayout.ADDRESS, 5, scalarFloat(call, scale));
            launchNoSync(attentionQKBatch, (tokens + 127) / 128, 128, qk, "cuLaunchKernel(attention-qk-pipeline)");

            MemorySegment sm = call.allocate(ValueLayout.ADDRESS, 3);
            sm.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, scores.address));
            sm.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, probabilities.address));
            sm.setAtIndex(ValueLayout.ADDRESS, 2, scalarInt(call, tokens));
            launchNoSync(softmax, 1, 256, sm, "cuLaunchKernel(attention-softmax-pipeline)");

            MemorySegment av = call.allocate(ValueLayout.ADDRESS, 5);
            av.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, probabilities.address));
            av.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, values.address));
            av.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            av.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, tokens));
            av.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, dim));
            launchNoSync(attentionV, (dim + 255) / 256, 256, av, "cuLaunchKernel(attention-v-pipeline)");
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(attention-pipeline)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    private void requireAttentionBuffers(Buffer query, Buffer keys, Buffer values,
            Buffer scores, Buffer probabilities, Buffer out, int tokens, int dim) {
        if (tokens <= 0 || dim <= 0) throw new IllegalArgumentException("attention shape must be positive");
        if (query.bytes < (long)dim * Float.BYTES
                || keys.bytes < (long)tokens * dim * Float.BYTES
                || scores.bytes < (long)tokens * Float.BYTES
                || (values != null && values.bytes < (long)tokens * dim * Float.BYTES)
                || (probabilities != null && probabilities.bytes < (long)tokens * Float.BYTES)
                || (out != null && out.bytes < (long)dim * Float.BYTES)) {
            throw new IllegalArgumentException("attention pipeline buffer/shape mismatch");
        }
    }

    public void attentionV(Buffer probabilities, Buffer values, Buffer out, int tokens, int dim) {
        ensureOwner(probabilities); ensureOwner(values); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 5);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, probabilities.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, values.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, tokens));
            params.setAtIndex(ValueLayout.ADDRESS, 4, scalarInt(call, dim));
            launch(attentionV, (dim + 255) / 256, 256, params, "cuLaunchKernel(attention-v)");
        }
    }


    public void downloadInto(Buffer source, float[] destination, int elements) {
        ensureOwner(source);
        if (destination == null || elements < 0 || elements > destination.length) throw new IllegalArgumentException("invalid primitive download destination");
        long bytes = Math.multiplyExact((long) elements, 4L);
        if (source.bytes < bytes) throw new IllegalArgumentException("download exceeds buffer");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment host = call.allocate(bytes, 4);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(host, source.address, bytes), "cuMemcpyDtoH(primitive-into)");
            MemorySegment.copy(host, ValueLayout.JAVA_FLOAT, 0, destination, 0, elements);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** V6.32.0 queues bias + per-head Q/K RMSNorm without host round-trip. */
    public void prepareQkvInPlace(Buffer q, Buffer k, Buffer v,
            Buffer qBias, Buffer kBias, Buffer vBias, Buffer qNorm, Buffer kNorm,
            int qHeads, int kvHeads, int headDim, float eps) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v);
        try (Arena call = Arena.ofConfined()) {
            queueQkvPreparation(call, q, k, v, qBias, kBias, vBias, qNorm, kNorm,
                    qHeads, kvHeads, headDim, eps);
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(qkv-preparation)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    /** V6.32.0 raw resident QKV -> bias/QK-norm -> RoPE/KV/GQA in one sync. */
    public void attentionGqaPipelineFromRawQkv(Buffer q, Buffer k, Buffer v,
            Buffer qBias, Buffer kBias, Buffer vBias, Buffer qNorm, Buffer kNorm,
            Buffer cos, Buffer sin, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int qHeads, int kvHeads,
            int headDim, int ropeDims, boolean neox, float eps) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v); ensureOwner(cos); ensureOwner(sin);
        ensureOwner(kvK); ensureOwner(kvV); ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateGqa(q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,position,capacity,qHeads,kvHeads,headDim,ropeDims);
        try (Arena call = Arena.ofConfined()) {
            queueQkvPreparation(call, q, k, v, qBias, kBias, vBias, qNorm, kNorm,
                    qHeads, kvHeads, headDim, eps);
            queueAttentionGqa(call, q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,
                    position,capacity,qHeads,kvHeads,headDim,ropeDims,neox);
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(attention-gqa-resident-qkv)");
        } catch(Throwable failure){ throw propagate(failure); }
    }

    /** V6.32.0 resident raw QKV path: queue preparation + Attention without a context fence.
     *  A downstream authoritative boundary (currently exact K/V D2H mirror) must close it. */
    public void attentionGqaPipelineFromRawQkvNoSync(Buffer q, Buffer k, Buffer v,
            Buffer qBias, Buffer kBias, Buffer vBias, Buffer qNorm, Buffer kNorm,
            Buffer cos, Buffer sin, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int qHeads, int kvHeads,
            int headDim, int ropeDims, boolean neox, float eps) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v); ensureOwner(cos); ensureOwner(sin);
        ensureOwner(kvK); ensureOwner(kvV); ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateGqa(q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,position,capacity,qHeads,kvHeads,headDim,ropeDims);
        try (Arena call = Arena.ofConfined()) {
            queueQkvPreparation(call, q, k, v, qBias, kBias, vBias, qNorm, kNorm,
                    qHeads, kvHeads, headDim, eps);
            queueAttentionGqa(call, q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,
                    position,capacity,qHeads,kvHeads,headDim,ropeDims,neox);
        } catch(Throwable failure){ throw propagate(failure); }
    }

    private void queueQkvPreparation(Arena call, Buffer q, Buffer k, Buffer v,
            Buffer qBias, Buffer kBias, Buffer vBias, Buffer qNorm, Buffer kNorm,
            int qHeads, int kvHeads, int headDim, float eps) throws Throwable {
        int qn=Math.multiplyExact(qHeads,headDim), kvn=Math.multiplyExact(kvHeads,headDim);
        if(q.bytes<(long)qn*4L||k.bytes<(long)kvn*4L||v.bytes<(long)kvn*4L) throw new IllegalArgumentException("QKV preparation shape mismatch");
        if(qBias!=null){ ensureOwner(qBias); queueBias(call,q,qBias,qn); }
        if(kBias!=null){ ensureOwner(kBias); queueBias(call,k,kBias,kvn); }
        if(vBias!=null){ ensureOwner(vBias); queueBias(call,v,vBias,kvn); }
        if(qNorm!=null){ ensureOwner(qNorm); queueHeadRms(call,q,qNorm,qHeads,headDim,eps); }
        if(kNorm!=null){ ensureOwner(kNorm); queueHeadRms(call,k,kNorm,kvHeads,headDim,eps); }
    }

    private void queueBias(Arena call, Buffer x, Buffer bias, int n) throws Throwable {
        if(bias.bytes<(long)n*4L) throw new IllegalArgumentException("bias buffer too small");
        MemorySegment p=call.allocate(ValueLayout.ADDRESS,3);
        p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
        p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,bias.address));
        p.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,n));
        launchNoSync(biasInPlace,(n+255)/256,256,p,"cuLaunchKernel(bias-inplace)");
    }

    private void queueHeadRms(Arena call, Buffer x, Buffer weight, int heads, int dim, float eps) throws Throwable {
        if(weight.bytes<(long)dim*4L) throw new IllegalArgumentException("head RMS weight buffer too small");
        MemorySegment p=call.allocate(ValueLayout.ADDRESS,5);
        p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
        p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,weight.address));
        p.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,heads));
        p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,dim));
        p.setAtIndex(ValueLayout.ADDRESS,4,scalarFloat(call,eps));
        launchNoSync(headRmsNormInPlace,heads,256,p,"cuLaunchKernel(head-rmsnorm-inplace)");
    }

    /**
     * V6.32.0 one-sync authoritative GQA pipeline. Q/K arrive after bias and
     * per-head RMSNorm on the host. RoPE, KV append, QK, row-softmax and P*V
     * execute in-order on one CUDA context. KV layout is head-major:
     * [kvHead][capacity][headDim].
     */
    public void attentionGqaPipeline(Buffer q, Buffer k, Buffer v,
            Buffer cos, Buffer sin, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int qHeads, int kvHeads,
            int headDim, int ropeDims, boolean neox) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v); ensureOwner(cos); ensureOwner(sin);
        ensureOwner(kvK); ensureOwner(kvV); ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateGqa(q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,position,capacity,qHeads,kvHeads,headDim,ropeDims);
        try (Arena call = Arena.ofConfined()) {
            queueAttentionGqa(call,q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,
                    position,capacity,qHeads,kvHeads,headDim,ropeDims,neox);
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),"cuCtxSynchronize(attention-gqa-pipeline)");
        } catch(Throwable failure){ throw propagate(failure); }
    }

    /** V6.32.0 queues the already-prepared GQA pipeline without cuCtxSynchronize. */
    public void attentionGqaPipelineNoSync(Buffer q, Buffer k, Buffer v,
            Buffer cos, Buffer sin, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int qHeads, int kvHeads,
            int headDim, int ropeDims, boolean neox) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v); ensureOwner(cos); ensureOwner(sin);
        ensureOwner(kvK); ensureOwner(kvV); ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateGqa(q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,position,capacity,qHeads,kvHeads,headDim,ropeDims);
        try (Arena call = Arena.ofConfined()) {
            queueAttentionGqa(call,q,k,v,cos,sin,kvK,kvV,scores,probabilities,out,
                    position,capacity,qHeads,kvHeads,headDim,ropeDims,neox);
        } catch(Throwable failure){ throw propagate(failure); }
    }

    /**
     * V6.32.0 Whisper MHA decode path without RoPE/GQA. The current K/V token
     * is appended to resident head-major caches, then QK -> row softmax -> P*V
     * runs entirely on the shared CUDA context. q/k/v layout is [head][dim].
     */
    public void attentionMhaAppendQueryNoRope(Buffer q, Buffer k, Buffer v,
            Buffer kvK, Buffer kvV, Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int heads, int headDim) {
        ensureOwner(q); ensureOwner(k); ensureOwner(v); ensureOwner(kvK); ensureOwner(kvV);
        ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateMhaDecode(q,k,v,kvK,kvV,scores,probabilities,out,position+1,capacity,heads,headDim);
        if(position<0 || position>=capacity) throw new IllegalArgumentException("invalid MHA append position");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment ap=addressParams(call,8);
            ap.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,k.address));
            ap.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,v.address));
            ap.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,kvK.address));
            ap.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,kvV.address));
            ap.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,position));
            ap.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,capacity));
            ap.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,heads));
            ap.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
            launchNoSync(kvAppendHeadMajor,(heads*headDim+255)/256,256,ap,
                    "cuLaunchKernel(whisper-mha-kv-append)");
            queueMhaQueryNoRope(call,q,kvK,kvV,scores,probabilities,out,
                    position+1,capacity,heads,headDim,"whisper-mha-self");
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(whisper-mha-self)");
        } catch(Throwable failure) { throw propagate(failure); }
    }

    /**
     * V6.32.0 Whisper cross-attention query against resident static head-major
     * K/V. No causal mask and no RoPE are applied.
     */
    public void attentionMhaQueryNoRope(Buffer q, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int tokens, int capacity, int heads, int headDim) {
        ensureOwner(q); ensureOwner(kvK); ensureOwner(kvV);
        ensureOwner(scores); ensureOwner(probabilities); ensureOwner(out);
        validateMhaDecode(q,null,null,kvK,kvV,scores,probabilities,out,tokens,capacity,heads,headDim);
        try (Arena call = Arena.ofConfined()) {
            queueMhaQueryNoRope(call,q,kvK,kvV,scores,probabilities,out,
                    tokens,capacity,heads,headDim,"whisper-mha-cross");
            PhoenixCudaDriver.check((int)cuda.cuCtxSynchronize.invokeExact(),
                    "cuCtxSynchronize(whisper-mha-cross)");
        } catch(Throwable failure) { throw propagate(failure); }
    }

    private void queueMhaQueryNoRope(Arena call, Buffer q, Buffer kvK, Buffer kvV,
            Buffer scores, Buffer probabilities, Buffer out,
            int tokens, int capacity, int heads, int headDim, String label) throws Throwable {
        MemorySegment qk=addressParams(call,9);
        qk.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,q.address));
        qk.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvK.address));
        qk.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,scores.address));
        qk.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        qk.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,capacity));
        qk.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,heads));
        qk.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,heads));
        qk.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
        qk.setAtIndex(ValueLayout.ADDRESS,8,scalarFloat(call,(float)(1.0/Math.sqrt(headDim))));
        int scoreCount=Math.multiplyExact(heads,tokens);
        launchNoSync(attentionQKGqa,(scoreCount+127)/128,128,qk,
                "cuLaunchKernel("+label+"-qk)");

        MemorySegment sm=addressParams(call,4);
        sm.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,scores.address));
        sm.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,probabilities.address));
        sm.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,heads));
        sm.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        launchNoSync(softmaxRows,heads,256,sm,"cuLaunchKernel("+label+"-softmax)");

        MemorySegment av=addressParams(call,8);
        av.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,probabilities.address));
        av.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvV.address));
        av.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,out.address));
        av.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        av.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,capacity));
        av.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,heads));
        av.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,heads));
        av.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
        int outCount=Math.multiplyExact(heads,headDim);
        launchNoSync(attentionVGqa,(outCount+255)/256,256,av,
                "cuLaunchKernel("+label+"-v)");
    }

    private void validateMhaDecode(Buffer q, Buffer k, Buffer v,
            Buffer kvK, Buffer kvV, Buffer scores, Buffer probabilities, Buffer out,
            int tokens, int capacity, int heads, int headDim) {
        if(tokens<=0 || tokens>capacity || capacity<=0 || heads<=0 || headDim<=0)
            throw new IllegalArgumentException("invalid MHA attention geometry");
        long state=(long)heads*headDim, cache=state*capacity, score=(long)heads*capacity;
        if(q.bytes<state*4L || kvK.bytes<cache*4L || kvV.bytes<cache*4L
                || scores.bytes<score*4L || probabilities.bytes<score*4L || out.bytes<state*4L
                || (k!=null && k.bytes<state*4L) || (v!=null && v.bytes<state*4L))
            throw new IllegalArgumentException("MHA attention buffer/shape mismatch");
    }

    private void validateGqa(Buffer q, Buffer k, Buffer v, Buffer cos, Buffer sin,
            Buffer kvK, Buffer kvV, Buffer scores, Buffer probabilities, Buffer out,
            int position, int capacity, int qHeads, int kvHeads, int headDim, int ropeDims) {
        int tokens=position+1;
        if(position<0||position>=capacity||qHeads<=0||kvHeads<=0||qHeads%kvHeads!=0||headDim<=0||ropeDims<=0||ropeDims>headDim||(ropeDims&1)!=0)
            throw new IllegalArgumentException("invalid GQA attention geometry");
        long qElems=(long)qHeads*headDim,kvElems=(long)kvHeads*headDim,cacheElems=(long)kvHeads*capacity*headDim,scoreElems=(long)qHeads*capacity;
        if(q.bytes<qElems*4L||k.bytes<kvElems*4L||v.bytes<kvElems*4L||kvK.bytes<cacheElems*4L||kvV.bytes<cacheElems*4L||scores.bytes<scoreElems*4L||probabilities.bytes<scoreElems*4L||out.bytes<qElems*4L||cos.bytes<(long)(ropeDims/2)*4L||sin.bytes<(long)(ropeDims/2)*4L)
            throw new IllegalArgumentException("GQA buffer/shape mismatch");
    }

    private void queueAttentionGqa(Arena call, Buffer q, Buffer k, Buffer v,
            Buffer cos, Buffer sin, Buffer kvK, Buffer kvV, Buffer scores,
            Buffer probabilities, Buffer out, int position, int capacity,
            int qHeads, int kvHeads, int headDim, int ropeDims, boolean neox) throws Throwable {
        int tokens=position+1;
        MemorySegment rq=call.allocate(ValueLayout.ADDRESS,7);
        rq.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,q.address)); rq.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,cos.address));
        rq.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,sin.address)); rq.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,qHeads));
        rq.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,headDim)); rq.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,ropeDims));
        rq.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,neox?1:0));
        int qPairs=qHeads*(ropeDims/2); launchNoSync(ropeHeads,(qPairs+255)/256,256,rq,"cuLaunchKernel(rope-q-heads)");
        MemorySegment rk=call.allocate(ValueLayout.ADDRESS,7);
        rk.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,k.address)); rk.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,cos.address));
        rk.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,sin.address)); rk.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,kvHeads));
        rk.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,headDim)); rk.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,ropeDims));
        rk.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,neox?1:0));
        int kPairs=kvHeads*(ropeDims/2); launchNoSync(ropeHeads,(kPairs+255)/256,256,rk,"cuLaunchKernel(rope-k-heads)");
        MemorySegment ap=call.allocate(ValueLayout.ADDRESS,8);
        ap.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,k.address)); ap.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,v.address));
        ap.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,kvK.address)); ap.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,kvV.address));
        ap.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,position)); ap.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,capacity));
        ap.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,kvHeads)); ap.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
        launchNoSync(kvAppendHeadMajor,(kvHeads*headDim+255)/256,256,ap,"cuLaunchKernel(kv-append-headmajor)");
        MemorySegment qk=call.allocate(ValueLayout.ADDRESS,9);
        qk.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,q.address)); qk.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvK.address));
        qk.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,scores.address)); qk.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        qk.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,capacity)); qk.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,qHeads));
        qk.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,kvHeads)); qk.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
        qk.setAtIndex(ValueLayout.ADDRESS,8,scalarFloat(call,(float)(1.0/Math.sqrt(headDim))));
        int scoreCount=qHeads*tokens; launchNoSync(attentionQKGqa,(scoreCount+127)/128,128,qk,"cuLaunchKernel(attention-qk-gqa)");
        MemorySegment sm=call.allocate(ValueLayout.ADDRESS,4);
        sm.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,scores.address)); sm.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,probabilities.address));
        sm.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,qHeads)); sm.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        launchNoSync(softmaxRows,qHeads,256,sm,"cuLaunchKernel(softmax-rows)");
        MemorySegment av=call.allocate(ValueLayout.ADDRESS,8);
        av.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,probabilities.address)); av.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,kvV.address));
        av.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,out.address)); av.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
        av.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,capacity)); av.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,qHeads));
        av.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,kvHeads)); av.setAtIndex(ValueLayout.ADDRESS,7,scalarInt(call,headDim));
        int outCount=qHeads*headDim; launchNoSync(attentionVGqa,(outCount+255)/256,256,av,"cuLaunchKernel(attention-v-gqa)");
    }


    /** V6.32.0 row-wise LayerNorm candidate for Qwen3-VL. */
    public void visionLayerNormRowsNoSync(Buffer x, Buffer gamma, Buffer beta, Buffer out,
            int rows, int cols, float eps) {
        ensureOwner(x); ensureOwner(gamma); ensureOwner(beta); ensureOwner(out);
        if (rows <= 0 || cols <= 0 || x.bytes < (long)rows*cols*4L
                || gamma.bytes < (long)cols*4L || beta.bytes < (long)cols*4L
                || out.bytes < (long)rows*cols*4L) throw new IllegalArgumentException("vision LayerNorm shape mismatch");
        try (Arena call=Arena.ofConfined()) {
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,7);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,gamma.address));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,beta.address));
            p.setAtIndex(ValueLayout.ADDRESS,3,scalarLong(call,out.address));
            p.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,rows));
            p.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,cols));
            p.setAtIndex(ValueLayout.ADDRESS,6,scalarFloat(call,eps));
            launchNoSync(visionLayerNormRows,rows,256,p,"cuLaunchKernel(vision-layernorm-rows)");
        } catch(Throwable failure){ throw propagate(failure); }
    }

    /** V6.32.0 tanh-GELU candidate, in place. */
    public void visionGeluInPlaceNoSync(Buffer x, int elements) {
        ensureOwner(x);
        if(elements<=0||x.bytes<(long)elements*4L) throw new IllegalArgumentException("vision GELU shape mismatch");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,2);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarInt(call,elements));
            launchNoSync(visionGeluInPlace,(elements+255)/256,256,p,"cuLaunchKernel(vision-gelu)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /** V6.32.0 broadcast row bias, in place. */
    public void visionBiasRowsInPlaceNoSync(Buffer x, Buffer bias, int rows, int cols) {
        ensureOwner(x); ensureOwner(bias);
        int n=Math.multiplyExact(rows,cols);
        if(rows<=0||cols<=0||x.bytes<(long)n*4L||bias.bytes<(long)cols*4L)
            throw new IllegalArgumentException("vision bias rows shape mismatch");
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,4);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,x.address));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,bias.address));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,rows));
            p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,cols));
            launchNoSync(visionBiasRowsInPlace,(n+255)/256,256,p,"cuLaunchKernel(vision-bias-rows)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /** V6.32.0 fused-QKV spatial M-RoPE for Qwen3-VL. */
    public void visionMropeFusedQkvNoSync(Buffer qkv, Buffer freq, int hidden, int heads,
            int gridW, int gridH, int merge) {
        ensureOwner(qkv); ensureOwner(freq);
        if(hidden<=0||heads<=0||hidden%heads!=0||gridW<=0||gridH<=0||merge<=0)
            throw new IllegalArgumentException("vision M-RoPE geometry");
        int headDim=hidden/heads, half=headDim/2, tokens=Math.multiplyExact(gridW,gridH);
        if((headDim&1)!=0||freq.bytes<(long)half*4L||qkv.bytes<(long)tokens*hidden*3L*4L)
            throw new IllegalArgumentException("vision M-RoPE buffer mismatch");
        int tasks=Math.multiplyExact(Math.multiplyExact(tokens,heads),half);
        try(Arena call=Arena.ofConfined()){
            MemorySegment p=call.allocate(ValueLayout.ADDRESS,7);
            p.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,qkv.address));
            p.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,freq.address));
            p.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,hidden));
            p.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,heads));
            p.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,gridW));
            p.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,gridH));
            p.setAtIndex(ValueLayout.ADDRESS,6,scalarInt(call,merge));
            launchNoSync(visionMropeFusedQkv,(tasks+255)/256,256,p,"cuLaunchKernel(vision-mrope-fused-qkv)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    /**
     * V6.32.0 bidirectional Qwen3-VL attention. Scores/probabilities share one
     * buffer; all three kernels are queued on the same default stream.
     */
    public void visionAttentionFusedQkvNoSync(Buffer qkv, Buffer scoresInPlace, Buffer out,
            int tokens, int hidden, int heads) {
        ensureOwner(qkv); ensureOwner(scoresInPlace); ensureOwner(out);
        if(tokens<=0||hidden<=0||heads<=0||hidden%heads!=0)
            throw new IllegalArgumentException("vision attention geometry");
        int dim=hidden/heads, rows=Math.multiplyExact(tokens,heads);
        long qkvElems=(long)tokens*hidden*3L, scoreElems=(long)rows*tokens, outElems=(long)tokens*hidden;
        if(qkv.bytes<qkvElems*4L||scoresInPlace.bytes<scoreElems*4L||out.bytes<outElems*4L)
            throw new IllegalArgumentException("vision attention buffer mismatch");
        try(Arena call=Arena.ofConfined()){
            MemorySegment qk=call.allocate(ValueLayout.ADDRESS,6);
            qk.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,qkv.address));
            qk.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,scoresInPlace.address));
            qk.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,tokens));
            qk.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,hidden));
            qk.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,heads));
            qk.setAtIndex(ValueLayout.ADDRESS,5,scalarFloat(call,(float)(1.0/Math.sqrt(dim))));
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(visionAttentionQk,
                    (tokens+127)/128,rows,1,128,1,1,0,MemorySegment.NULL,qk,MemorySegment.NULL),
                    "cuLaunchKernel(vision-attention-qk)");

            MemorySegment sm=call.allocate(ValueLayout.ADDRESS,4);
            sm.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,scoresInPlace.address));
            sm.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,scoresInPlace.address));
            sm.setAtIndex(ValueLayout.ADDRESS,2,scalarInt(call,rows));
            sm.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
            launchNoSync(softmaxRows,rows,256,sm,"cuLaunchKernel(vision-attention-softmax)");

            MemorySegment av=call.allocate(ValueLayout.ADDRESS,6);
            av.setAtIndex(ValueLayout.ADDRESS,0,scalarLong(call,scoresInPlace.address));
            av.setAtIndex(ValueLayout.ADDRESS,1,scalarLong(call,qkv.address));
            av.setAtIndex(ValueLayout.ADDRESS,2,scalarLong(call,out.address));
            av.setAtIndex(ValueLayout.ADDRESS,3,scalarInt(call,tokens));
            av.setAtIndex(ValueLayout.ADDRESS,4,scalarInt(call,hidden));
            av.setAtIndex(ValueLayout.ADDRESS,5,scalarInt(call,heads));
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(visionAttentionV,
                    (dim+127)/128,rows,1,128,1,1,0,MemorySegment.NULL,av,MemorySegment.NULL),
                    "cuLaunchKernel(vision-attention-v)");
        }catch(Throwable failure){throw propagate(failure);}
    }

    public int argmax(Buffer input, int n, Buffer outIndex) {
        ensureOwner(input); ensureOwner(outIndex);
        if (n <= 0 || input.bytes < (long)n * Float.BYTES || outIndex.bytes < Integer.BYTES)
            throw new IllegalArgumentException("primitive argmax shape/buffer mismatch");
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 3);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, input.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, outIndex.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarInt(call, n));
            launch(argmax, 1, 256, params, "cuLaunchKernel(argmax)");
            MemorySegment host = call.allocate(ValueLayout.JAVA_INT);
            PhoenixCudaDriver.check((int) cuda.cuMemcpyDtoH.invokeExact(
                    host, outIndex.address, (long)Integer.BYTES), "cuMemcpyDtoH(argmax-index)");
            return host.get(ValueLayout.JAVA_INT, 0);
        } catch (Throwable failure) { throw propagate(failure); }
    }

    private void launch1D4(MemorySegment kernel, Buffer a, Buffer b, Buffer out, int n, String op) {
        ensureOwner(a); ensureOwner(b); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 4);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, a.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, b.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, n));
            launch(kernel, (n + 255) / 256, 256, params, op);
        }
    }

    private void launch1D4NoSync(MemorySegment kernel, Buffer a, Buffer b, Buffer out, int n, String op) {
        ensureOwner(a); ensureOwner(b); ensureOwner(out);
        try (Arena call = Arena.ofConfined()) {
            MemorySegment params = call.allocate(ValueLayout.ADDRESS, 4);
            params.setAtIndex(ValueLayout.ADDRESS, 0, scalarLong(call, a.address));
            params.setAtIndex(ValueLayout.ADDRESS, 1, scalarLong(call, b.address));
            params.setAtIndex(ValueLayout.ADDRESS, 2, scalarLong(call, out.address));
            params.setAtIndex(ValueLayout.ADDRESS, 3, scalarInt(call, n));
            try { launchNoSync(kernel, (n + 255) / 256, 256, params, op); }
            catch (Throwable failure) { throw propagate(failure); }
        }
    }

    private void launchNoSync(MemorySegment kernel, int grid, int block, MemorySegment params, String op) throws Throwable {
        PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                grid, 1, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL), op);
    }

    private void launch(MemorySegment kernel, int grid, int block, MemorySegment params, String op) {
        try {
            PhoenixCudaDriver.check((int) cuda.cuLaunchKernel.invokeExact(kernel,
                    grid, 1, 1, block, 1, 1, 0, MemorySegment.NULL, params, MemorySegment.NULL), op);
            PhoenixCudaDriver.check((int) cuda.cuCtxSynchronize.invokeExact(), "cuCtxSynchronize(primitives)");
        } catch (Throwable failure) { throw propagate(failure); }
    }

    private MemorySegment function(Arena call, String name) throws Throwable {
        MemorySegment out = call.allocate(ValueLayout.ADDRESS);
        PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(
                out, module, call.allocateFrom(name)), "cuModuleGetFunction(" + name + ")");
        return out.get(ValueLayout.ADDRESS, 0);
    }

    private static void validateExternalF32(PhoenixCudaBuffer buffer, int elements) {
        if (buffer == null || !buffer.resident()) throw new IllegalArgumentException("CUDA external buffer unavailable");
        long bytes = Math.multiplyExact((long) elements, Float.BYTES);
        if (elements <= 0 || buffer.byteSize() < bytes) throw new IllegalArgumentException("CUDA external buffer too small");
    }

    private void ensureOwner(Buffer buffer) {
        ensureOpen();
        if (buffer == null || buffer.owner != this || buffer.closed) {
            throw new IllegalArgumentException("CUDA primitive buffer belongs to another/closed session");
        }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CUDA primitive session closed");
        try { PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(primitives)"); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    private void free(long address) {
        if (address == 0 || closed) return;
        try { ensureOpen(); PhoenixCudaDriver.check((int) cuda.cuMemFree.invokeExact(address), "cuMemFree(primitive)"); }
        catch (Throwable failure) { throw propagate(failure); }
    }

    private static MemorySegment addressParams(Arena a, int count) {
        return a.allocate(Math.multiplyExact(ValueLayout.ADDRESS.byteSize(), (long)count), ValueLayout.ADDRESS.byteAlignment());
    }
    private static MemorySegment scalarLong(Arena a, long v) { MemorySegment p=a.allocate(ValueLayout.JAVA_LONG); p.set(ValueLayout.JAVA_LONG,0,v); return p; }
    private static MemorySegment scalarInt(Arena a, int v) { MemorySegment p=a.allocate(ValueLayout.JAVA_INT); p.set(ValueLayout.JAVA_INT,0,v); return p; }
    private static MemorySegment scalarFloat(Arena a, float v) { MemorySegment p=a.allocate(ValueLayout.JAVA_FLOAT); p.set(ValueLayout.JAVA_FLOAT,0,v); return p; }
    private static RuntimeException propagate(Throwable t) { return t instanceof RuntimeException r ? r : new IllegalStateException(t); }

    @Override public synchronized void close() {
        if (closed) return;
        Throwable destroyFailure = null;
        try {
            try { PhoenixCudaDriver.check((int) cuda.cuCtxSetCurrent.invokeExact(context), "cuCtxSetCurrent(primitives-close)"); }
            catch (Throwable ignored) { }
            try { if (module != null && module != MemorySegment.NULL) cuda.cuModuleUnload.invokeExact(module); }
            catch (Throwable ignored) { }
            if (ownsContext) {
                try { if (context != null && context != MemorySegment.NULL) PhoenixCudaDriver.check((int) cuda.cuCtxDestroy.invokeExact(context), "cuCtxDestroy(primitives)"); }
                catch (Throwable t) { destroyFailure = t; }
            }
        } finally {
            closed = true; arena.close(); if (ownsDriver) cuda.close();
        }
        if (destroyFailure != null) throw propagate(destroyFailure);
    }

    private static final class HotResidualParams {
        final MemorySegment params, a, b, out, count;
        HotResidualParams(Arena arena) {
            params = arena.allocate(ValueLayout.ADDRESS, 4);
            a = arena.allocate(ValueLayout.JAVA_LONG);
            b = arena.allocate(ValueLayout.JAVA_LONG);
            out = arena.allocate(ValueLayout.JAVA_LONG);
            count = arena.allocate(ValueLayout.JAVA_INT);
            params.setAtIndex(ValueLayout.ADDRESS, 0, a);
            params.setAtIndex(ValueLayout.ADDRESS, 1, b);
            params.setAtIndex(ValueLayout.ADDRESS, 2, out);
            params.setAtIndex(ValueLayout.ADDRESS, 3, count);
        }
        void set(long aAddress, long bAddress, long outAddress, int elements) {
            a.set(ValueLayout.JAVA_LONG, 0, aAddress);
            b.set(ValueLayout.JAVA_LONG, 0, bAddress);
            out.set(ValueLayout.JAVA_LONG, 0, outAddress);
            count.set(ValueLayout.JAVA_INT, 0, elements);
        }
    }

    private static final class HotRmsNormParams {
        final MemorySegment params, x, weight, out, count, eps;
        HotRmsNormParams(Arena arena) {
            params = arena.allocate(ValueLayout.ADDRESS, 5);
            x = arena.allocate(ValueLayout.JAVA_LONG);
            weight = arena.allocate(ValueLayout.JAVA_LONG);
            out = arena.allocate(ValueLayout.JAVA_LONG);
            count = arena.allocate(ValueLayout.JAVA_INT);
            eps = arena.allocate(ValueLayout.JAVA_FLOAT);
            params.setAtIndex(ValueLayout.ADDRESS, 0, x);
            params.setAtIndex(ValueLayout.ADDRESS, 1, weight);
            params.setAtIndex(ValueLayout.ADDRESS, 2, out);
            params.setAtIndex(ValueLayout.ADDRESS, 3, count);
            params.setAtIndex(ValueLayout.ADDRESS, 4, eps);
        }
        void set(long xAddress, long weightAddress, long outAddress, int elements, float epsilon) {
            x.set(ValueLayout.JAVA_LONG, 0, xAddress);
            weight.set(ValueLayout.JAVA_LONG, 0, weightAddress);
            out.set(ValueLayout.JAVA_LONG, 0, outAddress);
            count.set(ValueLayout.JAVA_INT, 0, elements);
            eps.set(ValueLayout.JAVA_FLOAT, 0, epsilon);
        }
    }

    public static final class Buffer implements AutoCloseable {
        private final PhoenixCudaF32Primitives owner;
        private long address;
        private final long bytes;
        private final boolean owned;
        private boolean closed;
        private Buffer(PhoenixCudaF32Primitives owner, long address, long bytes) { this(owner,address,bytes,true); }
        private Buffer(PhoenixCudaF32Primitives owner, long address, long bytes, boolean owned) { this.owner=owner; this.address=address; this.bytes=bytes; this.owned=owned; }
        public long byteSize() { return bytes; }
        public long deviceAddress() {
            if (closed || address == 0L) throw new IllegalStateException("CUDA primitive buffer is closed");
            return address;
        }
        @Override public void close() { if (closed) return; long a=address; address=0; closed=true; if(owned) owner.free(a); }
    }
}
