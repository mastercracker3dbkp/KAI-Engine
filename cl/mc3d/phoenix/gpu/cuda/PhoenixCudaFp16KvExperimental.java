package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * Opt-in sidecar PTX for FP16 KV experiments. Nothing here is loaded by the
 * production F32 path. The F32 owner holds the CUDA context and its lifetime.
 * CUDA operations are ordered on the existing default stream (no JNI).
 */
public final class PhoenixCudaFp16KvExperimental implements AutoCloseable {
    private static final String PTX = """
.version 6.5
.target sm_70
.address_size 64

.visible .entry kai_fp16_pack(
    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_elements)
{
    .reg .pred %p<2>; .reg .b32 %r<7>; .reg .b64 %rd<8>;
    .reg .b16 %h<2>; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[p_src]; ld.param.u64 %rd2,[p_dst]; ld.param.u32 %r1,[p_elements];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
    mad.lo.u32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra PACK_DONE;
    mul.wide.u32 %rd3,%r5,4; mul.wide.u32 %rd4,%r5,2;
    add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4;
    ld.global.f32 %f1,[%rd5]; cvt.rn.f16.f32 %h1,%f1; st.global.b16 [%rd6],%h1;
PACK_DONE: ret;
}

.visible .entry kai_fp16_unpack(
    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_elements)
{
    .reg .pred %p<2>; .reg .b32 %r<7>; .reg .b64 %rd<8>;
    .reg .b16 %h<2>; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[p_src]; ld.param.u64 %rd2,[p_dst]; ld.param.u32 %r1,[p_elements];
    mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
    mad.lo.u32 %r5,%r2,%r3,%r4; setp.ge.u32 %p1,%r5,%r1; @%p1 bra UNPACK_DONE;
    mul.wide.u32 %rd3,%r5,2; mul.wide.u32 %rd4,%r5,4;
    add.u64 %rd5,%rd1,%rd3; add.u64 %rd6,%rd2,%rd4;
    ld.global.b16 %h1,[%rd5]; cvt.f32.f16 %f1,%h1; st.global.f32 [%rd6],%f1;
UNPACK_DONE: ret;
}

// Source [batch][kvHeads][dim], destination [kvHeads][capacity][dim].
.visible .entry kai_fp16_kv_append_batch(
    .param .u64 p_srcK,.param .u64 p_srcV,.param .u64 p_dstK,.param .u64 p_dstV,
    .param .u32 p_start,.param .u32 p_batch,.param .u32 p_capacity,
    .param .u32 p_kvheads,.param .u32 p_dim)
{
    .reg .pred %p<2>; .reg .b32 %r<22>; .reg .b64 %rd<15>;
    .reg .b16 %h<3>; .reg .f32 %f<3>;
    ld.param.u64 %rd1,[p_srcK]; ld.param.u64 %rd2,[p_srcV];
    ld.param.u64 %rd3,[p_dstK]; ld.param.u64 %rd4,[p_dstV];
    ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch];
    ld.param.u32 %r3,[p_capacity]; ld.param.u32 %r4,[p_kvheads]; ld.param.u32 %r5,[p_dim];
    mov.u32 %r6,%ctaid.x; mov.u32 %r7,%ntid.x; mov.u32 %r8,%tid.x;
    mad.lo.u32 %r9,%r6,%r7,%r8;
    mul.lo.u32 %r10,%r2,%r4; mul.lo.u32 %r10,%r10,%r5;
    setp.ge.u32 %p1,%r9,%r10; @%p1 bra KV_APPEND_DONE;
    mul.lo.u32 %r11,%r4,%r5; div.u32 %r12,%r9,%r11;
    rem.u32 %r13,%r9,%r11; div.u32 %r14,%r13,%r5; rem.u32 %r15,%r13,%r5;
    mul.lo.u32 %r16,%r14,%r3; add.u32 %r16,%r16,%r1;
    add.u32 %r16,%r16,%r12; mul.lo.u32 %r16,%r16,%r5; add.u32 %r16,%r16,%r15;
    mul.wide.u32 %rd5,%r9,4; mul.wide.u32 %rd6,%r16,2;
    add.u64 %rd7,%rd1,%rd5; add.u64 %rd8,%rd2,%rd5;
    add.u64 %rd9,%rd3,%rd6; add.u64 %rd10,%rd4,%rd6;
    ld.global.f32 %f1,[%rd7]; ld.global.f32 %f2,[%rd8];
    cvt.rn.f16.f32 %h1,%f1; cvt.rn.f16.f32 %h2,%f2;
    st.global.b16 [%rd9],%h1; st.global.b16 [%rd10],%h2;
KV_APPEND_DONE: ret;
}


// v6.54.44: causal online-softmax GQA, FP16 K/V and FP32 accumulation.
// Fuses QK, softmax and P*V; never materializes [batch,heads,capacity]
// matrices. One 128-thread CTA per query/head, input Q/K must be RoPE-ready.
// This is an experimental scalar CUDA reference, NOT a tensor-core optimized
// kernel. Iteration 5 must benchmark/approve before runtime selection.
.shared .align 4 .b8 flash_gqa_scratch[512];
.visible .entry kai_f16_flash_gqa(
    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache, .param .u64 p_out,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim, .param .f32 p_scale)
{
    .reg .pred %p<7>; .reg .b32 %r<31>; .reg .b64 %rd<22>;
    .reg .b16 %h<3>; .reg .f32 %f<21>;
    ld.param.u64 %rd1,[p_q]; ld.param.u64 %rd2,[p_kcache];
    ld.param.u64 %rd3,[p_vcache]; ld.param.u64 %rd4,[p_out];
    ld.param.u32 %r1,[p_start]; ld.param.u32 %r2,[p_batch];
    ld.param.u32 %r3,[p_capacity]; ld.param.u32 %r4,[p_qheads];
    ld.param.u32 %r5,[p_kvheads]; ld.param.u32 %r6,[p_dim];
    ld.param.f32 %f15,[p_scale];
    mov.u32 %r7,%ctaid.x; mov.u32 %r8,%tid.x;
    // Caller requires exactly headDim=128, and blockDim=128.
    div.u32 %r9,%r7,%r4; rem.u32 %r10,%r7,%r4;
    div.u32 %r11,%r4,%r5; div.u32 %r12,%r10,%r11;
    mul.lo.u32 %r13,%r7,%r6; add.u32 %r13,%r13,%r8;
    mul.wide.u32 %rd5,%r13,4; add.u64 %rd6,%rd1,%rd5;
    ld.global.f32 %f1,[%rd6];
    mov.f32 %f2,0f00000000;   // output accumulator
    mov.f32 %f3,0f00000000;   // online softmax denominator
    mov.f32 %f4,0fFF7FFFFF;   // running maximum
    mov.u32 %r14,0;
    add.u32 %r15,%r1,%r9;     // last visible physical KV position
    mov.u64 %rd7,flash_gqa_scratch;
    mul.wide.u32 %rd8,%r8,4; add.u64 %rd9,%rd7,%rd8;
FLASH_KV_LOOP:
    setp.gt.u32 %p1,%r14,%r15; @%p1 bra FLASH_DONE;
    mul.lo.u32 %r16,%r12,%r3; add.u32 %r16,%r16,%r14;
    mul.lo.u32 %r16,%r16,%r6; add.u32 %r16,%r16,%r8;
    mul.wide.u32 %rd10,%r16,2;
    add.u64 %rd11,%rd2,%rd10; ld.global.b16 %h1,[%rd11];
    cvt.f32.f16 %f5,%h1;
    mul.f32 %f6,%f1,%f5; st.shared.f32 [%rd9],%f6;
    bar.sync 0;
    mov.u32 %r17,64;
FLASH_DOT_REDUCE:
    setp.eq.u32 %p2,%r17,0; @%p2 bra FLASH_DOT_READY;
    setp.ge.u32 %p3,%r8,%r17; @%p3 bra FLASH_DOT_SKIP;
    add.u32 %r18,%r8,%r17;
    mul.wide.u32 %rd12,%r18,4; add.u64 %rd13,%rd7,%rd12;
    ld.shared.f32 %f7,[%rd9]; ld.shared.f32 %f8,[%rd13];
    add.f32 %f7,%f7,%f8; st.shared.f32 [%rd9],%f7;
FLASH_DOT_SKIP:
    bar.sync 0; shr.u32 %r17,%r17,1; bra FLASH_DOT_REDUCE;
FLASH_DOT_READY:
    ld.shared.f32 %f9,[%rd7]; mul.f32 %f9,%f9,%f15;
    max.f32 %f10,%f4,%f9;
    sub.f32 %f11,%f4,%f10; mul.f32 %f11,%f11,0f3FB8AA3B;
    ex2.approx.f32 %f12,%f11;  // old-mass rescale
    sub.f32 %f13,%f9,%f10; mul.f32 %f13,%f13,0f3FB8AA3B;
    ex2.approx.f32 %f14,%f13;  // current weight
    mul.f32 %f3,%f3,%f12; add.f32 %f3,%f3,%f14;
    add.u64 %rd14,%rd3,%rd10; ld.global.b16 %h2,[%rd14];
    cvt.f32.f16 %f16,%h2;
    mul.f32 %f2,%f2,%f12;
    fma.rn.f32 %f2,%f14,%f16,%f2;
    mov.f32 %f4,%f10;
    add.u32 %r14,%r14,1;
    bra FLASH_KV_LOOP;
FLASH_DONE:
    div.rn.f32 %f17,%f2,%f3;
    add.u64 %rd15,%rd4,%rd5; st.global.f32 [%rd15],%f17;
    ret;
}

// v6.54.45: independent FP16-KV tiled matrix QK + softmax + P*V pipeline.
.visible .entry kai_attention_qk_gqa_prefill_f16(
    .param .u64 p_q, .param .u64 p_kcache, .param .u64 p_scores,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim, .param .f32 p_scale)
{
    .reg .pred %p<4>; .reg .b32 %r<28>; .reg .b64 %rd<18>; .reg .f32 %f<5>; .reg .b16 %h<2>;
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
    add.u32 %r23,%r20,%r22; add.u32 %r24,%r21,%r22; mul.wide.u32 %rd4,%r23,4; mul.wide.u32 %rd5,%r24,2;
    add.u64 %rd6,%rd1,%rd4; add.u64 %rd7,%rd2,%rd5; ld.global.f32 %f2,[%rd6]; ld.global.b16 %h1,[%rd7]; cvt.f32.f16 %f3,%h1;
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r22,%r22,1; bra GQPB_LOOP;
GQPB_STORE: mul.f32 %f1,%f1,%f4; mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GQPB_DONE: ret;
}

.shared .align 4 .b8 softmax_rows_shared[1024];
.visible .entry kai_softmax_rows_causal_fp16cache(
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

.visible .entry kai_attention_v_gqa_prefill_f16(
    .param .u64 p_prob, .param .u64 p_vcache, .param .u64 p_out,
    .param .u32 p_start, .param .u32 p_batch, .param .u32 p_capacity,
    .param .u32 p_qheads, .param .u32 p_kvheads, .param .u32 p_dim)
{
    .reg .pred %p<3>; .reg .b32 %r<28>; .reg .b64 %rd<18>; .reg .f32 %f<4>; .reg .b16 %h<2>;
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
    mul.lo.u32 %r24,%r22,%r6; add.u32 %r24,%r21,%r24; mul.wide.u32 %rd6,%r24,2; add.u64 %rd7,%rd2,%rd6; ld.global.b16 %h1,[%rd7]; cvt.f32.f16 %f3,%h1;
    fma.rn.f32 %f1,%f2,%f3,%f1; add.u32 %r22,%r22,1; bra GAVB_LOOP;
GAVB_STORE: mul.wide.u32 %rd8,%r10,4; add.u64 %rd9,%rd3,%rd8; st.global.f32 [%rd9],%f1;
GAVB_DONE: ret;
}

""";

    private final PhoenixCudaF32Primitives owner;
    private final PhoenixCudaDriver driver;
    private final MemorySegment context;
    private final MemorySegment module;
    private final MemorySegment pack,unpack,append,flash,matrixQk,matrixSoftmax,matrixAv;
    private boolean closed;

    public static PhoenixCudaFp16KvExperimental open(PhoenixCudaF32Primitives owner) {
        return new PhoenixCudaFp16KvExperimental(owner);
    }
    private PhoenixCudaFp16KvExperimental(PhoenixCudaF32Primitives owner) {
        if(owner==null)throw new IllegalArgumentException("CUDA owner");
        this.owner=owner;
        this.driver=owner.experimentalDriver();
        this.context=owner.experimentalContext();
        MemorySegment mod=MemorySegment.NULL;
        try(Arena a=Arena.ofConfined()){
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(fp16)");
            byte[] bytes=(PTX+"\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment source=a.allocate(bytes.length,1);
            MemorySegment.copy(bytes,0,source,ValueLayout.JAVA_BYTE,0,bytes.length);
            MemorySegment out=a.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int)driver.cuModuleLoadData.invokeExact(out,source),"cuModuleLoadData(fp16-sidecar)");
            mod=out.get(ValueLayout.ADDRESS,0);
            pack=function(a,mod,"kai_fp16_pack");
            unpack=function(a,mod,"kai_fp16_unpack");
            append=function(a,mod,"kai_fp16_kv_append_batch");
            flash=function(a,mod,"kai_f16_flash_gqa");
            matrixQk=function(a,mod,"kai_attention_qk_gqa_prefill_f16");
            matrixSoftmax=function(a,mod,"kai_softmax_rows_causal_fp16cache");
            matrixAv=function(a,mod,"kai_attention_v_gqa_prefill_f16");
        }catch(Throwable e){
            if(mod!=MemorySegment.NULL)try{PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(mod),"cuModuleUnload(fp16-open-fail)");}catch(Throwable ignored){}
            throw new IllegalStateException("Experimental FP16 PTX unavailable; F32 unchanged",e);
        }
        module=mod;
    }
    private MemorySegment function(Arena a,MemorySegment mod,String name)throws Throwable {
        MemorySegment out=a.allocate(ValueLayout.ADDRESS);
        byte[] symbol=(name+"\0").getBytes(StandardCharsets.US_ASCII);
        MemorySegment chars=a.allocate(symbol.length,1);
        MemorySegment.copy(symbol,0,chars,ValueLayout.JAVA_BYTE,0,symbol.length);
        PhoenixCudaDriver.check((int)driver.cuModuleGetFunction.invokeExact(out,mod,chars),"cuModuleGetFunction("+name+")");
        return out.get(ValueLayout.ADDRESS,0);
    }
    public PhoenixCudaF32Primitives.Buffer allocateKvHalf(int kvHeads,int capacity,int dim){
        if(kvHeads<=0||capacity<=0||dim<=0)throw new IllegalArgumentException("KV shape");
        return owner.allocateBytes(Math.multiplyExact(Math.multiplyExact((long)kvHeads,capacity),dim)*Short.BYTES);
    }
    public void packFloats(PhoenixCudaF32Primitives.Buffer src,PhoenixCudaF32Primitives.Buffer dst,int elements){
        verify(src,dst,elements,4,2);launch1(pack,src,dst,elements,"fp16-pack");
    }
    public void unpackFloats(PhoenixCudaF32Primitives.Buffer src,PhoenixCudaF32Primitives.Buffer dst,int elements){
        verify(src,dst,elements,2,4);launch1(unpack,src,dst,elements,"fp16-unpack");
    }
    private void verify(PhoenixCudaF32Primitives.Buffer src,PhoenixCudaF32Primitives.Buffer dst,int n,int a,int b){
        if(closed||n<=0||src==null||dst==null||src.byteSize()<(long)n*a||dst.byteSize()<(long)n*b)
            throw new IllegalArgumentException("experimental FP16 buffer geometry");
    }
    public void appendBatch(PhoenixCudaF32Primitives.Buffer k,PhoenixCudaF32Primitives.Buffer v,
            PhoenixCudaF32Primitives.Buffer destK,PhoenixCudaF32Primitives.Buffer destV,
            int start,int batch,int capacity,int kvHeads,int dim){
        if(closed||start<0||batch<=0||capacity<start+batch||kvHeads<=0||dim<=0)throw new IllegalArgumentException("FP16 append geometry");
        long source=Math.multiplyExact(Math.multiplyExact((long)batch,kvHeads),dim)*Float.BYTES;
        long dest=Math.multiplyExact(Math.multiplyExact((long)capacity,kvHeads),dim)*Short.BYTES;
        if(k.byteSize()<source||v.byteSize()<source||destK.byteSize()<dest||destV.byteSize()<dest)
            throw new IllegalArgumentException("FP16 append buffers");
        try(Arena a=Arena.ofConfined()){
            MemorySegment p=a.allocate(ValueLayout.ADDRESS.byteSize()*9L,ValueLayout.ADDRESS.byteAlignment());
            p.setAtIndex(ValueLayout.ADDRESS,0,u64(a,k.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,1,u64(a,v.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,2,u64(a,destK.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,3,u64(a,destV.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,4,u32(a,start));
            p.setAtIndex(ValueLayout.ADDRESS,5,u32(a,batch));
            p.setAtIndex(ValueLayout.ADDRESS,6,u32(a,capacity));
            p.setAtIndex(ValueLayout.ADDRESS,7,u32(a,kvHeads));
            p.setAtIndex(ValueLayout.ADDRESS,8,u32(a,dim));
            int count=Math.multiplyExact(Math.multiplyExact(batch,kvHeads),dim);
            launch(append,(count+255)/256,256,p,"fp16-kv-append");
        }
    }
    /**
     * Experimental Flash-style attention with exact causal mask and FP32 online
     * softmax/accumulation. No QK/probability matrices are allocated. Q/K must
     * already have their correct M-RoPE positions applied by the caller.
     */
    public void flashCausalGqa(PhoenixCudaF32Primitives.Buffer query,
            PhoenixCudaF32Primitives.Buffer kvK, PhoenixCudaF32Primitives.Buffer kvV,
            PhoenixCudaF32Primitives.Buffer output,int start,int batch,int capacity,
            int qHeads,int kvHeads,int headDim) {
        if(closed||headDim!=128||qHeads<=0||kvHeads<=0||qHeads%kvHeads!=0
                ||start<0||batch<=0||start+batch>capacity)
            throw new IllegalArgumentException("experimental Flash geometry: headDim=128, GQA, causal");
        long qBytes=Math.multiplyExact(Math.multiplyExact((long)batch,qHeads),headDim)*Float.BYTES;
        long kvBytes=Math.multiplyExact(Math.multiplyExact((long)capacity,kvHeads),headDim)*Short.BYTES;
        if(query.byteSize()<qBytes||output.byteSize()<qBytes||kvK.byteSize()<kvBytes||kvV.byteSize()<kvBytes)
            throw new IllegalArgumentException("experimental Flash buffer size");
        try(Arena a=Arena.ofConfined()){
            MemorySegment p=a.allocate(ValueLayout.ADDRESS.byteSize()*11L,ValueLayout.ADDRESS.byteAlignment());
            p.setAtIndex(ValueLayout.ADDRESS,0,u64(a,query.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,1,u64(a,kvK.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,2,u64(a,kvV.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,3,u64(a,output.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,4,u32(a,start));
            p.setAtIndex(ValueLayout.ADDRESS,5,u32(a,batch));
            p.setAtIndex(ValueLayout.ADDRESS,6,u32(a,capacity));
            p.setAtIndex(ValueLayout.ADDRESS,7,u32(a,qHeads));
            p.setAtIndex(ValueLayout.ADDRESS,8,u32(a,kvHeads));
            p.setAtIndex(ValueLayout.ADDRESS,9,u32(a,headDim));
            p.setAtIndex(ValueLayout.ADDRESS,10,f32(a,(float)(1.0/Math.sqrt(headDim))));
            int grid=Math.multiplyExact(batch,qHeads);
            launch(flash,grid,128,p,"fp16-flash-gqa");
        }
    }

    /**
     * v6.54.45: matrix-based alternative to the scalar experimental Flash
     * candidate. Causal QK tiles, row softmax and P*V use an FP16 KV cache.
     * Caller pre-applies M-RoPE to query/key and performs a contiguous append.
     * In v6.54.48 this kernel can also serve the physically certified GPU-primary
     * FP16 KV path; the independent A/B probe remains available.
     */
    public void matrixCausalGqa(PhoenixCudaF32Primitives.Buffer query,
            PhoenixCudaF32Primitives.Buffer kvK,PhoenixCudaF32Primitives.Buffer kvV,
            PhoenixCudaF32Primitives.Buffer scores,PhoenixCudaF32Primitives.Buffer probabilities,
            PhoenixCudaF32Primitives.Buffer output,int start,int batch,int capacity,
            int qHeads,int kvHeads,int headDim) {
        if(closed||start<0||batch<=0||capacity<start+batch||qHeads<=0||kvHeads<=0
                ||qHeads%kvHeads!=0||headDim<=0)
            throw new IllegalArgumentException("matrix GQA prefill geometry");
        long rows=(long)batch*qHeads,points=Math.multiplyExact(rows,headDim);
        long scoreCount=Math.multiplyExact(rows,capacity);
        long cacheCount=Math.multiplyExact(Math.multiplyExact((long)capacity,kvHeads),headDim);
        if(query.byteSize()<points*Float.BYTES||output.byteSize()<points*Float.BYTES
                ||kvK.byteSize()<cacheCount*Short.BYTES||kvV.byteSize()<cacheCount*Short.BYTES
                ||scores.byteSize()<scoreCount*Float.BYTES||probabilities.byteSize()<scoreCount*Float.BYTES)
            throw new IllegalArgumentException("matrix GQA buffers");
        if(scoreCount>Integer.MAX_VALUE||points>Integer.MAX_VALUE||rows>Integer.MAX_VALUE)
            throw new IllegalArgumentException("matrix prefill too large; use microbatches");
        try(Arena a=Arena.ofConfined()){
            MemorySegment qk=a.allocate(ValueLayout.ADDRESS.byteSize()*10L,ValueLayout.ADDRESS.byteAlignment());
            qk.setAtIndex(ValueLayout.ADDRESS,0,u64(a,query.deviceAddress()));
            qk.setAtIndex(ValueLayout.ADDRESS,1,u64(a,kvK.deviceAddress()));
            qk.setAtIndex(ValueLayout.ADDRESS,2,u64(a,scores.deviceAddress()));
            qk.setAtIndex(ValueLayout.ADDRESS,3,u32(a,start));
            qk.setAtIndex(ValueLayout.ADDRESS,4,u32(a,batch));
            qk.setAtIndex(ValueLayout.ADDRESS,5,u32(a,capacity));
            qk.setAtIndex(ValueLayout.ADDRESS,6,u32(a,qHeads));
            qk.setAtIndex(ValueLayout.ADDRESS,7,u32(a,kvHeads));
            qk.setAtIndex(ValueLayout.ADDRESS,8,u32(a,headDim));
            qk.setAtIndex(ValueLayout.ADDRESS,9,f32(a,(float)(1.0/Math.sqrt(headDim))));
            launch(matrixQk,(int)((scoreCount+255)/256),256,qk,"fp16-matrix-qk");

            MemorySegment sm=a.allocate(ValueLayout.ADDRESS.byteSize()*6L,ValueLayout.ADDRESS.byteAlignment());
            sm.setAtIndex(ValueLayout.ADDRESS,0,u64(a,scores.deviceAddress()));
            sm.setAtIndex(ValueLayout.ADDRESS,1,u64(a,probabilities.deviceAddress()));
            sm.setAtIndex(ValueLayout.ADDRESS,2,u32(a,start));
            sm.setAtIndex(ValueLayout.ADDRESS,3,u32(a,batch));
            sm.setAtIndex(ValueLayout.ADDRESS,4,u32(a,qHeads));
            sm.setAtIndex(ValueLayout.ADDRESS,5,u32(a,capacity));
            launch(matrixSoftmax,(int)rows,256,sm,"fp16-matrix-softmax");

            MemorySegment av=a.allocate(ValueLayout.ADDRESS.byteSize()*9L,ValueLayout.ADDRESS.byteAlignment());
            av.setAtIndex(ValueLayout.ADDRESS,0,u64(a,probabilities.deviceAddress()));
            av.setAtIndex(ValueLayout.ADDRESS,1,u64(a,kvV.deviceAddress()));
            av.setAtIndex(ValueLayout.ADDRESS,2,u64(a,output.deviceAddress()));
            av.setAtIndex(ValueLayout.ADDRESS,3,u32(a,start));
            av.setAtIndex(ValueLayout.ADDRESS,4,u32(a,batch));
            av.setAtIndex(ValueLayout.ADDRESS,5,u32(a,capacity));
            av.setAtIndex(ValueLayout.ADDRESS,6,u32(a,qHeads));
            av.setAtIndex(ValueLayout.ADDRESS,7,u32(a,kvHeads));
            av.setAtIndex(ValueLayout.ADDRESS,8,u32(a,headDim));
            launch(matrixAv,(int)((points+255)/256),256,av,"fp16-matrix-pv");
        }
    }

    private void launch1(MemorySegment kernel,PhoenixCudaF32Primitives.Buffer src,
            PhoenixCudaF32Primitives.Buffer dst,int elements,String label){
        try(Arena a=Arena.ofConfined()){
            MemorySegment p=a.allocate(ValueLayout.ADDRESS.byteSize()*3L,ValueLayout.ADDRESS.byteAlignment());
            p.setAtIndex(ValueLayout.ADDRESS,0,u64(a,src.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,1,u64(a,dst.deviceAddress()));
            p.setAtIndex(ValueLayout.ADDRESS,2,u32(a,elements));
            launch(kernel,(elements+255)/256,256,p,label);
        }
    }
    void launch(MemorySegment kernel,int grid,int block,MemorySegment params,String label){
        if(closed)throw new IllegalStateException("FP16 sidecar closed");
        try{
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(fp16-dispatch)");
            PhoenixCudaDriver.check((int)driver.cuLaunchKernel.invokeExact(kernel,grid,1,1,block,1,1,
                    0,MemorySegment.NULL,params,MemorySegment.NULL),"cuLaunchKernel("+label+")");
        }catch(Throwable failure){throw new IllegalStateException("FP16 kernel dispatch failed",failure);}
    }
    private static MemorySegment u64(Arena a,long value){MemorySegment m=a.allocate(ValueLayout.JAVA_LONG);m.set(ValueLayout.JAVA_LONG,0,value);return m;}
    private static MemorySegment u32(Arena a,int value){MemorySegment m=a.allocate(ValueLayout.JAVA_INT);m.set(ValueLayout.JAVA_INT,0,value);return m;}
    static MemorySegment f32(Arena a,float value){MemorySegment m=a.allocate(ValueLayout.JAVA_FLOAT);m.set(ValueLayout.JAVA_FLOAT,0,value);return m;}
    @Override public void close(){
        if(closed)return;
        closed=true;
        try{
            PhoenixCudaDriver.check((int)driver.cuCtxSetCurrent.invokeExact(context),"cuCtxSetCurrent(fp16-close)");
            PhoenixCudaDriver.check((int)driver.cuModuleUnload.invokeExact(module),"cuModuleUnload(fp16-close)");
        }catch(Throwable e){throw new IllegalStateException("FP16 module unload failed",e);}
    }
}
