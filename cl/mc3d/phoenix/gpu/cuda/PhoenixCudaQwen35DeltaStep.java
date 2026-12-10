package cl.mc3d.phoenix.gpu.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * Isolated, opt-in, one-token CUDA Gated DeltaNet recurrence prototype.
 *
 * This is NOT the complete Qwen3.5 decoder. The caller supplies already
 * projected Q/K/V, beta=sigmoid(b) and logDecay<=0. Q and K are normalized on
 * the host, while the persistent [valueHead][keyDim][valueDim] state remains in
 * VRAM and is updated by a CUDA PTX kernel. The kernel has no shared writes:
 * each lane owns exactly one (valueHead, valueDimension) column of state.
 *
 * This class borrows the certified MatVec session/context; neither owns nor
 * closes it. Qwen3-VL production inference never calls this experimental API.
 * A physical CUDA comparison is required before integrating into a decoder.
 */
public final class PhoenixCudaQwen35DeltaStep implements AutoCloseable {
    private static final String PTX = """
.version 6.4
.target sm_50
.address_size 64

.visible .entry kai_qwen35_delta_step_f32(
    .param .u64 p_state, .param .u64 p_q, .param .u64 p_k,
    .param .u64 p_v, .param .u64 p_decay, .param .u64 p_beta,
    .param .u64 p_out, .param .u32 p_keydim, .param .u32 p_valdim,
    .param .u32 p_vheads, .param .u32 p_group)
{
    .reg .pred %p<3>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd1,[p_state];
    ld.param.u64 %rd2,[p_q];
    ld.param.u64 %rd3,[p_k];
    ld.param.u64 %rd4,[p_v];
    ld.param.u64 %rd5,[p_decay];
    ld.param.u64 %rd6,[p_beta];
    ld.param.u64 %rd7,[p_out];
    ld.param.u32 %r1,[p_keydim];
    ld.param.u32 %r2,[p_valdim];
    ld.param.u32 %r3,[p_vheads];
    ld.param.u32 %r4,[p_group];
    mov.u32 %r5,%ctaid.x;
    mov.u32 %r6,%ntid.x;
    mov.u32 %r7,%tid.x;
    mad.lo.u32 %r8,%r5,%r6,%r7;
    mul.lo.u32 %r9,%r3,%r2;
    setp.ge.u32 %p1,%r8,%r9;
    @%p1 bra K35_DONE;
    div.u32 %r10,%r8,%r2;       // value head
    rem.u32 %r11,%r8,%r2;       // value dimension
    div.u32 %r12,%r10,%r4;      // corresponding key head
    mul.lo.u32 %r13,%r12,%r1;   // normalized q/k base
    mul.lo.u32 %r14,%r10,%r1;
    mul.lo.u32 %r14,%r14,%r2;
    add.u32 %r14,%r14,%r11;     // column index of state
    mul.wide.u32 %rd8,%r10,4;
    add.u64 %rd9,%rd5,%rd8;
    add.u64 %rd10,%rd6,%rd8;
    ld.global.f32 %f1,[%rd9];  // exp(logDecay)
    ld.global.f32 %f2,[%rd10]; // beta
    mul.wide.u32 %rd11,%r8,4;
    add.u64 %rd12,%rd4,%rd11;
    ld.global.f32 %f3,[%rd12]; // v[h,d]
    mov.f32 %f4,0f00000000;    // predicted v
    mov.u32 %r15,0;
K35_PREDICT:
    setp.ge.u32 %p2,%r15,%r1;
    @%p2 bra K35_DELTA;
    mad.lo.u32 %r16,%r15,%r2,%r14;
    mul.wide.u32 %rd13,%r16,4;
    add.u64 %rd14,%rd1,%rd13;
    ld.global.f32 %f5,[%rd14];
    mul.f32 %f5,%f5,%f1;
    st.global.f32 [%rd14],%f5;
    add.u32 %r17,%r13,%r15;
    mul.wide.u32 %rd15,%r17,4;
    add.u64 %rd16,%rd3,%rd15;
    ld.global.f32 %f6,[%rd16];
    fma.rn.f32 %f4,%f5,%f6,%f4;
    add.u32 %r15,%r15,1;
    bra K35_PREDICT;
K35_DELTA:
    sub.f32 %f7,%f3,%f4;
    mul.f32 %f7,%f7,%f2;
    mov.f32 %f8,0f00000000;
    mov.u32 %r15,0;
K35_UPDATE:
    setp.ge.u32 %p2,%r15,%r1;
    @%p2 bra K35_STORE;
    mad.lo.u32 %r16,%r15,%r2,%r14;
    mul.wide.u32 %rd13,%r16,4;
    add.u64 %rd14,%rd1,%rd13;
    ld.global.f32 %f5,[%rd14];
    add.u32 %r17,%r13,%r15;
    mul.wide.u32 %rd15,%r17,4;
    add.u64 %rd16,%rd3,%rd15;
    ld.global.f32 %f6,[%rd16];
    fma.rn.f32 %f5,%f6,%f7,%f5;
    st.global.f32 [%rd14],%f5;
    add.u64 %rd17,%rd2,%rd15;
    ld.global.f32 %f9,[%rd17];
    fma.rn.f32 %f8,%f5,%f9,%f8;
    add.u32 %r15,%r15,1;
    bra K35_UPDATE;
K35_STORE:
    add.u64 %rd18,%rd7,%rd11;
    st.global.f32 [%rd18],%f8;
K35_DONE:
    ret;
}
""";

    private final PhoenixCudaF32MatVec owner;
    private final PhoenixCudaDriver cuda;
    private final int kh, vh, kd, vd;
    private final int group;
    private final PhoenixCudaBuffer state;
    private final MemorySegment module;
    private final MemorySegment function;
    private long tokens;
    private boolean closed;

    public static PhoenixCudaQwen35DeltaStep open(PhoenixCudaF32MatVec owner,
            int keyHeads, int valueHeads, int keyDim, int valueDim) {
        try { return new PhoenixCudaQwen35DeltaStep(owner,keyHeads,valueHeads,keyDim,valueDim); }
        catch (RuntimeException ex) { throw ex; }
        catch (Throwable ex) { throw new IllegalStateException("QWEN35_CUDA_PROTOTYPE_UNAVAILABLE",ex); }
    }

    private PhoenixCudaQwen35DeltaStep(PhoenixCudaF32MatVec owner,
            int keyHeads, int valueHeads, int keyDim, int valueDim) throws Throwable {
        if (owner == null || keyHeads<=0 || valueHeads<=0 || keyDim<=0 || valueDim<=0
                || valueHeads % keyHeads != 0)
            throw new IllegalArgumentException("QWEN35_CUDA_INVALID_GEOMETRY");
        this.owner=owner;
        this.cuda=owner.sharedDriver();
        this.kh=keyHeads; this.vh=valueHeads; this.kd=keyDim; this.vd=valueDim;
        this.group=valueHeads/keyHeads;
        PhoenixCudaBuffer stateLocal = null;
        MemorySegment moduleLocal = MemorySegment.NULL;
        MemorySegment functionLocal = MemorySegment.NULL;
        try (Arena call = Arena.ofConfined()) {
            PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(owner.sharedContext()),"cuCtxSetCurrent(qwen35)");
            byte[] code=(PTX+"\0").getBytes(StandardCharsets.US_ASCII);
            MemorySegment ptx=call.allocate(code.length,1);
            MemorySegment.copy(code,0,ptx,ValueLayout.JAVA_BYTE,0,code.length);
            MemorySegment mod=call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleLoadData.invokeExact(mod,ptx),
                    "cuModuleLoadData(qwen35-delta)");
            moduleLocal=mod.get(ValueLayout.ADDRESS,0);
            MemorySegment fn=call.allocate(ValueLayout.ADDRESS);
            PhoenixCudaDriver.check((int) cuda.cuModuleGetFunction.invokeExact(fn,moduleLocal,
                    call.allocateFrom("kai_qwen35_delta_step_f32")),"cuModuleGetFunction(qwen35-delta)");
            functionLocal=fn.get(ValueLayout.ADDRESS,0);
            stateLocal=owner.upload(new float[Math.multiplyExact(valueHeads,
                    Math.multiplyExact(keyDim,valueDim))]);
        } catch (Throwable t) {
            if (stateLocal!=null) stateLocal.close();
            if (!moduleLocal.equals(MemorySegment.NULL)) {
                try { int unused=(int)cuda.cuModuleUnload.invokeExact(moduleLocal); } catch(Throwable ignored) { }
            }
            throw t;
        }
        this.module=moduleLocal; this.function=functionLocal; this.state=stateLocal;
    }

    /** Host preparation and temporary H2D are experimental, not the production fast path. */
    public synchronized float[] step(float[] q,float[] k,float[] v,float[] logDecay,float[] beta) {
        if(closed)throw new IllegalStateException("QWEN35_CUDA_CLOSED");
        if(q==null||q.length!=kh*kd||k==null||k.length!=kh*kd||
                v==null||v.length!=vh*vd||logDecay==null||logDecay.length!=vh||
                beta==null||beta.length!=vh)
            throw new IllegalArgumentException("QWEN35_CUDA_INPUT_SHAPE");
        float[] qn=q.clone(),kn=k.clone(),decay=new float[vh];
        for(int h=0;h<kh;h++) {
            double qs=1e-6,ks=1e-6;
            for(int j=0;j<kd;j++) {
                float x=q[h*kd+j],y=k[h*kd+j];
                if(!Float.isFinite(x)||!Float.isFinite(y))throw new IllegalArgumentException("QWEN35_NONFINITE_QK");
                qs+=(double)x*x; ks+=(double)y*y;
            }
            float qscale=(float)(1.0/Math.sqrt(qs*kd));
            float kscale=(float)(1.0/Math.sqrt(ks));
            for(int j=0;j<kd;j++) { qn[h*kd+j]*=qscale; kn[h*kd+j]*=kscale; }
        }
        for(int h=0;h<vh;h++) {
            if(!Float.isFinite(logDecay[h])||logDecay[h]>0||
                    !Float.isFinite(beta[h])||beta[h]<0||beta[h]>1)
                throw new IllegalArgumentException("QWEN35_INVALID_DECAY_BETA");
            decay[h]=(float)Math.exp(logDecay[h]);
        }
        for(float x:v)if(!Float.isFinite(x))throw new IllegalArgumentException("QWEN35_NONFINITE_V");
        try(PhoenixCudaBuffer dq=owner.upload(qn);
                PhoenixCudaBuffer dk=owner.upload(kn);
                PhoenixCudaBuffer dv=owner.upload(v);
                PhoenixCudaBuffer dg=owner.upload(decay);
                PhoenixCudaBuffer db=owner.upload(beta);
                PhoenixCudaBuffer out=owner.allocateFloats(vh*vd);
                Arena call=Arena.ofConfined()) {
            PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(owner.sharedContext()),"cuCtxSetCurrent(qwen35)");
            MemorySegment params=call.allocate(ValueLayout.ADDRESS,11);
            long[] ptrs={state.deviceAddress(),dq.deviceAddress(),dk.deviceAddress(),
                    dv.deviceAddress(),dg.deviceAddress(),db.deviceAddress(),out.deviceAddress()};
            for(int i=0;i<ptrs.length;i++) {
                MemorySegment a=call.allocate(ValueLayout.JAVA_LONG);
                a.set(ValueLayout.JAVA_LONG,0,ptrs[i]);
                params.setAtIndex(ValueLayout.ADDRESS,i,a);
            }
            int[] dims={kd,vd,vh,group};
            for(int i=0;i<dims.length;i++) {
                MemorySegment a=call.allocate(ValueLayout.JAVA_INT);
                a.set(ValueLayout.JAVA_INT,0,dims[i]);
                params.setAtIndex(ValueLayout.ADDRESS,i+7,a);
            }
            int threads=128;
            PhoenixCudaDriver.check((int)cuda.cuLaunchKernel.invokeExact(function,
                    (vh*vd+threads-1)/threads,1,1,threads,1,1,0,
                    MemorySegment.NULL,params,MemorySegment.NULL),"cuLaunchKernel(qwen35-delta)");
            float[] result=owner.download(out,vh*vd); // synchronizes before D2H
            tokens++;
            return result;
        } catch(Throwable t) {
            // Partial GPU state writes may have occurred. Prohibit a retry on
            // this instance without a full reset/recreation of the session.
            closed=true;
            throw new IllegalStateException("QWEN35_CUDA_STATE_UNCERTAIN_RECREATE_SESSION",t);
        }
    }
    public long tokensProcessed(){ return tokens; }
    public synchronized float[] copyState(){
        if(closed)throw new IllegalStateException("QWEN35_CUDA_CLOSED");
        return owner.download(state,Math.multiplyExact(vh,Math.multiplyExact(kd,vd)));
    }
    @Override public synchronized void close(){
        if(closed && !state.resident())return;
        closed=true;
        try { PhoenixCudaDriver.check((int)cuda.cuCtxSetCurrent.invokeExact(owner.sharedContext()),"cuCtxSetCurrent(qwen35)");
            state.close();
            PhoenixCudaDriver.check((int)cuda.cuModuleUnload.invokeExact(module),"cuModuleUnload(qwen35-delta)");
        } catch(Throwable ex){throw new IllegalStateException("QWEN35_CUDA_CLOSE_FAILURE",ex);}
    }
}
