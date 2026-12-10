package cl.mc3d.phoenix.gpu.cuda;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * v6.46.0 resident CUDA session for the Java Kokoro port.
 *
 * <p>The session is intentionally graph-agnostic.  KAI-AVVA owns layer order
 * and CPU fallback; KAI-Engine owns the CUDA context, resident VRAM workspace,
 * explicit synchronization boundary, and serialized default-stream lane.</p>
 */
public final class PhoenixCudaKokoroSession implements AutoCloseable {
    private final PhoenixCudaKokoroOps ops;
    private final PhoenixCudaKokoroWorkspace workspace;
    private final ReentrantLock lane = new ReentrantLock(true);
    private final AtomicLong queuedKernels = new AtomicLong();
    private final AtomicLong synchronizations = new AtomicLong();
    private boolean closed;

    private PhoenixCudaKokoroSession(PhoenixCudaKokoroOps ops) {
        this.ops = ops;
        this.workspace = new PhoenixCudaKokoroWorkspace(ops);
        PhoenixCudaKokoroTrace.log("[KAI-KOKORO-CUDA-SESSION]", "OPEN",
                "device", ops.deviceName(), "driver", ops.driverVersion(),
                "policy", "LIVENESS_POOL_EXPLICIT_SYNC_V6.45.0");
    }

    public static PhoenixCudaKokoroSession open() {
        return new PhoenixCudaKokoroSession(PhoenixCudaKokoroOps.open());
    }

    /** Opens a resident Kokoro session on an existing MatVec CUDA context. */
    public static PhoenixCudaKokoroSession openShared(PhoenixCudaF32MatVec peer) {
        return new PhoenixCudaKokoroSession(PhoenixCudaKokoroOps.openShared(peer));
    }

    public String deviceName() { return ops.deviceName(); }
    public int driverVersion() { return ops.driverVersion(); }
    public long residentBytes() { return workspace.residentBytes(); }
    public long weightBytes() { return workspace.weightBytes(); }
    public long legacyActivationBytes() { return workspace.legacyActivationBytes(); }
    public long pooledResidentBytes() { return workspace.pooledResidentBytes(); }
    public long liveActivationBytes() { return workspace.liveActivationBytes(); }
    public int residentWeights() { return workspace.residentWeights(); }
    public int residentActivations() { return workspace.residentActivations(); }
    public int liveActivations() { return workspace.liveActivations(); }
    public int pooledBuffers() { return workspace.pooledBuffers(); }
    public long pooledAllocations() { return workspace.pooledAllocations(); }
    public long pooledGrows() { return workspace.pooledGrows(); }
    public long pooledReuses() { return workspace.pooledReuses(); }
    public long pooledReleases() { return workspace.pooledReleases(); }
    public int peakLiveActivations() { return workspace.peakLiveActivations(); }
    public long peakLiveBytes() { return workspace.peakLiveBytes(); }
    public long peakPooledResidentBytes() { return workspace.peakPooledResidentBytes(); }
    public long queuedKernels() { return queuedKernels.get(); }
    public long synchronizations() { return synchronizations.get(); }
    public PhoenixCudaKokoroWorkspace workspace() { ensureOpen(); return workspace; }

    public PhoenixCudaBuffer residentWeight(String tensorKey, float[] values) {
        ensureOpen();
        lane.lock();
        try { return workspace.residentWeight(tensorKey, values); }
        finally { lane.unlock(); }
    }

    public PhoenixCudaBuffer activation(String key, int elements) {
        ensureOpen();
        lane.lock();
        try { return workspace.activation(key, elements); }
        finally { lane.unlock(); }
    }

    /** Begins per-request liveness accounting for the pooled activation workspace. */
    public void beginRequest(String requestId) {
        ensureOpen(); lane.lock();
        try { workspace.beginRequest(requestId); } finally { lane.unlock(); }
    }

    /** Acquires a best-fit pooled VRAM activation owned by the supplied logical key. */
    public PhoenixCudaBuffer acquireActivation(String key, int elements) {
        ensureOpen(); lane.lock();
        try { return workspace.acquireActivation(key, elements); } finally { lane.unlock(); }
    }

    /** Marks the logical activation dead after its last graph consumer. */
    public void releaseActivation(String key) {
        ensureOpen(); lane.lock();
        try { workspace.releaseActivation(key); } finally { lane.unlock(); }
    }

    /** Releases all live logical leases after a failed CUDA graph attempt. */
    public void releaseAllActivations() {
        ensureOpen(); lane.lock();
        try { workspace.releaseAllActivations(); } finally { lane.unlock(); }
    }

    /** Trims only free pooled buffers. Live activations and model weights are untouched. */
    public long trimFreeActivations(long maxRetainedBytes) {
        ensureOpen(); lane.lock();
        try { return workspace.trimFreeActivations(maxRetainedBytes); } finally { lane.unlock(); }
    }

    /** Ends per-request accounting and fails fast on a leaked pooled activation. */
    public void endRequest(String requestId) {
        ensureOpen(); lane.lock();
        try { workspace.endRequest(requestId); } finally { lane.unlock(); }
    }

    public void copyFrom(float[] values, PhoenixCudaBuffer destination) {
        ensureOpen();
        lane.lock();
        try { ops.copyFrom(values, destination); }
        finally { lane.unlock(); }
    }

    public void conv1dNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outChannels, int inPerGroup, int kernel,
            int inputTime, int outputTime, int stride, int pad, int dilation, int groups) {
        ensureOpen();
        lane.lock();
        try {
            ops.conv1dNoSync(x, w, bias, out, inChannels, outChannels, inPerGroup, kernel,
                    inputTime, outputTime, stride, pad, dilation, groups);
            queuedKernels.incrementAndGet();
        } finally { lane.unlock(); }
    }

    public void convTranspose1dNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outPerGroup, int kernel, int inputTime,
            int outputTime, int stride, int pad, int dilation, int groups) {
        ensureOpen();
        lane.lock();
        try {
            ops.convTranspose1dNoSync(x, w, bias, out, inChannels, outPerGroup, kernel,
                    inputTime, outputTime, stride, pad, dilation, groups);
            queuedKernels.incrementAndGet();
        } finally { lane.unlock(); }
    }

    public void linearRowsNoSync(PhoenixCudaBuffer input,PhoenixCudaBuffer weight,PhoenixCudaBuffer bias,PhoenixCudaBuffer output,int rows,int inFeatures,int outFeatures){withKernel(()->ops.linearRowsNoSync(input,weight,bias,output,rows,inFeatures,outFeatures));}
    public void residualNoSync(PhoenixCudaBuffer a,PhoenixCudaBuffer b,PhoenixCudaBuffer out,int n){withKernel(()->ops.residualNoSync(a,b,out,n));}
    public void geluInPlaceNoSync(PhoenixCudaBuffer x,int n){withKernel(()->ops.geluInPlaceNoSync(x,n));}
    public void layerNormRowsAffineNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int rows,int cols,float eps){withKernel(()->ops.layerNormRowsAffineNoSync(x,gamma,beta,out,rows,cols,eps));}
    public void fillNoSync(PhoenixCudaBuffer x,int elements,float value){withKernel(()->ops.fillNoSync(x,elements,value));}
    public void leakyReluNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n,float slope){withKernel(()->ops.leakyReluNoSync(x,out,n,slope));}
    public void sigmoidNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){withKernel(()->ops.sigmoidNoSync(x,out,n));}
    public void tanhNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){withKernel(()->ops.tanhNoSync(x,out,n));}
    public void expNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){withKernel(()->ops.expNoSync(x,out,n));}
    public void sinNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){withKernel(()->ops.sinNoSync(x,out,n));}
    public void snakeNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer alpha,PhoenixCudaBuffer out,int channels,int time){withKernel(()->ops.snakeNoSync(x,alpha,out,channels,time));}
    public void instanceNormNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer weight,PhoenixCudaBuffer bias,PhoenixCudaBuffer out,int channels,int time,float eps){withKernel(()->ops.instanceNormNoSync(x,weight,bias,out,channels,time,eps));}
    public void layerNormRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int rows,int cols,float eps){withKernel(()->ops.layerNormRowsNoSync(x,out,rows,cols,eps));}
    public void channelAffineNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int channels,int time,boolean addOne){withKernel(()->ops.channelAffineNoSync(x,gamma,beta,out,channels,time,addOne));}
    public void featureAffineRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int rows,int cols,boolean addOne){withKernel(()->ops.featureAffineRowsNoSync(x,gamma,beta,out,rows,cols,addOne));}
    public void concatStyleRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer style,PhoenixCudaBuffer out,int rows,int cols,int styleCols){withKernel(()->ops.concatStyleRowsNoSync(x,style,out,rows,cols,styleCols));}
    public void nearest2NoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int channels,int time){withKernel(()->ops.nearest2NoSync(x,out,channels,time));}
    public void addScaledNoSync(PhoenixCudaBuffer a,PhoenixCudaBuffer b,PhoenixCudaBuffer out,int n,float scale){withKernel(()->ops.addScaledNoSync(a,b,out,n,scale));}
    public void lstmGatesNoSync(PhoenixCudaBuffer input,PhoenixCudaBuffer wih,PhoenixCudaBuffer whh,PhoenixCudaBuffer bih,PhoenixCudaBuffer bhh,PhoenixCudaBuffer h,PhoenixCudaBuffer gates,int inputOffset,int inputSize,int hidden){withKernel(()->ops.lstmGatesNoSync(input,wih,whh,bih,bhh,h,gates,inputOffset,inputSize,hidden));}
    public void lstmStepNoSync(PhoenixCudaBuffer gates,PhoenixCudaBuffer h,PhoenixCudaBuffer c,PhoenixCudaBuffer out,int outOffset,int hidden){withKernel(()->ops.lstmStepNoSync(gates,h,c,out,outOffset,hidden));}
    public void selfAttentionNoSync(PhoenixCudaBuffer q,PhoenixCudaBuffer k,PhoenixCudaBuffer v,
            PhoenixCudaBuffer scores,PhoenixCudaBuffer out,int tokens,int hidden,int heads){
        ensureOpen(); lane.lock();
        try{ ops.selfAttentionNoSync(q,k,v,scores,out,tokens,hidden,heads); queuedKernels.addAndGet(3L); }
        finally{ lane.unlock(); }
    }
    public void copyDeviceToDeviceNoSync(PhoenixCudaBuffer source,int sourceOffset,PhoenixCudaBuffer destination,int destinationOffset,int elements){withKernel(()->ops.copyDeviceToDeviceNoSync(source,sourceOffset,destination,destinationOffset,elements));}

    private void withKernel(Runnable action){
        ensureOpen(); lane.lock();
        try{ action.run(); queuedKernels.incrementAndGet(); } finally { lane.unlock(); }
    }

    /** Explicit chain boundary; all queued default-stream work completes here. */
    public void synchronize(String reason) {
        ensureOpen();
        lane.lock();
        try {
            ops.synchronize(reason);
            long n = synchronizations.incrementAndGet();
            PhoenixCudaKokoroTrace.log("[KAI-KOKORO-CUDA-SESSION]", "SYNC",
                    "reason", reason, "count", n, "queuedKernels", queuedKernels.get(),
                    "residentMiB", String.format(java.util.Locale.ROOT, "%.1f", residentBytes()/1048576.0),
                    "live", liveActivations(), "poolBuffers", pooledBuffers());
        } finally { lane.unlock(); }
    }

    /**
     * Host-visible boundary. Synchronizes explicitly before downloading so AVVA
     * never depends on implicit memcpy synchronization semantics.
     */
    public float[] download(PhoenixCudaBuffer source, int elements) {
        ensureOpen();
        lane.lock();
        try {
            ops.synchronize("download-boundary");
            synchronizations.incrementAndGet();
            return ops.download(source, elements);
        } finally { lane.unlock(); }
    }

    public void downloadInto(PhoenixCudaBuffer source, float[] destination) {
        ensureOpen();
        lane.lock();
        try {
            ops.synchronize("download-boundary");
            synchronizations.incrementAndGet();
            ops.downloadInto(source, destination);
        } finally { lane.unlock(); }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Kokoro CUDA session is closed");
    }

    @Override
    public void close() {
        lane.lock();
        try {
            if (closed) return;
            closed = true;
            long resident = workspace.residentBytes();
            long kernels = queuedKernels.get();
            long syncs = synchronizations.get();
            try { workspace.close(); } finally { ops.close(); }
            PhoenixCudaKokoroTrace.log("[KAI-KOKORO-CUDA-SESSION]", "CLOSE",
                    "residentMiBBefore", String.format(java.util.Locale.ROOT, "%.1f", resident/1048576.0),
                    "queuedKernels", kernels, "syncs", syncs);
        } finally { lane.unlock(); }
    }
}
