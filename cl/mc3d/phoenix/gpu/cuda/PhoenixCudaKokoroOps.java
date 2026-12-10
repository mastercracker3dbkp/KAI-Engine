package cl.mc3d.phoenix.gpu.cuda;

/**
 * Low-level CUDA operation surface for the resident Kokoro pipeline.
 *
 * <p>v6.44.0 deliberately keeps model semantics out of KAI-Engine.  AVVA owns
 * the Kokoro graph; this class only exposes same-context CUDA buffers,
 * no-sync convolution launches and explicit synchronization/host boundaries.
 * CPU fallback remains an AVVA/runtime policy and is not hidden here.</p>
 */
public final class PhoenixCudaKokoroOps implements AutoCloseable {
    private final PhoenixCudaF32MatVec cuda;
    private final PhoenixCudaF32Primitives primitives;
    private final PhoenixCudaKokoroPrimitives kokoroPrimitives;
    private final boolean ownsCuda;
    private boolean closed;

    private PhoenixCudaKokoroOps(PhoenixCudaF32MatVec cuda,
            PhoenixCudaF32Primitives primitives, PhoenixCudaKokoroPrimitives kokoroPrimitives, boolean ownsCuda) {
        this.cuda = cuda;
        this.primitives = primitives;
        this.kokoroPrimitives = kokoroPrimitives;
        this.ownsCuda = ownsCuda;
    }

    /** Opens a dedicated Kokoro CUDA context/session. */
    public static PhoenixCudaKokoroOps open() {
        PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
        try {
            PhoenixCudaF32Primitives p = PhoenixCudaF32Primitives.openShared(cuda);
            try {
                return new PhoenixCudaKokoroOps(cuda, p, PhoenixCudaKokoroPrimitives.openShared(cuda), true);
            } catch (Throwable failure) {
                try { p.close(); } catch (Throwable ignored) { }
                throw failure;
            }
        } catch (Throwable failure) {
            try { cuda.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }

    /**
     * Opens Kokoro operations on an already-certified MatVec CUDA context.
     * Closing this object unloads only its primitive module and never closes
     * the supplied peer/context.
     */
    public static PhoenixCudaKokoroOps openShared(PhoenixCudaF32MatVec peer) {
        if (peer == null) throw new IllegalArgumentException("CUDA MatVec peer is null");
        PhoenixCudaF32Primitives p = PhoenixCudaF32Primitives.openShared(peer);
        try {
            return new PhoenixCudaKokoroOps(peer, p, PhoenixCudaKokoroPrimitives.openShared(peer), false);
        } catch (Throwable failure) {
            try { p.close(); } catch (Throwable ignored) { }
            throw failure;
        }
    }

    public String deviceName() { ensureOpen(); return cuda.deviceName(); }
    public int driverVersion() { ensureOpen(); return cuda.driverVersion(); }

    public PhoenixCudaBuffer upload(float[] values) {
        ensureOpen();
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException("Kokoro CUDA upload requires values");
        }
        return cuda.upload(values);
    }

    public PhoenixCudaBuffer allocateFloats(int elements) {
        ensureOpen();
        return cuda.allocateFloats(elements);
    }

    public void copyFrom(float[] values, PhoenixCudaBuffer destination) {
        ensureOpen();
        cuda.copyFrom(values, destination);
    }

    public void downloadInto(PhoenixCudaBuffer source, float[] destination) {
        ensureOpen();
        cuda.downloadInto(source, destination);
    }

    public float[] download(PhoenixCudaBuffer source, int elements) {
        ensureOpen();
        return cuda.download(source, elements);
    }

    /** Queues resident Conv1D; synchronization belongs to the enclosing chain. */
    public void conv1dNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outChannels, int inPerGroup, int kernel,
            int inputTime, int outputTime, int stride, int pad, int dilation, int groups) {
        ensureOpen();
        cuda.kokoroConv1dF32NoSync(x, w, bias, out, inChannels, outChannels, inPerGroup,
                kernel, inputTime, outputTime, stride, pad, dilation, groups);
    }

    /** Queues resident ConvTranspose1D; synchronization belongs to the enclosing chain. */
    public void convTranspose1dNoSync(PhoenixCudaBuffer x, PhoenixCudaBuffer w, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer out, int inChannels, int outPerGroup, int kernel, int inputTime,
            int outputTime, int stride, int pad, int dilation, int groups) {
        ensureOpen();
        cuda.kokoroConvTranspose1dF32NoSync(x, w, bias, out, inChannels, outPerGroup,
                kernel, inputTime, outputTime, stride, pad, dilation, groups);
    }

    /** Resident F32 Linear: [rows,in] x [out,in]^T -> [rows,out], optional bias. */
    public void linearRowsNoSync(PhoenixCudaBuffer input, PhoenixCudaBuffer weight, PhoenixCudaBuffer bias,
            PhoenixCudaBuffer output, int rows, int inFeatures, int outFeatures) {
        ensureOpen();
        cuda.matvecF32BatchWarpNoSync(weight, outFeatures, inFeatures, rows, input, output);
        if (bias != null) {
            try (PhoenixCudaF32Primitives.Buffer o = primitives.alias(output);
                 PhoenixCudaF32Primitives.Buffer b = primitives.alias(bias)) {
                primitives.visionBiasRowsInPlaceNoSync(o, b, rows, outFeatures);
            }
        }
    }

    public void residualNoSync(PhoenixCudaBuffer a,PhoenixCudaBuffer b,PhoenixCudaBuffer out,int n){
        ensureOpen();try(PhoenixCudaF32Primitives.Buffer aa=primitives.alias(a);PhoenixCudaF32Primitives.Buffer bb=primitives.alias(b);PhoenixCudaF32Primitives.Buffer oo=primitives.alias(out)){primitives.residualNoSync(aa,bb,oo,n);}
    }
    public void geluInPlaceNoSync(PhoenixCudaBuffer x,int n){
        ensureOpen();try(PhoenixCudaF32Primitives.Buffer xx=primitives.alias(x)){primitives.visionGeluInPlaceNoSync(xx,n);}
    }
    public void layerNormRowsAffineNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int rows,int cols,float eps){
        ensureOpen();try(PhoenixCudaF32Primitives.Buffer xx=primitives.alias(x);PhoenixCudaF32Primitives.Buffer gg=primitives.alias(gamma);PhoenixCudaF32Primitives.Buffer bb=primitives.alias(beta);PhoenixCudaF32Primitives.Buffer oo=primitives.alias(out)){primitives.visionLayerNormRowsNoSync(xx,gg,bb,oo,rows,cols,eps);}
    }

    public void fillNoSync(PhoenixCudaBuffer x, int elements, float value) { ensureOpen(); kokoroPrimitives.fillNoSync(x,elements,value); }
    public void leakyReluNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n,float slope){ensureOpen();kokoroPrimitives.leakyReluNoSync(x,out,n,slope);}
    public void sigmoidNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){ensureOpen();kokoroPrimitives.sigmoidNoSync(x,out,n);}
    public void tanhNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){ensureOpen();kokoroPrimitives.tanhNoSync(x,out,n);}
    public void expNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){ensureOpen();kokoroPrimitives.expNoSync(x,out,n);}
    public void sinNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int n){ensureOpen();kokoroPrimitives.sinNoSync(x,out,n);}
    public void snakeNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer alpha,PhoenixCudaBuffer out,int channels,int time){ensureOpen();kokoroPrimitives.snakeNoSync(x,alpha,out,channels,time);}
    public void instanceNormNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer weight,PhoenixCudaBuffer bias,PhoenixCudaBuffer out,int channels,int time,float eps){ensureOpen();kokoroPrimitives.instanceNormNoSync(x,weight,bias,out,channels,time,eps);}
    public void layerNormRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int rows,int cols,float eps){ensureOpen();kokoroPrimitives.layerNormRowsNoSync(x,out,rows,cols,eps);}
    public void channelAffineNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int channels,int time,boolean addOne){ensureOpen();kokoroPrimitives.channelAffineNoSync(x,gamma,beta,out,channels,time,addOne);}
    public void featureAffineRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer gamma,PhoenixCudaBuffer beta,PhoenixCudaBuffer out,int rows,int cols,boolean addOne){ensureOpen();kokoroPrimitives.featureAffineRowsNoSync(x,gamma,beta,out,rows,cols,addOne);}
    public void concatStyleRowsNoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer style,PhoenixCudaBuffer out,int rows,int cols,int styleCols){ensureOpen();kokoroPrimitives.concatStyleRowsNoSync(x,style,out,rows,cols,styleCols);}
    public void nearest2NoSync(PhoenixCudaBuffer x,PhoenixCudaBuffer out,int channels,int time){ensureOpen();kokoroPrimitives.nearest2NoSync(x,out,channels,time);}
    public void addScaledNoSync(PhoenixCudaBuffer a,PhoenixCudaBuffer b,PhoenixCudaBuffer out,int n,float scale){ensureOpen();kokoroPrimitives.addScaledNoSync(a,b,out,n,scale);}
    public void lstmGatesNoSync(PhoenixCudaBuffer input,PhoenixCudaBuffer wih,PhoenixCudaBuffer whh,PhoenixCudaBuffer bih,PhoenixCudaBuffer bhh,PhoenixCudaBuffer h,PhoenixCudaBuffer gates,int inputOffset,int inputSize,int hidden){ensureOpen();kokoroPrimitives.lstmGatesNoSync(input,wih,whh,bih,bhh,h,gates,inputOffset,inputSize,hidden);}
    public void lstmStepNoSync(PhoenixCudaBuffer gates,PhoenixCudaBuffer h,PhoenixCudaBuffer c,PhoenixCudaBuffer out,int outOffset,int hidden){ensureOpen();kokoroPrimitives.lstmStepNoSync(gates,h,c,out,outOffset,hidden);}
    public void selfAttentionNoSync(PhoenixCudaBuffer q,PhoenixCudaBuffer k,PhoenixCudaBuffer v,
            PhoenixCudaBuffer scores,PhoenixCudaBuffer out,int tokens,int hidden,int heads){
        ensureOpen(); kokoroPrimitives.selfAttentionNoSync(q,k,v,scores,out,tokens,hidden,heads);
    }

    /** Device-to-device copy inside the same default stream; no host synchronization. */
    public void copyDeviceToDeviceNoSync(PhoenixCudaBuffer source,int sourceOffset,PhoenixCudaBuffer destination,int destinationOffset,int elements){
        ensureOpen();
        try(PhoenixCudaF32Primitives.Buffer s=primitives.alias(source); PhoenixCudaF32Primitives.Buffer d=primitives.alias(destination)){
            primitives.copyDeviceToDeviceAsync(s,sourceOffset,d,destinationOffset,elements);
        }
    }

    /** Same-context primitive pack for later resident graph iterations. */
    public PhoenixCudaF32Primitives primitives() {
        ensureOpen();
        return primitives;
    }

    /** Explicit resident-chain boundary. */
    public void synchronize(String reason) {
        ensureOpen();
        cuda.synchronizeDefaultStream(reason == null || reason.isBlank()
                ? "kokoro-resident-chain" : "kokoro-" + reason.trim());
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Kokoro CUDA ops are closed");
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        try { kokoroPrimitives.close(); } finally {
            try { primitives.close(); } finally {
                if (ownsCuda) cuda.close();
            }
        }
    }
}
