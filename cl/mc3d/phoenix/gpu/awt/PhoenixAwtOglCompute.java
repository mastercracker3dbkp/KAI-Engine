package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.kai.llama.KAITensorType;
import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;
import cl.mc3d.phoenix.gpu.PhoenixGpuBuffer;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;
import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import cl.mc3d.phoenix.gpu.PhoenixGpuInfo;
import cl.mc3d.phoenix.gpu.PhoenixGpuProgram;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Backend Phoenix que entra EXCLUSIVAMENTE por AWT/Java2D.
 *
 * V6.32.0 conserva la ruta stock portable y añade una segunda capacidad
 * opcional: si java.desktop contiene PhoenixOGLComputeBridge, Phoenix usa
 * SSBO/compute shaders físicamente dentro del mismo contexto AWT/Java2D.
 * La aplicación sigue sin enlazar OpenGL/JNI/JNA/FFM/JOGL/LWJGL. En una JVM
 * stock el bridge no existe y el backend vuelve al fallback CPU certificado.
 * STORAGE nunca se degrada a FBO/TEXTURE:
 *
 * - AWT/AOP, Queue Flusher, OpenGL y recursos FBO/TEXTURE: certificados;
 * - create/upload/readback: certificado;
 * - BIOP shaders stock (RESCALE/LOOKUP/CONVOLVE 3x3/5x5): certificados
 *   cuando Java2D usa una fuente managed TEXTURE;
 * - transporte FBO/RTT -> FBO mediante Graphics2D.drawImage: certificado;
 * - composición multi-BIOP: HOST_BRIDGE seguro;
 * - FBO/RTT -> BIOP -> FBO directo: UNSUPPORTED/DISABLED;
 * - OGLRenderQueue RenderBuffer -> decoder nativo java.desktop: certificado;
 * - protocolo Phoenix compute V1: framing + QUERY_CAPABILITIES certificado;
 * - buffer lifecycle protocol: CREATE/UPLOAD/DOWNLOAD/RELEASE certificable;
 * - recurso SURFACE protocol-managed: superficie AWT/Java2D acelerada;
 * - contrato STORAGE/SSBO: tipado y gate nativo certificables;
 * - STORAGE -> SURFACE fallback: prohibido;
 * - decoder Java-side Phoenix sobre Queue Flusher: certificable;
 * - contrato COMPILE/BIND/UNIFORM/DISPATCH/BARRIER/RELEASE: certificable;
 * - plan tensorial KAI F32 -> STORAGE/DISPATCH: certificable;
 * - política Any-JVM stock: certificable;
 * - opcodes privados hacia el decoder stock: prohibidos;
 * - materialización SSBO / compute shader / dispatch generales: pendientes
 *   de una capacidad que Java2D stock exponga de forma reutilizable;
 * - no existe fallback directo a OpenGL.
 */
public final class PhoenixAwtOglCompute
        implements PhoenixGpuCompute {

    private static final String COMPUTE_PENDING =
            "Phoenix has certified the AWT/Java2D GPU resource path, the V1 "
            + "SURFACE buffer lifecycle, STORAGE/SSBO gate, the complete "
            + "program/dispatch V1 contract, KAI tensor dispatch plan, and the "
            + "Any-JVM stock compatibility boundary. "
            + "Physical SSBO creation, compute program execution and dispatch "
            + "remain unavailable through the currently exposed stock Java2D primitives. "
            + "Direct OpenGL binding fallback is forbidden.";

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gpuGateway;

    private final PhoenixAwtOglCommandTransport transport;
    private final PhoenixAwtOglCapabilitiesProbe capabilitiesProbe;
    private final PhoenixAwtOglSurfaceInspector surfaceInspector;
    private final PhoenixAwtOglShaderProbe shaderProbe;
    private final PhoenixAwtOglShaderFamilyProbe shaderFamilyProbe;
    private final PhoenixAwtOglImageOpExecutor imageOpExecutor;
    private final PhoenixAwtGpuOps gpuOps;
    private final PhoenixAwtOglFragmentDot25 fragmentDot25;
    private final PhoenixAwtOglFragmentDot25Panel fragmentDot25Panel;
    private final PhoenixAwtOglFragmentDot25PanelAdaptive fragmentDot25PanelAdaptive;
    private final PhoenixAwtOglFragmentDot25PanelHiLo16 fragmentDot25PanelHiLo16;
    private final PhoenixAwtOglFragmentDot25PanelHdr16 fragmentDot25PanelHdr16;
    private final PhoenixAwtOglFragmentDot25PanelSub5 fragmentDot25PanelSub5;
    private final PhoenixAwtOglFragmentDot25PanelGrouped fragmentDot25PanelGrouped;
    private final PhoenixAwtOglFragmentDot25PanelPackedG3 fragmentDot25PanelPackedG3;
    private final PhoenixAwtOglFragmentDot25MatrixPackedG3 fragmentDot25MatrixPackedG3;
    private final PhoenixAwtOglFragmentDot24MatrixCenteredG6 fragmentDot24MatrixCenteredG6;
    private final PhoenixAwtOglFragmentDot25Panel36 fragmentDot25Panel36;
    private final PhoenixAwtOglFragmentDot25Panel54 fragmentDot25Panel54;
    private final PhoenixAwtOglNativeComputeBridge nativeComputeBridge;
    private final PhoenixAwtOglResidentCopyProbe residentCopyProbe;
    private final PhoenixAwtOglRenderQueueProbe renderQueueProbe;
    private final PhoenixAwtOglJvmCompatibilityProbe jvmCompatibilityProbe;
    private final PhoenixAwtOglStockComputeBoundaryProbe stockComputeBoundaryProbe;
    private final PhoenixAwtOglComputeQueryProbe computeQueryProbe;
    private final PhoenixAwtOglComputeBufferLifecycleProbe computeBufferLifecycleProbe;
    private final PhoenixAwtOglComputeStorageBufferContractProbe computeStorageBufferContractProbe;
    private final PhoenixAwtOglComputeExecutionContractProbe computeExecutionContractProbe;
    private final PhoenixAwtOglKaiTensorDispatchProbe kaiTensorDispatchProbe;

    private final AtomicLong bufferIds =
            new AtomicLong();

    private final AtomicLong programIds =
            new AtomicLong();

    private final Map<Long, PhoenixAwtOglBuffer> buffers =
            new LinkedHashMap<>();

    private final Map<Long, PhoenixAwtOglStorageBuffer> storageBuffers =
            new LinkedHashMap<>();

    private final Map<String, PhoenixAwtOglStorageBuffer> tensorBuffers =
            new LinkedHashMap<>();

    private final Map<Long, PhoenixAwtOglComputeProgram> programs =
            new LinkedHashMap<>();

    private final Map<String, PhoenixAwtOglComputeProgram> programCache =
            new LinkedHashMap<>();

    private volatile PhoenixAwtOglCapabilitiesProbe.Result capabilities;
    private volatile PhoenixAwtOglShaderProbe.Result shaderResult;
    private volatile PhoenixAwtOglShaderFamilyProbe.Result shaderFamilyResult;
    private volatile PhoenixAwtGpuPipeline.Result composableOpsResult;
    private volatile PhoenixAwtOglResidentCopyProbe.Result residentCopyResult;
    private volatile PhoenixAwtOglRenderQueueProbe.Result renderQueueResult;
    private volatile PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibilityResult;
    private volatile PhoenixAwtOglStockComputeBoundaryProbe.Result stockComputeBoundaryResult;
    private volatile PhoenixAwtOglComputeQueryProbe.Result computeQueryResult;
    private volatile PhoenixAwtOglComputeBufferLifecycleProbe.Result computeBufferLifecycleResult;
    private volatile PhoenixAwtOglComputeStorageBufferContractProbe.Result computeStorageBufferContractResult;
    private volatile PhoenixAwtOglComputeExecutionContractProbe.Result computeExecutionContractResult;
    private volatile PhoenixAwtOglKaiTensorDispatchProbe.Result kaiTensorDispatchResult;
    private volatile PhoenixAwtOglNativeComputeBridge.Capabilities nativeComputeCapabilities =
            PhoenixAwtOglNativeComputeBridge.Capabilities.unavailable("not probed");
    private volatile PhoenixGpuInfo info;
    private volatile boolean initialized;


    public PhoenixAwtOglCompute(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gpuGateway) {

        this.graphicsConfiguration =
                Objects.requireNonNull(
                        graphicsConfiguration,
                        "graphicsConfiguration");

        this.gpuGateway =
                Objects.requireNonNull(
                        gpuGateway,
                        "gpuGateway");

        transport =
                new PhoenixAwtOglCommandTransport(
                        graphicsConfiguration,
                        gpuGateway);

        capabilitiesProbe =
                new PhoenixAwtOglCapabilitiesProbe();

        surfaceInspector =
                new PhoenixAwtOglSurfaceInspector();

        shaderProbe =
                new PhoenixAwtOglShaderProbe(
                        graphicsConfiguration,
                        gpuGateway,
                        surfaceInspector);

        shaderFamilyProbe =
                new PhoenixAwtOglShaderFamilyProbe(
                        graphicsConfiguration,
                        gpuGateway,
                        surfaceInspector);

        imageOpExecutor =
                new PhoenixAwtOglImageOpExecutor(
                        graphicsConfiguration,
                        gpuGateway,
                        surfaceInspector);

        gpuOps =
                new PhoenixAwtGpuOps(
                        imageOpExecutor);

        fragmentDot25 =
                new PhoenixAwtOglFragmentDot25(
                        gpuOps);

        fragmentDot25Panel =
                new PhoenixAwtOglFragmentDot25Panel(
                        gpuOps);

        fragmentDot25PanelAdaptive =
                new PhoenixAwtOglFragmentDot25PanelAdaptive(
                        gpuOps);

        fragmentDot25PanelHiLo16 =
                new PhoenixAwtOglFragmentDot25PanelHiLo16(
                        gpuOps);

        fragmentDot25PanelHdr16 =
                new PhoenixAwtOglFragmentDot25PanelHdr16(
                        gpuOps);

        fragmentDot25PanelSub5 =
                new PhoenixAwtOglFragmentDot25PanelSub5(
                        fragmentDot25PanelAdaptive);

        fragmentDot25PanelGrouped =
                new PhoenixAwtOglFragmentDot25PanelGrouped(
                        fragmentDot25PanelAdaptive);

        fragmentDot25PanelPackedG3 =
                new PhoenixAwtOglFragmentDot25PanelPackedG3(
                        gpuOps);

        fragmentDot25MatrixPackedG3 =
                new PhoenixAwtOglFragmentDot25MatrixPackedG3(
                        gpuOps);

        fragmentDot24MatrixCenteredG6 =
                new PhoenixAwtOglFragmentDot24MatrixCenteredG6(
                        gpuOps);

        fragmentDot25Panel36 =
                new PhoenixAwtOglFragmentDot25Panel36(
                        gpuOps);

        fragmentDot25Panel54 =
                new PhoenixAwtOglFragmentDot25Panel54(
                        gpuOps);

        nativeComputeBridge =
                new PhoenixAwtOglNativeComputeBridge();

        residentCopyProbe =
                new PhoenixAwtOglResidentCopyProbe(
                        imageOpExecutor,
                        gpuOps);

        renderQueueProbe =
                new PhoenixAwtOglRenderQueueProbe(
                        graphicsConfiguration,
                        gpuGateway);

        jvmCompatibilityProbe =
                new PhoenixAwtOglJvmCompatibilityProbe();

        stockComputeBoundaryProbe =
                new PhoenixAwtOglStockComputeBoundaryProbe();

        computeQueryProbe =
                new PhoenixAwtOglComputeQueryProbe(
                        graphicsConfiguration,
                        gpuGateway);

        computeBufferLifecycleProbe =
                new PhoenixAwtOglComputeBufferLifecycleProbe(
                        graphicsConfiguration,
                        gpuGateway,
                        surfaceInspector);

        computeStorageBufferContractProbe =
                new PhoenixAwtOglComputeStorageBufferContractProbe(
                        graphicsConfiguration,
                        gpuGateway);

        computeExecutionContractProbe =
                new PhoenixAwtOglComputeExecutionContractProbe(
                        graphicsConfiguration,
                        gpuGateway);

        kaiTensorDispatchProbe =
                new PhoenixAwtOglKaiTensorDispatchProbe(
                        graphicsConfiguration,
                        gpuGateway);
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    @Override
    public synchronized void initialize() {

        if (initialized) {
            return;
        }

        transport.certify();

        capabilities =
                capabilitiesProbe.probe(
                        transport);

        nativeComputeCapabilities =
                transport.invoke(
                        "java2d-native-compute-capabilities",
                        nativeComputeBridge::probe);

        boolean physicalCompute =
                capabilities.isOpenGL43OrNewer()
                && nativeComputeCapabilities.ready();

        info =
                new PhoenixGpuInfo(
                        capabilities.vendor(),
                        capabilities.renderer(),
                        capabilities.version(),
                        "",
                        capabilities.major(),
                        capabilities.minor(),
                        physicalCompute,
                        physicalCompute,
                        physicalCompute ? nativeComputeCapabilities.maxSsboBytes() : 0L,
                        physicalCompute ? nativeComputeCapabilities.maxGroupsX() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxGroupsY() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxGroupsZ() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxGroupSizeX() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxGroupSizeY() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxGroupSizeZ() : 0,
                        physicalCompute ? nativeComputeCapabilities.maxInvocations() : 0);

        initialized =
                true;

        System.out.println(
                "[PHOENIX-GPU] backend initialized in AWT-resource mode");

        System.out.println(
                "[PHOENIX-GPU] adapter="
                + capabilities.adapterId());

        System.out.println(
                "[PHOENIX-GPU] OpenGL="
                + capabilities.major()
                + "."
                + capabilities.minor());

        System.out.println(
                "[PHOENIX-GPU] context.gl43+="
                + capabilities.isOpenGL43OrNewer());

        System.out.println(
                "[PHOENIX-GPU] awt.execution.transport=READY");

        System.out.println(
                "[PHOENIX-GPU] surface.resource.transport=READY");

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.transport=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.family=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] composable.ops.pipeline=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.interstage=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.copy.transport=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] renderqueue.command.transport=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] renderqueue.compute.protocol=V"
                + PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION);

        System.out.println(
                "[PHOENIX-GPU] runtime.jvm.compatibility=PENDING-PROBE");

        System.out.println(
                "[PHOENIX-GPU] compute.stock.java2d.boundary=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] compute.runtime.java.decoder=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.lifecycle=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.contract=PENDING-CERTIFICATION");
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.contract=PENDING-CERTIFICATION");
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.dispatch=PENDING-CERTIFICATION");

        System.out.println(
                "[PHOENIX-GPU] compute.stock.java2d.general=PENDING-CAPABILITY");

        System.out.println(
                "[PHOENIX-GPU] compute.java2d.nativeBridge.present="
                + nativeComputeBridge.isPresent());

        System.out.println(
                "[PHOENIX-GPU] compute.java2d.nativeBridge.discovery="
                + nativeComputeBridge.discoveryDetail());

        System.out.println(
                "[PHOENIX-GPU] runtime.java.home="
                + System.getProperty("java.home", ""));

        System.out.println(
                "[PHOENIX-GPU] compute.java2d.nativeBridge.ready="
                + nativeComputeCapabilities.ready());

        System.out.println(
                "[PHOENIX-GPU] compute.java2d.nativeBridge.detail="
                + nativeComputeCapabilities.detail());

        System.out.println(
                "[PHOENIX-GPU] compute.transport="
                + (nativeComputeCapabilities.ready() ? "READY" : "PENDING"));
    }


    @Override
    public synchronized void shutdown() {

        if (nativeComputeCapabilities.ready()) {
            for (PhoenixAwtOglComputeProgram program : programs.values()) {
                if (!program.isReleased()) {
                    nativeComputeBridge.deleteProgram(program.nativeHandle());
                    program.markReleased();
                }
            }
            for (PhoenixAwtOglStorageBuffer buffer : storageBuffers.values()) {
                if (!buffer.isReleased()) {
                    nativeComputeBridge.deleteBuffer(buffer.nativeHandle());
                    buffer.markReleased();
                }
            }
        }

        programs.clear();
        programCache.clear();
        storageBuffers.clear();
        tensorBuffers.clear();

        for (PhoenixAwtOglBuffer buffer :
                buffers.values()) {

            buffer.release();
        }

        buffers.clear();

        initialized = false;
        capabilities = null;
        shaderResult = null;
        shaderFamilyResult = null;
        composableOpsResult = null;
        residentCopyResult = null;
        renderQueueResult = null;
        jvmCompatibilityResult = null;
        stockComputeBoundaryResult = null;
        computeQueryResult = null;
        computeBufferLifecycleResult = null;
        computeStorageBufferContractResult = null;
        computeExecutionContractResult = null;
        kaiTensorDispatchResult = null;
        nativeComputeCapabilities =
                PhoenixAwtOglNativeComputeBridge.Capabilities.unavailable("shutdown");
        info = null;
    }


    @Override
    public boolean isInitialized() {
        return initialized;
    }


    // =========================================================
    // STATUS
    // =========================================================

    public boolean isCommandTransportReady() {

        return transport.isCertified();
    }


    public boolean isSurfaceResourceTransportReady() {

        return initialized;
    }


    /**
     * Ejecuta y certifica el fragment shader que ya forma parte
     * del backend OpenGL de Java2D para BufferedImageOp.
     *
     * No compila GLSL desde Phoenix y no usa binding directo.
     */
    public synchronized PhoenixAwtOglShaderProbe.Result
    certifyJava2DFragmentShader() {

        ensureInitialized();

        if (shaderResult != null
                && shaderResult.shaderPathCertified()) {

            return shaderResult;
        }

        shaderResult =
                shaderProbe.certify();

        System.out.println(
                "[PHOENIX-GPU] java2d.biop.capability="
                + shaderResult.biopShaderCapability());

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.surface="
                + shaderResult.surfaceType()
                + " textureTarget=0x"
                + Integer.toHexString(
                        shaderResult.textureTarget()));

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.output.maxDelta="
                + shaderResult.maxRgbDelta());

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.transport="
                + (shaderResult.shaderPathCertified()
                        ? "READY"
                        : "UNAVAILABLE"));

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.detail="
                + shaderResult.detail());

        return shaderResult;
    }


    public boolean isJava2DFragmentShaderReady() {

        PhoenixAwtOglShaderProbe.Result result =
                shaderResult;

        return result != null
                && result.shaderPathCertified();
    }


    /**
     * V6.32.0: certifica las otras familias de shader BIOP que ya
     * forman parte del backend OpenGL de Java2D:
     *
     * - LookupOp
     * - ConvolveOp 3x3
     * - ConvolveOp 5x5
     *
     * Junto con RescaleOp (V6.32.0), esto certifica las cuatro
     * variantes útiles expuestas por la ruta OGLBufImgOps actual.
     */
    public synchronized PhoenixAwtOglShaderFamilyProbe.Result
    certifyJava2DShaderFamily() {

        ensureInitialized();

        if (shaderFamilyResult != null
                && shaderFamilyResult.allCertified()) {

            return shaderFamilyResult;
        }

        shaderFamilyResult =
                shaderFamilyProbe.certify();

        logPrimitive(
                shaderFamilyResult.lookup());

        logPrimitive(
                shaderFamilyResult.convolve3x3());

        logPrimitive(
                shaderFamilyResult.convolve5x5());

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.family="
                + shaderFamilyResult.certifiedCount()
                + "/"
                + shaderFamilyResult.primitiveCount()
                + " "
                + (shaderFamilyResult.allCertified()
                        ? "READY"
                        : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.parameter.transport="
                + (shaderFamilyResult.allCertified()
                        ? "READY"
                        : "INCOMPLETE"));

        return shaderFamilyResult;
    }


    public boolean isJava2DShaderFamilyReady() {

        PhoenixAwtOglShaderFamilyProbe.Result result =
                shaderFamilyResult;

        return result != null
                && result.allCertified();
    }


    /**
     * API Phoenix de operaciones GPU reutilizables sobre las primitivas
     * fragment-shader que ya certificamos en Java2D.
     */
    public PhoenixAwtGpuOps gpuOps() {

        ensureInitialized();

        return gpuOps;
    }


    /**
     * V6.32.0: capacidad tensorial GPGPU sobre el fragment shader stock
     * de Java2D. Es independiente de supportsCompute(), reservado para
     * SSBO/GL_COMPUTE_SHADER general.
     */
    public boolean supportsFragmentTensorCompute() {
        return initialized
                && isJava2DShaderFamilyReady();
    }


    /** Ejecuta un dot-product de 25 elementos por TEXTURE -> BIOP -> FBO. */
    public PhoenixAwtOglFragmentDot25.Result executeFragmentDot25(
            float[] weights,
            float[] vector) {

        ensureInitialized();

        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }

        return fragmentDot25.execute(weights, vector);
    }


    /** V6.32.0: ejecuta 16 dots de 25 elementos en hasta dos fragment passes. */
    public PhoenixAwtOglFragmentDot25Panel.Result executeFragmentDot25Panel(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25Panel.execute(weights, vector);
    }


    /** V6.32.0: ejecuta panel16 con ganancia adaptativa de precisión. */
    public PhoenixAwtOglFragmentDot25PanelAdaptive.Result executeFragmentDot25PanelAdaptive(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelAdaptive.execute(weights, vector);
    }


    /** V6.32.0: panel16 q16 hi/lo + adaptive output gain. */
    public PhoenixAwtOglFragmentDot25PanelHiLo16.Result executeFragmentDot25PanelHiLo16(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelHiLo16.execute(weights, vector);
    }


    /** V6.32.0: panel16 Q8 con reconstruccion HDR multi-exposure. */
    public PhoenixAwtOglFragmentDot25PanelHdr16.Result executeFragmentDot25PanelHdr16(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelHdr16.execute(weights, vector);
    }


    /** V6.32.0: cinco sub-dots de 5 taps con adaptive-Q8 por grupo. */
    public PhoenixAwtOglFragmentDot25PanelSub5.Result executeFragmentDot25PanelSub5(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelSub5.execute(weights, vector);
    }


    /** V6.32.0: dot25 split into balanced adaptive-Q8 groups. */
    public PhoenixAwtOglFragmentDot25PanelGrouped.Result executeFragmentDot25PanelGrouped(
            float[][] weights,
            float[] vector,
            int groups) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelGrouped.execute(weights, vector, groups);
    }


    /**
     * V6.32.0: packs the 16xG3 partial rows into one physical panel so the
     * three balanced groups share the same stock-Java2D fragment passes.
     */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.Result executeFragmentDot25PanelPackedG3(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelPackedG3.execute(weights, vector);
    }

    /**
     * V6.32.0: several independent packed-G3 chunks share one resident
     * atlas readback. Kernels remain independent; only the FBO->host boundary
     * is batched through AWT/Java2D.
     */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.BatchResult
            executeFragmentDot25PanelPackedG3Batch(
                    float[][][] weightsBatch,
                    float[][] vectorBatch,
                    int atlasColumns) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelPackedG3.executeBatch(
                weightsBatch, vectorBatch, atlasColumns);
    }


    /**
     * V6.32.0 production AWT MATVEC batch. The physical arithmetic is the
     * same stock Java2D texture -> ConvolveOp -> FBO path, but CPU reference
     * dots are deliberately omitted so this can be used as an authoritative
     * KAI backend rather than a shadow/certification probe.
     */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.ProductionBatchResult
            executeFragmentDot25PanelPackedG3ProductionBatch(
                    float[][][] weightsBatch,
                    float[][] vectorBatch,
                    int atlasColumns) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelPackedG3.executeProductionBatch(
                weightsBatch, vectorBatch, atlasColumns);
    }


    /**
     * V6.32.0 matrix-wide production AWT MATVEC batch.  Every batch item is
     * one 25-column chunk containing all output rows; the Java2D result is
     * compacted GPU-resident before readback.
     */
    public PhoenixAwtOglFragmentDot25MatrixPackedG3.MatrixBatchResult
            executeFragmentDot25MatrixPackedG3ProductionBatch(
                    float[][] weightsFlatBatch,
                    int rows,
                    float[][] vectorBatch,
                    int atlasColumns) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25MatrixPackedG3.executeBatch(
                weightsFlatBatch, rows, vectorBatch, atlasColumns);
    }


    /**
     * V6.32.0 RGB3-row centered signed production MATVEC. Weight textures are
     * token-independent and may be reused by identity across prompt vectors.
     */
    public PhoenixAwtOglFragmentDot24MatrixCenteredG6.MatrixBatchResult
            executeFragmentDot24MatrixCenteredG6ProductionBatch(
                    float[][] weightsFlatBatch,
                    int rows,
                    float[][] vectorBatch,
                    int atlasColumns) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot24MatrixCenteredG6.executeBatch(
                weightsFlatBatch, rows, vectorBatch, atlasColumns);
    }

    /** V6.32.0: CPU-only byte/FBO model for packed G3. */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.CpuEstimate
            estimateFragmentDot25PanelPackedG3Cpu(
                    float[][] weights,
                    float[] vector) {
        return fragmentDot25PanelPackedG3.estimateCpuOnly(weights, vector);
    }

    /** V6.32.0: CPU-only byte/FBO model for sign-folded packed G3. */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.CpuEstimate
            estimateFragmentDot25PanelPackedG3SignedCpu(
                    float[][] weights,
                    float[] vector) {
        return fragmentDot25PanelPackedG3.estimateSignedCpuOnly(weights, vector);
    }


    /** V6.32.0: isolated-row byte/FBO estimates for multi-row minimax refine. */
    public PhoenixAwtOglFragmentDot25PanelPackedG3.IsolatedRowsCpuEstimate
            estimateFragmentDot25PanelPackedG3SignedIsolatedRowsCpu(
                    float[][] weights,
                    float[] vector) {
        return fragmentDot25PanelPackedG3.estimateSignedIsolatedRowsCpu(weights, vector);
    }


    /** V6.32.0: balanced groups with local per-group weight scaling. */
    public PhoenixAwtOglFragmentDot25PanelGrouped.Result executeFragmentDot25PanelGroupedLocalWeights(
            float[][] weights,
            float[] vector,
            int groups) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelGrouped.executeLocalWeightScale(weights, vector, groups);
    }


    /** V6.32.0: local grouped scale with one isolated logical row. */
    public PhoenixAwtOglFragmentDot25PanelGrouped.Result executeFragmentDot25PanelGroupedLocalWeightsIsolatedRow(
            float[][] weights,
            float[] vector,
            int groups,
            int isolatedRow) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25PanelGrouped.executeLocalWeightScaleIsolatedRow(
                weights, vector, groups, isolatedRow);
    }



    /**
     * V6.32.0: CPU-only numerical estimate for local grouped isolated-row
     * refinement. No GPU command is issued; this is only a selector model.
     */
    public PhoenixAwtOglFragmentDot25PanelGrouped.CpuEstimate
            estimateFragmentDot25PanelGroupedLocalWeightsIsolatedRowCpu(
                    float[][] weights,
                    float[] vector,
                    int groups,
                    int isolatedRow) {
        return fragmentDot25PanelGrouped.estimateLocalWeightScaleIsolatedRowCpu(
                weights, vector, groups, isolatedRow);
    }

    /** V6.32.0: ejecuta 36 dots de 25 elementos usando solo R/G. */
    public PhoenixAwtOglFragmentDot25Panel36.Result executeFragmentDot25Panel36(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25Panel36.execute(weights, vector);
    }


    /** V6.32.0: ejecuta 54 dots de 25 elementos en hasta dos fragment passes. */
    public PhoenixAwtOglFragmentDot25Panel54.Result executeFragmentDot25Panel54(
            float[][] weights,
            float[] vector) {

        ensureInitialized();
        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException(
                        "Java2D 5x5 fragment shader is not certified");
            }
        }
        return fragmentDot25Panel54.execute(weights, vector);
    }


    /**
     * V6.32.0: certifica primero el transporte puro FBO/RTT -> FBO dejando
     * que Graphics2D seleccione la primitiva stock de Java2D, sin BufferedImageOp.
     *
     * Esto separa residencia GPU de la compatibilidad de los BIOP shaders
     * con una fuente RTT.
     */
    public synchronized PhoenixAwtOglResidentCopyProbe.Result
    certifyResidentCopyTransport() {

        ensureInitialized();

        if (residentCopyResult != null
                && residentCopyResult.certified()) {

            return residentCopyResult;
        }

        residentCopyResult =
                residentCopyProbe.certify(
                        createComposableSourceImage());

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.copy.firstStage.maxDelta="
                + printablePipelineDelta(
                        residentCopyResult.firstStageDelta()));

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.copy.transition.1.maxDelta="
                + printablePipelineDelta(
                        residentCopyResult.firstCopyDelta()));

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.copy.transition.2.maxDelta="
                + printablePipelineDelta(
                        residentCopyResult.secondCopyDelta()));

        System.out.println(
                "[PHOENIX-GPU] gpu.resident.copy.transport="
                + (residentCopyResult.certified()
                        ? "READY"
                        : "FAILED")
                + " transitions="
                + residentCopyResult.residentTransitions()
                + " verificationReadbacks="
                + residentCopyResult.verificationReadbacks()
                + " usedAsStageInput=false"
                + " surface="
                + residentCopyResult.surfaceType()
                + " textureTarget=0x"
                + Integer.toHexString(
                        residentCopyResult.textureTarget()));

        return residentCopyResult;
    }


    /**
     * V6.32.0: certifica composición segura de varias operaciones Phoenix.
     *
     * Se conserva la familia útil de V6.32.0:
     *   AFFINE -> LOOKUP -> WEIGHTED_NEIGHBORHOOD_3X3
     *
     * Cada etapa entra por OGLBufImgOps con managed TEXTURE. Entre etapas se
     * usa el HOST_BRIDGE ya certificado. La residencia FBO->FBO se certifica
     * por separado con certifyResidentCopyTransport().
     */
    public synchronized PhoenixAwtGpuPipeline.Result
    certifyComposableGpuOps() {

        ensureInitialized();

        if (!isJava2DFragmentShaderReady()) {
            PhoenixAwtOglShaderProbe.Result result = certifyJava2DFragmentShader();
            if (!result.shaderPathCertified()) {
                throw new IllegalStateException("RESCALE fragment shader is not certified");
            }
        }

        if (!isJava2DShaderFamilyReady()) {
            PhoenixAwtOglShaderFamilyProbe.Result result = certifyJava2DShaderFamily();
            if (!result.allCertified()) {
                throw new IllegalStateException("Java2D shader family is not fully certified");
            }
        }

        if (composableOpsResult != null && composableOpsResult.certified()) {
            return composableOpsResult;
        }

        System.out.println(
                "[PHOENIX-GPU] resident.biop.fboSource=UNSUPPORTED-DISABLED "
                + "reason=STOCK_OGLBUFIMGOPS_REQUIRES_TEXTURE_SOURCE");

        System.out.println(
                "[PHOENIX-GPU] resident.biop.directIsoBlit=DISABLED "
                + "reason=NATIVE_CRASH_BOUNDARY_V6.32.0");

        System.out.println(
                "[PHOENIX-GPU] composable.ops.safeMode=HOST_BRIDGE");

        PhoenixAwtGpuPipeline pipeline =
                gpuOps.pipeline()
                        .then(
                                gpuOps.affine(
                                        new float[]{0.80f, 0.90f, 0.70f},
                                        new float[]{20.0f, 12.0f, 28.0f}))
                        .then(
                                gpuOps.lookup(
                                        buildComposableLookupTable()))
                        .then(
                                gpuOps.weightedNeighborhood3x3(
                                        new float[]{
                                                0.0f, 0.125f, 0.0f,
                                                0.125f, 0.5f, 0.125f,
                                                0.0f, 0.125f, 0.0f
                                        }));

        composableOpsResult = pipeline.execute(createComposableSourceImage());

        for (PhoenixAwtGpuPipeline.StageResult stage : composableOpsResult.stages()) {
            System.out.println(
                    "[PHOENIX-GPU] composable.ops.stage."
                    + (stage.index() + 1)
                    + "." + stage.name()
                    + "=" + (stage.certified() ? "READY" : "FAILED")
                    + " maxDelta=" + printablePipelineDelta(stage.maxRgbDelta())
                    + " source=" + stage.sourceSurfaceType()
                    + " destination=" + stage.surfaceType()
                    + " mode=" + stage.residentSamplingMode()
                    + " textureTarget=0x"
                    + Integer.toHexString(stage.textureTarget()));
        }

        System.out.println(
                "[PHOENIX-GPU] composable.ops.pipeline="
                + composableOpsResult.certifiedStages()
                + "/" + composableOpsResult.stageCount()
                + " " + (composableOpsResult.certified() ? "READY" : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] composable.ops.interstage="
                + composableOpsResult.interStageResidency()
                + " hostBridgeCount=" + composableOpsResult.hostBridgeCount());

        System.out.println(
                "[PHOENIX-GPU] composable.ops.verification.readbacks="
                + composableOpsResult.verificationReadbackCount());

        System.out.println(
                "[PHOENIX-GPU] composable.ops.final.maxDelta="
                + composableOpsResult.finalMaxRgbDelta());

        return composableOpsResult;
    }


    /**
     * V6.32.0: certifica que Phoenix puede colocar un comando stock en el
     * RenderBuffer de OGLRenderQueue mientras OGLUtilities mantiene activo
     * el shared context y que el flush vuelve a una Queue Flusher sana.
     *
     * El opcode usado es SYNC=76, ya soportado por Java2D. Los frames/opcodes
     * lógicos Phoenix definidos en PhoenixAwtOglComputeProtocol nunca se
     * emiten como opcodes privados desconocidos hacia el decoder stock.
     */
    public synchronized PhoenixAwtOglRenderQueueProbe.Result
    certifyRenderQueueCommandTransport() {

        ensureInitialized();

        if (renderQueueResult != null
                && renderQueueResult.certified()) {
            return renderQueueResult;
        }

        renderQueueResult = renderQueueProbe.certify();

        System.out.println(
                "[PHOENIX-GPU] renderqueue.pipe.exported="
                + renderQueueResult.pipeExported());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.pipe.open="
                + renderQueueResult.pipeOpen());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.stock.sync.opcode="
                + renderQueueResult.stockSyncOpcode());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.command.encoded.bytes="
                + renderQueueResult.encodedBytes());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.flush.thread="
                + renderQueueResult.threadName());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.flush.qft="
                + renderQueueResult.queueFlusherThread());

        System.out.println(
                "[PHOENIX-GPU] renderqueue.command.transport="
                + (renderQueueResult.certified()
                        ? "READY"
                        : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] renderqueue.command.detail="
                + renderQueueResult.detail());

        return renderQueueResult;
    }


    public boolean isRenderQueueCommandTransportReady() {
        PhoenixAwtOglRenderQueueProbe.Result result = renderQueueResult;
        return result != null && result.certified();
    }


    /**
     * V6.32.0: certifica compatibilidad sobre la JVM stock que esté ejecutando
     * Phoenix, sin depender del proveedor.
     */
    public synchronized PhoenixAwtOglJvmCompatibilityProbe.Result
    probeJvmCompatibility() {

        ensureInitialized();
        jvmCompatibilityResult = jvmCompatibilityProbe.probe();

        System.out.println("[PHOENIX-GPU] runtime.jvm.vendor=" + jvmCompatibilityResult.javaVendor());
        System.out.println("[PHOENIX-GPU] runtime.jvm.vm=" + jvmCompatibilityResult.vmName());
        System.out.println("[PHOENIX-GPU] runtime.jvm.version=" + jvmCompatibilityResult.javaVersion());
        System.out.println("[PHOENIX-GPU] runtime.jvm.stockJava2dReady=" + jvmCompatibilityResult.stockJava2dReady());
        System.out.println("[PHOENIX-GPU] runtime.jvm.vendorNeutral=" + jvmCompatibilityResult.vendorNeutral());
        System.out.println("[PHOENIX-GPU] runtime.jvm.patchedJvmRequired=" + jvmCompatibilityResult.patchedJvmRequired());
        System.out.println("[PHOENIX-GPU] runtime.jvm.externalNativeLibraryRequired=" + jvmCompatibilityResult.externalNativeLibraryRequired());
        System.out.println("[PHOENIX-GPU] runtime.jvm.directOpenGLBindingAllowed=" + jvmCompatibilityResult.directOpenGLBindingAllowed());
        System.out.println("[PHOENIX-GPU] runtime.jvm.compatibility="
                + (jvmCompatibilityResult.stockJava2dReady() ? "READY" : "UNAVAILABLE"));
        System.out.println("[PHOENIX-GPU] runtime.jvm.compatibility.detail=" + jvmCompatibilityResult.detail());
        return jvmCompatibilityResult;
    }

    /**
     * V6.32.0: fija la frontera portable. Solo se usan primitivas stock de
     * Java2D; nunca se emiten opcodes privados al decoder OGL de la JVM.
     */
    public synchronized PhoenixAwtOglStockComputeBoundaryProbe.Result
    certifyStockJava2dBoundary() {

        ensureInitialized();
        if (renderQueueResult == null || !renderQueueResult.certified()) {
            certifyRenderQueueCommandTransport();
        }
        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        stockComputeBoundaryResult = stockComputeBoundaryProbe.certify(
                jvmCompatibilityResult, capabilities, renderQueueResult);

        PhoenixAwtOglStockComputeBoundaryProbe.Result result = stockComputeBoundaryResult;
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.boundary="
                + (result.certified() ? "READY" : "INCOMPLETE"));
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.customOpcodeEmission="
                + result.customRenderQueueOpcodeEmission());
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.patchedJvmRequired="
                + result.patchedJvmRequired());
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.externalNativeLibraryRequired="
                + result.externalNativeLibraryRequired());
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.generalComputeExposed="
                + result.generalComputeExposed());
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.cpuFallbackRequired="
                + result.cpuFallbackRequired());
        System.out.println("[PHOENIX-GPU] compute.stock.java2d.boundary.detail=" + result.detail());
        return result;
    }

    public boolean isStockJava2dBoundaryReady() {
        PhoenixAwtOglStockComputeBoundaryProbe.Result result = stockComputeBoundaryResult;
        return result != null && result.certified();
    }

    /**
     * V6.32.0 conserva la certificación del primer comando Phoenix compute.
     *
     * QUERY_CAPABILITIES se codifica con el framing V1 y se decodifica
     * dentro del Java2D Queue Flusher, con PhoenixAwtComputeContext activo.
     * El frame NO se entrega al decoder nativo stock mientras no exista una
     * extensión Phoenix compatible en java.desktop.
     */
    public synchronized PhoenixAwtOglComputeQueryProbe.Result
    certifyComputeProtocolQuery() {

        ensureInitialized();

        if (computeQueryResult != null
                && computeQueryResult.certified()) {
            return computeQueryResult;
        }

        if (renderQueueResult == null
                || !renderQueueResult.certified()) {
            certifyRenderQueueCommandTransport();
        }

        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        computeQueryResult = computeQueryProbe.certify(
                capabilities,
                renderQueueResult != null && renderQueueResult.certified(),
                jvmCompatibilityResult);

        PhoenixAwtOglComputeCapabilities queryCapabilities =
                computeQueryResult.capabilities();

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.frame.magic="
                + PhoenixAwtOglComputeProtocol.hex(
                        PhoenixAwtOglComputeProtocol.FRAME_MAGIC));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.version="
                + PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION);

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.opcode="
                + PhoenixAwtOglComputeProtocol.hex(
                        computeQueryResult.opcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(
                        computeQueryResult.opcode()));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.sequence="
                + computeQueryResult.sequence());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.encoded.bytes="
                + computeQueryResult.encodedBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.frame.valid="
                + computeQueryResult.frameValid());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.context.active="
                + computeQueryResult.contextActive());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.thread="
                + computeQueryResult.threadName());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.qft="
                + computeQueryResult.queueFlusherThread());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.recognized="
                + computeQueryResult.recognized());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.stockDecoderEmission="
                + computeQueryResult.emittedToStockNativeDecoder());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.transport="
                + (computeQueryResult.certified()
                        ? "READY"
                        : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] compute.runtime.java.decoder="
                + (computeQueryResult.certified()
                        ? "READY"
                        : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] compute.stock.java2d.general="
                + (queryCapabilities != null && queryCapabilities.computeAvailable()
                        ? "READY"
                        : "UNAVAILABLE"));

        if (queryCapabilities != null) {
            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.gl43="
                    + queryCapabilities.openGL43OrNewer());

            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.renderqueue="
                    + queryCapabilities.renderQueueTransportReady());

            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.stockJava2dReady="
                    + queryCapabilities.stockJava2dReady());

            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.vendorNeutralRuntime="
                    + queryCapabilities.vendorNeutralRuntime());

            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.compute="
                    + queryCapabilities.computeAvailable());

            System.out.println(
                    "[PHOENIX-GPU] compute.capabilities.ssbo="
                    + queryCapabilities.storageBuffersAvailable());
        }

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.query.detail="
                + computeQueryResult.detail());

        return computeQueryResult;
    }


    public boolean isComputeProtocolQueryReady() {
        PhoenixAwtOglComputeQueryProbe.Result result = computeQueryResult;
        return result != null && result.certified();
    }


    /**
     * V6.32.0 conserva CREATE/UPLOAD/DOWNLOAD/RELEASE del protocolo V1.
     *
     * Los comandos se decodifican dentro del Java2D Queue Flusher. El efecto
     * físico usa una superficie acelerada AWT/Java2D real y mantiene un
     * roundtrip exacto de bytes. Esto certifica el lifecycle del protocolo,
     * pero NO habilita SSBO ni compute dispatch.
     */
    public synchronized PhoenixAwtOglComputeBufferLifecycleProbe.Result
    certifyComputeProtocolBufferLifecycle() {

        ensureInitialized();

        if (computeBufferLifecycleResult != null
                && computeBufferLifecycleResult.certified()) {
            return computeBufferLifecycleResult;
        }

        if (computeQueryResult == null
                || !computeQueryResult.certified()) {
            certifyComputeProtocolQuery();
        }

        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        computeBufferLifecycleResult =
                computeBufferLifecycleProbe.certify(
                        capabilities,
                        renderQueueResult != null && renderQueueResult.certified(),
                        jvmCompatibilityResult,
                        computeQueryResult != null && computeQueryResult.certified());

        PhoenixAwtOglComputeBufferLifecycleProbe.Result result =
                computeBufferLifecycleResult;

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.create.opcode="
                + PhoenixAwtOglComputeProtocol.hex(result.createOpcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(result.createOpcode())
                + " frameBytes="
                + result.createFrameBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.upload.opcode="
                + PhoenixAwtOglComputeProtocol.hex(result.uploadOpcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(result.uploadOpcode())
                + " frameBytes="
                + result.uploadFrameBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.download.opcode="
                + PhoenixAwtOglComputeProtocol.hex(result.downloadOpcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(result.downloadOpcode())
                + " frameBytes="
                + result.downloadFrameBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.release.opcode="
                + PhoenixAwtOglComputeProtocol.hex(result.releaseOpcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(result.releaseOpcode())
                + " frameBytes="
                + result.releaseFrameBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.thread="
                + result.threadName());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.qft="
                + result.queueFlusherThread());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.context.active="
                + result.contextActive());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.stockDecoderEmission="
                + result.emittedToStockNativeDecoder());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.resource.kind="
                + result.surfaceType()
                + " textureTarget=0x"
                + Integer.toHexString(result.textureTarget()));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.resource.accelerated="
                + result.acceleratedResource());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.resource.storageBuffer="
                + result.storageBuffer());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.roundtrip="
                + result.roundTrip()
                + " bytes="
                + result.bufferBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.release="
                + (result.released() ? "READY" : "FAILED"));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.lifecycle="
                + (result.certified() ? "READY" : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.buffer.detail="
                + result.detail());

        return result;
    }


    public boolean isComputeProtocolBufferLifecycleReady() {
        PhoenixAwtOglComputeBufferLifecycleProbe.Result result =
                computeBufferLifecycleResult;
        return result != null && result.certified();
    }


    /**
     * V6.32.0: certifica el contrato STORAGE/SSBO del protocolo V1.
     *
     * El objetivo de esta iteración NO es fingir un SSBO con una superficie
     * Java2D. Se certifica que CREATE_BUFFER(kind=STORAGE):
     *
     * - llega al decoder Java-side dentro de Java2D Queue Flusher;
     * - queda tipado inequívocamente como STORAGE;
     * - requiere una capacidad general de compute/storage;
     * - no permite materialización SURFACE/FBO;
     * - no se entrega como opcode privado al decoder stock.
     *
     * La creación física de SSBO permanece bloqueada mientras Java2D stock no
     * exponga una primitiva reutilizable desde la misma puerta AWT.
     */
    public synchronized PhoenixAwtOglComputeStorageBufferContractProbe.Result
    certifyComputeProtocolStorageBufferContract() {

        ensureInitialized();

        if (computeStorageBufferContractResult != null
                && computeStorageBufferContractResult.certified()) {
            return computeStorageBufferContractResult;
        }

        if (computeBufferLifecycleResult == null
                || !computeBufferLifecycleResult.certified()) {
            certifyComputeProtocolBufferLifecycle();
        }

        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        computeStorageBufferContractResult =
                computeStorageBufferContractProbe.certify(
                        capabilities,
                        renderQueueResult != null && renderQueueResult.certified(),
                        jvmCompatibilityResult,
                        computeQueryResult != null && computeQueryResult.certified(),
                        computeBufferLifecycleResult != null
                                && computeBufferLifecycleResult.certified());

        PhoenixAwtOglComputeStorageBufferContractProbe.Result result =
                computeStorageBufferContractResult;

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.create.opcode="
                + PhoenixAwtOglComputeProtocol.hex(result.opcode())
                + " name="
                + PhoenixAwtOglComputeProtocol.nameOf(result.opcode())
                + " frameBytes="
                + result.frameBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.request.bytes="
                + result.requestedBytes());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.frame.valid="
                + result.frameValid());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.recognized="
                + result.recognized());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.context.active="
                + result.contextActive());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.thread="
                + result.threadName());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.qft="
                + result.queueFlusherThread());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.stockDecoderEmission="
                + result.emittedToStockNativeDecoder());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.resource.kind="
                + result.resourceKind());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.storageBufferRequested="
                + result.storageBufferRequested());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.generalComputeRequired="
                + result.generalComputeRequired());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.materializationAllowed="
                + result.materializationAllowed());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.stockJava2dReady="
                + result.stockJava2dReady());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.stockJava2dComputeAvailable="
                + result.stockJava2dComputeAvailable());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.patchedJvmRequired="
                + result.patchedJvmRequired());

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.contract="
                + (result.certified() ? "READY" : "INCOMPLETE"));

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.storage.detail="
                + result.detail());

        return result;
    }


    public boolean isComputeProtocolStorageBufferContractReady() {
        PhoenixAwtOglComputeStorageBufferContractProbe.Result result =
                computeStorageBufferContractResult;
        return result != null && result.certified();
    }


    /**
     * V6.32.0: conserva el contrato Java-side de ejecución compute V1.
     *
     * Se certifican COMPILE_PROGRAM, BIND_STORAGE, SET_UNIFORM, DISPATCH,
     * MEMORY_BARRIER y RELEASE_PROGRAM dentro de Java2D Queue Flusher. En una
     * JVM stock quedan bloqueados porque Java2D no expone compute general:
     * generalComputeRequired=true, executionAllowed=false.
     */
    public synchronized PhoenixAwtOglComputeExecutionContractProbe.Result
    certifyComputeProtocolExecutionContract() {

        ensureInitialized();

        if (computeExecutionContractResult != null
                && computeExecutionContractResult.certified()) {
            return computeExecutionContractResult;
        }

        if (computeStorageBufferContractResult == null
                || !computeStorageBufferContractResult.certified()) {
            certifyComputeProtocolStorageBufferContract();
        }

        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        computeExecutionContractResult = computeExecutionContractProbe.certify(
                capabilities,
                renderQueueResult != null && renderQueueResult.certified(),
                jvmCompatibilityResult,
                computeStorageBufferContractResult != null
                        && computeStorageBufferContractResult.certified());

        PhoenixAwtOglComputeExecutionContractProbe.Result result =
                computeExecutionContractResult;

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.commands="
                + result.commandCount());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.frames.valid="
                + result.framesValid());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.frameBytes.total="
                + result.totalFrameBytes());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.program.sourceBytes="
                + result.sourceBytes());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.bind.storage="
                + result.binding());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.dispatch.groups="
                + result.groupsX() + "x" + result.groupsY() + "x" + result.groupsZ());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.recognized="
                + result.recognized());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.context.active="
                + result.contextActive());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.thread="
                + result.threadName());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.qft="
                + result.queueFlusherThread());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.stockDecoderEmission="
                + result.emittedToStockNativeDecoder());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.generalComputeRequired="
                + result.generalComputeRequired());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.executionAllowed="
                + result.executionAllowed());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.stockJava2dComputeAvailable="
                + result.stockJava2dComputeAvailable());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.patchedJvmRequired="
                + result.patchedJvmRequired());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.contract="
                + (result.certified() ? "READY" : "INCOMPLETE"));
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.execution.detail="
                + result.detail());

        return result;
    }


    public boolean isComputeProtocolExecutionContractReady() {
        PhoenixAwtOglComputeExecutionContractProbe.Result result =
                computeExecutionContractResult;
        return result != null && result.certified();
    }


    /**
     * V6.32.0 conserva la traducción de una operación tensorial KAI F32
     * a una transacción STORAGE/program/dispatch completa del protocolo V1.
     *
     * El plan se decodifica dentro de Java2D Queue Flusher y queda gated sobre
     * cualquier JVM stock. No afirma ejecución física ni cambia supportsCompute().
     */
    public synchronized PhoenixAwtOglKaiTensorDispatchProbe.Result
    certifyKaiTensorDispatchContract() {

        ensureInitialized();

        if (kaiTensorDispatchResult != null
                && kaiTensorDispatchResult.certified()) {
            return kaiTensorDispatchResult;
        }

        if (computeExecutionContractResult == null
                || !computeExecutionContractResult.certified()) {
            certifyComputeProtocolExecutionContract();
        }

        if (jvmCompatibilityResult == null) {
            probeJvmCompatibility();
        }

        kaiTensorDispatchResult = kaiTensorDispatchProbe.certify(
                capabilities,
                renderQueueResult != null && renderQueueResult.certified(),
                jvmCompatibilityResult,
                computeStorageBufferContractResult != null
                        && computeStorageBufferContractResult.certified(),
                computeExecutionContractResult != null
                        && computeExecutionContractResult.certified());

        PhoenixAwtOglKaiTensorDispatchProbe.Result result =
                kaiTensorDispatchResult;

        PhoenixAwtOglKaiTensorDispatchPlan plan = result.plan();

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.dispatch.contract="
                + (result.certified() ? "READY" : "INCOMPLETE"));

        if (plan != null) {
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.operation="
                    + plan.operation());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.type="
                    + plan.tensorType()
                    + " ggmlId=" + plan.tensorType().ggmlId());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.elements="
                    + plan.elementCount());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.bytes="
                    + plan.tensorBytes());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.io="
                    + plan.inputTensorCount() + "->" + plan.outputTensorCount());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.localSize="
                    + plan.localSizeX());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.dispatch.groups="
                    + plan.groupsX() + "x" + plan.groupsY() + "x" + plan.groupsZ());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.commands="
                    + plan.commandCount());
            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.kai.tensor.frameBytes.total="
                    + plan.totalFrameBytes());
        }

        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.frames.valid="
                + result.framesValid());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.recognized="
                + result.recognized());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.context.active="
                + result.contextActive());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.thread="
                + result.threadName());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.qft="
                + result.queueFlusherThread());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.stockDecoderEmission="
                + result.emittedToStockNativeDecoder());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.storage.gated="
                + result.storageCreatesGated());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.execution.gated="
                + result.executionOpsGated());
        System.out.println(
                "[PHOENIX-GPU] compute.protocol.kai.tensor.detail="
                + result.detail());

        return result;
    }


    public boolean isKaiTensorDispatchContractReady() {
        PhoenixAwtOglKaiTensorDispatchProbe.Result result =
                kaiTensorDispatchResult;
        return result != null && result.certified();
    }


    public boolean isComposableGpuOpsReady() {

        PhoenixAwtGpuPipeline.Result result =
                composableOpsResult;

        return result != null
                && result.certified();
    }


    private static String printablePipelineDelta(
            int delta) {

        return delta == Integer.MAX_VALUE
                ? "UNAVAILABLE"
                : Integer.toString(delta);
    }


    private static byte[][] buildComposableLookupTable() {

        byte[][] table = new byte[3][256];

        for (int c = 0; c < table.length; c++) {
            for (int i = 0; i < 256; i++) {
                int mapped = Math.min(255, Math.max(0, (i * 9) / 10 + 12 + c));
                table[c][i] = (byte) mapped;
            }
        }

        return table;
    }


    private static java.awt.image.BufferedImage
    createComposableSourceImage() {

        final int width =
                32;

        final int height =
                32;

        java.awt.image.BufferedImage image =
                new java.awt.image.BufferedImage(
                        width,
                        height,
                        java.awt.image.BufferedImage.TYPE_INT_RGB);

        for (int y = 0;
                y < height;
                y++) {

            for (int x = 0;
                    x < width;
                    x++) {

                int red =
                        (x * 13 + y * 7 + 23)
                        & 0xff;

                int green =
                        (x * 5 + y * 19 + 47)
                        & 0xff;

                int blue =
                        (x * 17 + y * 3 + 89)
                        & 0xff;

                image.setRGB(
                        x,
                        y,
                        (red << 16)
                        | (green << 8)
                        | blue);
            }
        }

        return image;
    }


    private static byte[][]
    createComposableLookupTable() {

        byte[][] table =
                new byte[3][256];

        for (int i = 0;
                i < 256;
                i++) {

            table[0][i] =
                    (byte) Math.min(
                            255,
                            i + 8);

            table[1][i] =
                    (byte) Math.max(
                            0,
                            i - 6);

            table[2][i] =
                    (byte) Math.min(
                            255,
                            (i * 7) / 8 + 12);
        }

        return table;
    }


    private static void logPrimitive(
            PhoenixAwtOglShaderFamilyProbe.PrimitiveResult primitive) {

        System.out.println(
                "[PHOENIX-GPU] fragment.shader.primitive."
                + primitive.name()
                + "="
                + (primitive.certified()
                        ? "READY"
                        : "UNAVAILABLE")
                + " maxDelta="
                + primitive.maxRgbDelta()
                + " surface="
                + primitive.surfaceType()
                + " textureTarget=0x"
                + Integer.toHexString(
                        primitive.textureTarget()));
    }


    public String java2DShaderCapabilities() {

        PhoenixAwtOglShaderProbe.Result result =
                shaderResult;

        return result != null
                ? result.contextCapabilities()
                : "";
    }


    public boolean isOpenGL43OrNewer() {

        ensureInitialized();

        return capabilities != null
                && capabilities.isOpenGL43OrNewer();
    }


    public String adapterId() {

        ensureInitialized();

        return capabilities != null
                ? capabilities.adapterId()
                : "";
    }


    public String describeBuffer(
            PhoenixGpuBuffer buffer) {

        PhoenixAwtOglBuffer target =
                requireSurfaceBuffer(
                        buffer);

        return "PhoenixAwtOglBuffer{"
                + "id="
                + target.id()
                + ", bytes="
                + target.sizeBytes()
                + ", dimensions="
                + target.width()
                + "x"
                + target.height()
                + ", accelerated="
                + target.isAccelerated()
                + ", surfaceType="
                + target.surfaceTypeName()
                + ", textureTarget=0x"
                + Integer.toHexString(
                        target.textureTarget())
                + '}';
    }


    // =========================================================
    // CAPABILITIES
    // =========================================================

    @Override
    public PhoenixGpuInfo getInfo() {

        ensureInitialized();

        return info;
    }


    @Override
    public boolean supportsCompute() {
        return initialized
                && nativeComputeCapabilities.ready();
    }


    @Override
    public boolean supportsStorageBuffers() {
        return supportsCompute()
                && nativeComputeCapabilities.ssbo();
    }


    @Override
    public long maxStorageBufferBytes() {
        return supportsStorageBuffers()
                ? nativeComputeCapabilities.maxSsboBytes()
                : 0L;
    }


    @Override
    public int maxWorkGroupsX() {
        return supportsCompute() ? nativeComputeCapabilities.maxGroupsX() : 0;
    }


    @Override
    public int maxWorkGroupsY() {
        return supportsCompute() ? nativeComputeCapabilities.maxGroupsY() : 0;
    }


    @Override
    public int maxWorkGroupsZ() {
        return supportsCompute() ? nativeComputeCapabilities.maxGroupsZ() : 0;
    }


    // =========================================================
    // SURFACE + STORAGE BUFFERS
    // =========================================================

    /**
     * Fuerza un recurso SURFACE/FBO de Java2D. Se usa para conservar las
     * certificaciones históricas de Phoenix aunque el backend compute esté
     * disponible.
     */
    public synchronized PhoenixGpuBuffer createSurfaceBuffer(long bytes) {
        ensureInitialized();
        long id = bufferIds.incrementAndGet();
        PhoenixAwtOglBuffer buffer = new PhoenixAwtOglBuffer(
                id, bytes, PhoenixGpuBufferUsage.GENERIC,
                "awt-surface-buffer-" + id, graphicsConfiguration,
                gpuGateway, surfaceInspector);
        buffers.put(id, buffer);
        return buffer;
    }

    @Override
    public synchronized PhoenixGpuBuffer createBuffer(long bytes) {
        ensureInitialized();
        if (!supportsStorageBuffers()) {
            return createSurfaceBuffer(bytes);
        }
        if (bytes < 0L || bytes > maxStorageBufferBytes()) {
            throw new IllegalArgumentException("Invalid SSBO size: " + bytes);
        }
        long physicalBytes = Math.max(4L, (bytes + 3L) & ~3L);
        long nativeHandle = computeInvoke(
                "ssbo-create", () -> nativeComputeBridge.createBuffer(physicalBytes));
        long id = bufferIds.incrementAndGet();
        PhoenixAwtOglStorageBuffer buffer = new PhoenixAwtOglStorageBuffer(
                id, nativeHandle, bytes, physicalBytes,
                PhoenixGpuBufferUsage.GENERIC, "ssbo-" + id);
        storageBuffers.put(id, buffer);
        return buffer;
    }

    @Override
    public PhoenixGpuBuffer createBuffer(ByteBuffer data) {
        Objects.requireNonNull(data, "data");
        ByteBuffer source = data.duplicate();
        PhoenixGpuBuffer buffer = createBuffer(source.remaining());
        upload(buffer, source);
        return buffer;
    }

    @Override
    public void upload(PhoenixGpuBuffer buffer, ByteBuffer data) {
        upload(buffer, 0L, data);
    }

    @Override
    public void upload(PhoenixGpuBuffer buffer, long offset, ByteBuffer data) {
        ensureInitialized();
        Objects.requireNonNull(data, "data");
        if (buffer instanceof PhoenixAwtOglStorageBuffer target) {
            target.ensureAlive();
            ByteBuffer source = data.duplicate();
            checkRange(target.sizeBytes(), offset, source.remaining());
            computeRun("ssbo-upload", () ->
                    nativeComputeBridge.upload(target.nativeHandle(), offset, source));
            return;
        }
        requireSurfaceBuffer(buffer).upload(offset, data);
    }

    @Override
    public ByteBuffer download(PhoenixGpuBuffer buffer) {
        Objects.requireNonNull(buffer, "buffer");
        return download(buffer, 0L, buffer.sizeBytes());
    }

    @Override
    public ByteBuffer download(PhoenixGpuBuffer buffer, long offset, long bytes) {
        ensureInitialized();
        if (buffer instanceof PhoenixAwtOglStorageBuffer source) {
            source.ensureAlive();
            checkRange(source.sizeBytes(), offset, bytes);
            if (bytes > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Readback too large: " + bytes);
            }
            return computeInvoke("ssbo-download", () ->
                    nativeComputeBridge.download(source.nativeHandle(), offset, (int) bytes));
        }
        return requireSurfaceBuffer(buffer).download(offset, bytes);
    }

    @Override
    public synchronized PhoenixGpuBuffer uploadTensor(
            String name, ByteBuffer data, long byteSize,
            KAITensorType type, long[] shape) {
        ensureInitialized();
        if (!supportsStorageBuffers()) throw computePending();
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(data, "data");
        if (byteSize != data.remaining()) {
            throw new IllegalArgumentException(
                    "Tensor byteSize mismatch for " + name + ": "
                    + byteSize + " != " + data.remaining());
        }
        PhoenixAwtOglStorageBuffer old = tensorBuffers.get(name);
        if (old != null && !old.isReleased() && old.sizeBytes() == byteSize) {
            upload(old, data);
            return old;
        }
        if (old != null) release(old);
        long physicalBytes = Math.max(4L, (byteSize + 3L) & ~3L);
        if (physicalBytes > maxStorageBufferBytes()) {
            throw new IllegalArgumentException(
                    "Tensor exceeds maximum SSBO size: " + name + " bytes=" + byteSize);
        }
        long nativeHandle = computeInvoke(
                "tensor-create", () -> nativeComputeBridge.createBuffer(physicalBytes));
        long id = bufferIds.incrementAndGet();
        PhoenixAwtOglStorageBuffer buffer = new PhoenixAwtOglStorageBuffer(
                id, nativeHandle, byteSize, physicalBytes,
                PhoenixGpuBufferUsage.MODEL_WEIGHT, name);
        storageBuffers.put(id, buffer);
        tensorBuffers.put(name, buffer);
        upload(buffer, data);
        return buffer;
    }

    @Override
    public synchronized PhoenixGpuBuffer findTensor(String name) {
        PhoenixAwtOglStorageBuffer buffer = tensorBuffers.get(name);
        return buffer != null && !buffer.isReleased() ? buffer : null;
    }

    // =========================================================
    // COMPUTE PROGRAMS
    // =========================================================

    @Override
    public PhoenixGpuProgram compileCompute(String source) {
        return compileCompute("compute-" + Integer.toHexString(source.hashCode()), source);
    }

    @Override
    public synchronized PhoenixGpuProgram compileCompute(String name, String source) {
        ensureInitialized();
        if (!supportsCompute()) throw computePending();
        Objects.requireNonNull(source, "source");
        String cacheKey = (name == null ? "compute" : name) + ':' + Integer.toHexString(source.hashCode());
        PhoenixAwtOglComputeProgram cached = programCache.get(cacheKey);
        if (cached != null && cached.isValid()) return cached;
        long nativeHandle = computeInvoke(
                "compute-compile", () -> nativeComputeBridge.compile(source));
        if (nativeHandle == 0L) {
            throw new IllegalStateException("OpenGL compute program compilation/link failed: " + name);
        }
        long id = programIds.incrementAndGet();
        PhoenixAwtOglComputeProgram program = new PhoenixAwtOglComputeProgram(
                id, nativeHandle, name, "READY: java.desktop OpenGL compute bridge");
        programs.put(id, program);
        programCache.put(cacheKey, program);
        return program;
    }

    @Override
    public void bindStorageBuffer(int binding, PhoenixGpuBuffer buffer) {
        PhoenixAwtOglStorageBuffer target = requireStorageBuffer(buffer);
        computeRun("ssbo-bind", () -> nativeComputeBridge.bind(binding, target.nativeHandle()));
    }

    @Override
    public void setInt(PhoenixGpuProgram program, String name, int value) {
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        computeRun("uniform-int", () -> nativeComputeBridge.setInt(target.nativeHandle(), name, value));
    }

    @Override
    public void setFloat(PhoenixGpuProgram program, String name, float value) {
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        computeRun("uniform-float", () -> nativeComputeBridge.setFloat(target.nativeHandle(), name, value));
    }

    @Override
    public void setInts(PhoenixGpuProgram program, String name, int... values) {
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        int[] copy = values == null ? new int[0] : values.clone();
        computeRun("uniform-ints", () -> nativeComputeBridge.setInts(target.nativeHandle(), name, copy));
    }

    @Override
    public void setFloats(PhoenixGpuProgram program, String name, float... values) {
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        float[] copy = values == null ? new float[0] : values.clone();
        computeRun("uniform-floats", () -> nativeComputeBridge.setFloats(target.nativeHandle(), name, copy));
    }

    @Override
    public void dispatch(PhoenixGpuProgram program, int groupsX, int groupsY, int groupsZ) {
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        if (groupsX <= 0 || groupsY <= 0 || groupsZ <= 0
                || groupsX > maxWorkGroupsX() || groupsY > maxWorkGroupsY()
                || groupsZ > maxWorkGroupsZ()) {
            throw new IllegalArgumentException(
                    "Invalid compute dispatch: " + groupsX + 'x' + groupsY + 'x' + groupsZ);
        }
        computeRun("compute-dispatch", () ->
                nativeComputeBridge.dispatch(target.nativeHandle(), groupsX, groupsY, groupsZ));
    }

    @Override
    public void memoryBarrier() {
        ensureInitialized();
        if (!supportsCompute()) throw computePending();
        computeRun("compute-barrier", nativeComputeBridge::barrier);
    }

    // =========================================================
    // SYNCHRONIZE / RELEASE
    // =========================================================

    @Override
    public void synchronize() {
        ensureInitialized();
        if (supportsCompute()) {
            computeRun("compute-finish", nativeComputeBridge::finishGpu);
        } else {
            transport.execute("java2d-synchronize", PhoenixAwtComputeContext::requireActive);
        }
    }

    @Override
    public synchronized void release(PhoenixGpuBuffer buffer) {
        if (buffer == null || buffer.isReleased()) return;
        if (buffer instanceof PhoenixAwtOglStorageBuffer target) {
            computeRun("ssbo-delete", () -> nativeComputeBridge.deleteBuffer(target.nativeHandle()));
            target.markReleased();
            storageBuffers.remove(target.id());
            tensorBuffers.values().removeIf(v -> v == target);
            return;
        }
        PhoenixAwtOglBuffer target = requireSurfaceBuffer(buffer);
        target.release();
        buffers.remove(target.id());
    }

    @Override
    public synchronized void release(PhoenixGpuProgram program) {
        if (program == null || program.isReleased()) return;
        PhoenixAwtOglComputeProgram target = requireProgram(program);
        // Cached kernels intentionally live for the backend lifetime.
        if (programCache.containsValue(target)) return;
        computeRun("program-delete", () -> nativeComputeBridge.deleteProgram(target.nativeHandle()));
        target.markReleased();
        programs.remove(target.id());
    }

    @Override
    public synchronized void releaseModel(long modelId) {
        // KAI currently owns one active model per backend instance. Model
        // weights are therefore all entries in tensorBuffers.
        for (PhoenixAwtOglStorageBuffer buffer :
                java.util.List.copyOf(tensorBuffers.values())) {
            release(buffer);
        }
        tensorBuffers.clear();
    }

    // =========================================================
    // INTERNAL
    // =========================================================

    private PhoenixAwtOglBuffer requireSurfaceBuffer(PhoenixGpuBuffer buffer) {
        Objects.requireNonNull(buffer, "buffer");
        if (!(buffer instanceof PhoenixAwtOglBuffer result)) {
            throw new IllegalArgumentException(
                    "Buffer is not an AWT/Java2D SURFACE resource");
        }
        result.ensureAlive();
        return result;
    }

    private PhoenixAwtOglStorageBuffer requireStorageBuffer(PhoenixGpuBuffer buffer) {
        Objects.requireNonNull(buffer, "buffer");
        if (!(buffer instanceof PhoenixAwtOglStorageBuffer result)) {
            throw new IllegalArgumentException("Buffer is not a Phoenix SSBO");
        }
        result.ensureAlive();
        return result;
    }

    private PhoenixAwtOglComputeProgram requireProgram(PhoenixGpuProgram program) {
        Objects.requireNonNull(program, "program");
        if (!(program instanceof PhoenixAwtOglComputeProgram result)) {
            throw new IllegalArgumentException("Program does not belong to Phoenix AWT backend");
        }
        result.ensureAlive();
        return result;
    }

    private static void checkRange(long size, long offset, long bytes) {
        if (offset < 0L || bytes < 0L || offset > size || bytes > size - offset) {
            throw new IndexOutOfBoundsException(
                    "GPU buffer range offset=" + offset + " bytes=" + bytes + " size=" + size);
        }
    }

    private void computeRun(String name, Runnable action) {
        if (PhoenixAwtComputeContext.isActive()) {
            action.run();
        } else {
            transport.execute(name, action);
        }
    }

    private <T> T computeInvoke(String name, java.util.function.Supplier<T> action) {
        if (PhoenixAwtComputeContext.isActive()) {
            return action.get();
        }
        return transport.invoke(name, action);
    }

    private UnsupportedOperationException computePending() {

        ensureInitialized();

        return new UnsupportedOperationException(
                COMPUTE_PENDING);
    }


    private void ensureInitialized() {

        if (!initialized) {

            throw new IllegalStateException(
                    "PhoenixAwtOglCompute is not initialized");
        }
    }
}
