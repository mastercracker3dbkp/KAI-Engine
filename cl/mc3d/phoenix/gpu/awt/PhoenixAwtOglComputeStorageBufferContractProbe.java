package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica el contrato STORAGE sin confundir una superficie AWT con
 * un SSBO y sin exigir una JVM modificada.
 */
public final class PhoenixAwtOglComputeStorageBufferContractProbe {

    private static final long TEST_BYTES = 4096L;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;
    private final PhoenixAwtOglComputeCommandDecoder decoder;

    public PhoenixAwtOglComputeStorageBufferContractProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gateway) {
        this.graphicsConfiguration = Objects.requireNonNull(graphicsConfiguration, "graphicsConfiguration");
        this.gateway = Objects.requireNonNull(gateway, "gateway");
        this.decoder = new PhoenixAwtOglComputeCommandDecoder();
    }

    public Result certify(
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean queryCertified,
            boolean surfaceBufferLifecycleCertified) {

        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");

        if (!renderQueueTransportReady) return Result.failure("RenderQueue command transport must be certified first");
        if (!queryCertified) return Result.failure("QUERY_CAPABILITIES must be certified first");
        if (!surfaceBufferLifecycleCertified) return Result.failure("SURFACE buffer lifecycle must be certified first");

        PhoenixAwtOglComputeCommand command = PhoenixAwtOglComputeCommand.createBuffer(
                6L, TEST_BYTES, PhoenixGpuBufferUsage.WORKSPACE,
                PhoenixAwtOglComputeBufferKind.STORAGE);

        ByteBuffer encoded = command.encode();
        boolean frameValid = command.validateEncoded(encoded);
        AtomicReference<PhoenixAwtOglComputeCommandDecoder.Response> response = new AtomicReference<>();
        AtomicReference<String> failure = new AtomicReference<>();

        boolean accepted = gateway.withSharedContext(graphicsConfiguration, () -> {
            try {
                response.set(decoder.decode(command, oglCapabilities, renderQueueTransportReady, jvmCompatibility));
            } catch (RuntimeException ex) {
                failure.set(ex.getClass().getSimpleName() + ": " + ex.getMessage());
            }
        });

        PhoenixAwtOglComputeCommandDecoder.Response decoded = response.get();
        PhoenixAwtOglComputeBufferOperation operation = decoded != null ? decoded.bufferOperation() : null;

        boolean gateCorrect = operation != null
                && operation.bufferKind() == PhoenixAwtOglComputeBufferKind.STORAGE
                && operation.storageBuffer()
                && operation.generalComputeRequired()
                && !operation.materializationAllowed()
                && "STORAGE_BUFFER_UNEXPOSED_BY_STOCK_JAVA2D".equals(operation.resourceKind());

        boolean certified = accepted
                && failure.get() == null
                && frameValid
                && decoded != null
                && decoded.recognized()
                && decoded.contextActive()
                && decoded.queueFlusherThread()
                && !decoded.emittedToStockNativeDecoder()
                && decoded.opcode() == PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER
                && decoded.protocolVersion() == PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION
                && gateCorrect
                && jvmCompatibility.vendorNeutral()
                && !jvmCompatibility.patchedJvmRequired();

        return new Result(
                certified, frameValid, command.opcode(), command.encodedBytes(), TEST_BYTES,
                decoded != null && decoded.recognized(),
                decoded != null && decoded.contextActive(),
                decoded != null && decoded.queueFlusherThread(),
                decoded != null ? decoded.threadName() : "",
                decoded != null && decoded.emittedToStockNativeDecoder(),
                operation != null && operation.storageBuffer(),
                operation != null && operation.generalComputeRequired(),
                operation != null && operation.materializationAllowed(),
                jvmCompatibility.stockJava2dReady(),
                false,
                jvmCompatibility.patchedJvmRequired(),
                operation != null ? operation.resourceKind() : "UNKNOWN",
                certified
                        ? "Phoenix STORAGE contract certified on stock JVM; physical SSBO is not exposed by current Java2D primitives"
                        : failure.get() != null ? failure.get()
                        : decoded != null ? decoded.detail()
                        : "STORAGE buffer request was not decoded");
    }

    public record Result(
            boolean certified,
            boolean frameValid,
            int opcode,
            int frameBytes,
            long requestedBytes,
            boolean recognized,
            boolean contextActive,
            boolean queueFlusherThread,
            String threadName,
            boolean emittedToStockNativeDecoder,
            boolean storageBufferRequested,
            boolean generalComputeRequired,
            boolean materializationAllowed,
            boolean stockJava2dReady,
            boolean stockJava2dComputeAvailable,
            boolean patchedJvmRequired,
            String resourceKind,
            String detail) {
        private static Result failure(String detail) {
            return new Result(false, false, PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER,
                    0, 0L, false, false, false, "", false, false,
                    true, false, false, false, false, "UNKNOWN", detail);
        }
    }
}
