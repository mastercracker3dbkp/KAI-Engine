package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica el primer comando del protocolo Phoenix compute.
 *
 * QUERY_CAPABILITIES se codifica con el framing V1 y se decodifica dentro del
 * Java2D Queue Flusher con PhoenixAwtComputeContext activo. El frame NO se
 * entrega al decoder nativo stock, porque un JDK stock no conoce el opcode.
 */
public final class PhoenixAwtOglComputeQueryProbe {

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;
    private final PhoenixAwtOglComputeCommandDecoder decoder;

    public PhoenixAwtOglComputeQueryProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gateway) {

        this.graphicsConfiguration = Objects.requireNonNull(
                graphicsConfiguration,
                "graphicsConfiguration");

        this.gateway = Objects.requireNonNull(
                gateway,
                "gateway");

        this.decoder = new PhoenixAwtOglComputeCommandDecoder();
    }

    public Result certify(
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility) {

        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");

        if (!renderQueueTransportReady) {
            return Result.failure(
                    "RenderQueue command transport must be certified first");
        }

        PhoenixAwtOglComputeCommand command =
                PhoenixAwtOglComputeCommand.queryCapabilities(1L);

        ByteBuffer encoded = command.encode();
        boolean frameValid = command.validateEncoded(encoded);

        AtomicReference<PhoenixAwtOglComputeCommandDecoder.Response> response =
                new AtomicReference<>();

        AtomicReference<String> failure =
                new AtomicReference<>();

        boolean accepted = gateway.withSharedContext(
                graphicsConfiguration,
                () -> {
                    try {
                        response.set(
                                decoder.decode(
                                        command,
                                        oglCapabilities,
                                        true,
                                        jvmCompatibility));
                    } catch (RuntimeException ex) {
                        failure.set(
                                ex.getClass().getSimpleName()
                                + ": "
                                + ex.getMessage());
                    }
                });

        PhoenixAwtOglComputeCommandDecoder.Response decoded =
                response.get();

        boolean certified =
                accepted
                && failure.get() == null
                && frameValid
                && decoded != null
                && decoded.recognized()
                && decoded.contextActive()
                && decoded.queueFlusherThread()
                && !decoded.emittedToStockNativeDecoder()
                && decoded.opcode()
                        == PhoenixAwtOglComputeProtocol.OP_QUERY_CAPABILITIES
                && decoded.protocolVersion()
                        == PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION
                && decoded.capabilities() != null
                && decoded.capabilities().renderQueueTransportReady();

        return new Result(
                certified,
                frameValid,
                command.opcode(),
                command.sequence(),
                command.encodedBytes(),
                decoded != null && decoded.recognized(),
                decoded != null && decoded.contextActive(),
                decoded != null && decoded.queueFlusherThread(),
                decoded != null ? decoded.threadName() : "",
                decoded != null && decoded.emittedToStockNativeDecoder(),
                decoded != null ? decoded.capabilities() : null,
                certified
                        ? "Phoenix QUERY_CAPABILITIES protocol command certified on Java2D Queue Flusher"
                        : failure.get() != null
                                ? failure.get()
                                : decoded != null
                                        ? decoded.detail()
                                        : "Phoenix compute protocol query was not decoded");
    }

    public record Result(
            boolean certified,
            boolean frameValid,
            int opcode,
            long sequence,
            int encodedBytes,
            boolean recognized,
            boolean contextActive,
            boolean queueFlusherThread,
            String threadName,
            boolean emittedToStockNativeDecoder,
            PhoenixAwtOglComputeCapabilities capabilities,
            String detail) {

        private static Result failure(String detail) {
            return new Result(
                    false,
                    false,
                    PhoenixAwtOglComputeProtocol.OP_QUERY_CAPABILITIES,
                    0L,
                    0,
                    false,
                    false,
                    false,
                    "",
                    false,
                    null,
                    detail);
        }
    }
}
