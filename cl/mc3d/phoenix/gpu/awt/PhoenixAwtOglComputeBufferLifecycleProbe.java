package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixAwtGpuGateway;
import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.awt.GraphicsConfiguration;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * V6.32.0: certifica el ciclo de vida de buffer del protocolo Phoenix compute
 * sin fingir que la superficie Java2D sea un SSBO.
 *
 * El flujo certificado es:
 *
 * frame Phoenix -> decoder Java-side en Java2D Queue Flusher
 *              -> materialización por ruta AWT/Java2D
 *              -> superficie acelerada TEXTURE/FBO
 *
 * Los opcodes Phoenix NO se emiten al decoder nativo stock.
 */
public final class PhoenixAwtOglComputeBufferLifecycleProbe {

    private static final long TEST_BUFFER_ID =
            0x6100000000000001L;

    private static final int TEST_BYTES =
            96;

    private final GraphicsConfiguration graphicsConfiguration;
    private final PhoenixAwtGpuGateway gateway;
    private final PhoenixAwtOglSurfaceInspector surfaceInspector;
    private final PhoenixAwtOglComputeCommandDecoder decoder;

    public PhoenixAwtOglComputeBufferLifecycleProbe(
            GraphicsConfiguration graphicsConfiguration,
            PhoenixAwtGpuGateway gateway,
            PhoenixAwtOglSurfaceInspector surfaceInspector) {

        this.graphicsConfiguration = Objects.requireNonNull(
                graphicsConfiguration,
                "graphicsConfiguration");

        this.gateway = Objects.requireNonNull(
                gateway,
                "gateway");

        this.surfaceInspector = Objects.requireNonNull(
                surfaceInspector,
                "surfaceInspector");

        this.decoder = new PhoenixAwtOglComputeCommandDecoder();
    }


    public Result certify(
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean queryCertified) {

        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");

        if (!renderQueueTransportReady) {
            return Result.failure(
                    "RenderQueue command transport must be certified first");
        }

        if (!queryCertified) {
            return Result.failure(
                    "QUERY_CAPABILITIES must be certified first");
        }

        byte[] expected = new byte[TEST_BYTES];

        for (int i = 0; i < expected.length; i++) {
            expected[i] = (byte) ((i * 37 + 11) & 0xff);
        }

        PhoenixAwtOglBuffer buffer = null;

        try {
            PhoenixAwtOglComputeCommand create =
                    PhoenixAwtOglComputeCommand.createBuffer(
                            2L,
                            TEST_BYTES,
                            PhoenixGpuBufferUsage.GENERIC);

            Decoded createDecoded =
                    decode(
                            create,
                            oglCapabilities,
                            renderQueueTransportReady,
                            jvmCompatibility);

            if (!createDecoded.certified()
                    || createDecoded.response().bufferOperation() == null
                    || createDecoded.response().bufferOperation().bytes()
                            != TEST_BYTES
                    || createDecoded.response().bufferOperation().storageBuffer()
                    || createDecoded.response().bufferOperation().bufferKind()
                            != PhoenixAwtOglComputeBufferKind.SURFACE
                    || !createDecoded.response().bufferOperation().materializationAllowed()) {

                return Result.failure(
                        "CREATE_BUFFER protocol decode failed");
            }

            /*
             * La creación física se hace DESPUÉS del decode, por la misma
             * ruta AWT/Java2D certificada en V5.x. Esto evita anidar una
             * adquisición surface-context dentro del shared-context del
             * Queue Flusher.
             */
            buffer = new PhoenixAwtOglBuffer(
                    TEST_BUFFER_ID,
                    TEST_BYTES,
                    PhoenixGpuBufferUsage.GENERIC,
                    "protocol-buffer-v6.2.0",
                    graphicsConfiguration,
                    gateway,
                    surfaceInspector);

            if (!buffer.isAccelerated()) {
                return Result.failure(
                        "CREATE_BUFFER materialized a non-accelerated resource");
            }

            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.buffer.layout"
                    + " bytes=" + TEST_BYTES
                    + " bytesPerPixel=3"
                    + " dimensions=" + buffer.width() + "x" + buffer.height()
                    + " mode=LINEAR_ROWS");

            PhoenixAwtOglComputeCommand upload =
                    PhoenixAwtOglComputeCommand.uploadBuffer(
                            3L,
                            buffer.id(),
                            0L,
                            ByteBuffer.wrap(expected));

            Decoded uploadDecoded =
                    decode(
                            upload,
                            oglCapabilities,
                            renderQueueTransportReady,
                            jvmCompatibility);

            if (!uploadDecoded.certified()
                    || uploadDecoded.response().bufferOperation() == null
                    || uploadDecoded.response().bufferOperation().bufferToken()
                            != buffer.id()
                    || uploadDecoded.response().bufferOperation().bytes()
                            != TEST_BYTES) {

                return Result.failure(
                        "UPLOAD_BUFFER protocol decode failed");
            }

            buffer.upload(
                    0L,
                    ByteBuffer.wrap(expected));

            PhoenixAwtOglComputeCommand download =
                    PhoenixAwtOglComputeCommand.downloadBuffer(
                            4L,
                            buffer.id(),
                            0L,
                            TEST_BYTES);

            Decoded downloadDecoded =
                    decode(
                            download,
                            oglCapabilities,
                            renderQueueTransportReady,
                            jvmCompatibility);

            if (!downloadDecoded.certified()
                    || downloadDecoded.response().bufferOperation() == null
                    || downloadDecoded.response().bufferOperation().bufferToken()
                            != buffer.id()
                    || downloadDecoded.response().bufferOperation().bytes()
                            != TEST_BYTES) {

                return Result.failure(
                        "DOWNLOAD_BUFFER protocol decode failed");
            }

            ByteBuffer readback =
                    buffer.download(
                            0L,
                            TEST_BYTES);

            byte[] actual = new byte[readback.remaining()];
            readback.get(actual);

            boolean roundTrip =
                    Arrays.equals(
                            expected,
                            actual);

            int mismatchCount = 0;
            int firstMismatch = -1;
            int maxUnsignedDelta = 0;

            int compared =
                    Math.min(
                            expected.length,
                            actual.length);

            for (int i = 0; i < compared; i++) {

                int e = expected[i] & 0xff;
                int a = actual[i] & 0xff;

                if (e != a) {

                    mismatchCount++;

                    if (firstMismatch < 0) {
                        firstMismatch = i;
                    }

                    maxUnsignedDelta =
                            Math.max(
                                    maxUnsignedDelta,
                                    Math.abs(e - a));
                }
            }

            mismatchCount +=
                    Math.abs(
                            expected.length
                            - actual.length);

            System.out.println(
                    "[PHOENIX-GPU] compute.protocol.buffer.roundtrip.diagnostics"
                    + " expectedBytes="
                    + expected.length
                    + " actualBytes="
                    + actual.length
                    + " mismatchCount="
                    + mismatchCount
                    + " firstMismatch="
                    + firstMismatch
                    + " maxUnsignedDelta="
                    + maxUnsignedDelta
                    + " volatileRestorations="
                    + buffer.restorationCount());

            if (firstMismatch >= 0
                    && firstMismatch < expected.length
                    && firstMismatch < actual.length) {

                int mismatchPixel = firstMismatch / 3;
                int mismatchChannel = firstMismatch % 3;
                int mismatchX = mismatchPixel % buffer.width();
                int mismatchY = mismatchPixel / buffer.width();

                System.out.println(
                        "[PHOENIX-GPU] compute.protocol.buffer.roundtrip.firstMismatch"
                        + " index="
                        + firstMismatch
                        + " pixel="
                        + mismatchPixel
                        + " x="
                        + mismatchX
                        + " y="
                        + mismatchY
                        + " channel="
                        + (mismatchChannel == 0 ? "R" : mismatchChannel == 1 ? "G" : "B")
                        + " expected="
                        + (expected[firstMismatch] & 0xff)
                        + " actual="
                        + (actual[firstMismatch] & 0xff));
            }

            PhoenixAwtOglComputeCommand release =
                    PhoenixAwtOglComputeCommand.releaseBuffer(
                            5L,
                            buffer.id());

            Decoded releaseDecoded =
                    decode(
                            release,
                            oglCapabilities,
                            renderQueueTransportReady,
                            jvmCompatibility);

            if (!releaseDecoded.certified()
                    || releaseDecoded.response().bufferOperation() == null
                    || releaseDecoded.response().bufferOperation().bufferToken()
                            != buffer.id()) {

                return Result.failure(
                        "RELEASE_BUFFER protocol decode failed");
            }

            String surfaceType =
                    buffer.surfaceTypeName();

            int textureTarget =
                    buffer.textureTarget();

            buffer.release();

            boolean released =
                    buffer.isReleased();

            boolean certified =
                    createDecoded.certified()
                    && uploadDecoded.certified()
                    && downloadDecoded.certified()
                    && releaseDecoded.certified()
                    && roundTrip
                    && released
                    && !"UNKNOWN".equals(surfaceType);

            return new Result(
                    certified,
                    createDecoded.response().opcode(),
                    uploadDecoded.response().opcode(),
                    downloadDecoded.response().opcode(),
                    releaseDecoded.response().opcode(),
                    createDecoded.response().encodedBytes(),
                    uploadDecoded.response().encodedBytes(),
                    downloadDecoded.response().encodedBytes(),
                    releaseDecoded.response().encodedBytes(),
                    createDecoded.response().threadName(),
                    createDecoded.response().queueFlusherThread()
                            && uploadDecoded.response().queueFlusherThread()
                            && downloadDecoded.response().queueFlusherThread()
                            && releaseDecoded.response().queueFlusherThread(),
                    createDecoded.response().contextActive()
                            && uploadDecoded.response().contextActive()
                            && downloadDecoded.response().contextActive()
                            && releaseDecoded.response().contextActive(),
                    false,
                    TEST_BYTES,
                    roundTrip,
                    released,
                    true,
                    false,
                    surfaceType,
                    textureTarget,
                    certified
                            ? "Phoenix buffer lifecycle protocol certified; resource is AWT/Java2D GPU surface, not SSBO"
                            : "Phoenix buffer lifecycle protocol incomplete");

        } finally {
            if (buffer != null
                    && !buffer.isReleased()) {
                buffer.release();
            }
        }
    }


    private Decoded decode(
            PhoenixAwtOglComputeCommand command,
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility) {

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
                                        renderQueueTransportReady,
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
                && !decoded.emittedToStockNativeDecoder();

        return new Decoded(
                certified,
                frameValid,
                decoded,
                failure.get());
    }


    private record Decoded(
            boolean certified,
            boolean frameValid,
            PhoenixAwtOglComputeCommandDecoder.Response response,
            String failure) {
    }


    public record Result(
            boolean certified,
            int createOpcode,
            int uploadOpcode,
            int downloadOpcode,
            int releaseOpcode,
            int createFrameBytes,
            int uploadFrameBytes,
            int downloadFrameBytes,
            int releaseFrameBytes,
            String threadName,
            boolean queueFlusherThread,
            boolean contextActive,
            boolean emittedToStockNativeDecoder,
            long bufferBytes,
            boolean roundTrip,
            boolean released,
            boolean acceleratedResource,
            boolean storageBuffer,
            String surfaceType,
            int textureTarget,
            String detail) {

        private static Result failure(String detail) {
            return new Result(
                    false,
                    PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER,
                    PhoenixAwtOglComputeProtocol.OP_UPLOAD_BUFFER,
                    PhoenixAwtOglComputeProtocol.OP_DOWNLOAD_BUFFER,
                    PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER,
                    0,
                    0,
                    0,
                    0,
                    "",
                    false,
                    false,
                    false,
                    0L,
                    false,
                    false,
                    false,
                    false,
                    "UNKNOWN",
                    0,
                    detail);
        }
    }
}
