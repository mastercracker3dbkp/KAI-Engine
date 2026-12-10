package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Decoder Java-side del protocolo Phoenix compute.
 *
 * V6.32.0 conserva el contrato completo del protocolo V1 sobre cualquier JVM stock:
 *
 * - QUERY_CAPABILITIES
 * - CREATE_BUFFER
 * - UPLOAD_BUFFER
 * - DOWNLOAD_BUFFER
 * - RELEASE_BUFFER
 * - COMPILE_PROGRAM / RELEASE_PROGRAM
 * - BIND_STORAGE
 * - SET_UNIFORM
 * - DISPATCH
 * - MEMORY_BARRIER
 *
 * Se ejecuta exclusivamente dentro del Runnable que AWT/Java2D lleva al
 * Java2D Queue Flusher con PhoenixAwtComputeContext activo.
 *
 * Este decoder NO llama OpenGL directamente ni requiere modificar java.desktop.
 * SURFACE se materializa por la ruta AWT/Java2D ya certificada. STORAGE y las
 * operaciones de programa/dispatch se decodifican y validan, pero permanecen
 * bloqueadas mientras Java2D stock no exponga una primitiva general de compute
 * reutilizable desde la misma puerta AWT.
 */
public final class PhoenixAwtOglComputeCommandDecoder {

    public Response decode(
            PhoenixAwtOglComputeCommand command,
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility) {

        Objects.requireNonNull(command, "command");
        Objects.requireNonNull(oglCapabilities, "oglCapabilities");
        Objects.requireNonNull(jvmCompatibility, "jvmCompatibility");

        PhoenixAwtComputeContext.requireActive();

        String threadName = Thread.currentThread().getName();
        boolean qft = "Java2D Queue Flusher".equals(threadName);

        if (command.protocolVersion()
                != PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION) {

            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "Unsupported Phoenix compute protocol version "
                    + command.protocolVersion());
        }

        if (!PhoenixAwtOglComputeProtocol.isKnownOpcode(command.opcode())) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "Unknown Phoenix compute opcode "
                    + PhoenixAwtOglComputeProtocol.hex(command.opcode()));
        }

        return switch (command.opcode()) {
            case PhoenixAwtOglComputeProtocol.OP_QUERY_CAPABILITIES ->
                    decodeQueryCapabilities(
                            command,
                            oglCapabilities,
                            renderQueueTransportReady,
                            jvmCompatibility,
                            qft,
                            threadName);

            case PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER ->
                    decodeCreateBuffer(
                            command,
                            jvmCompatibility,
                            qft,
                            threadName);

            case PhoenixAwtOglComputeProtocol.OP_UPLOAD_BUFFER ->
                    decodeUploadBuffer(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_DOWNLOAD_BUFFER ->
                    decodeDownloadBuffer(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER ->
                    decodeReleaseBuffer(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_COMPILE_PROGRAM ->
                    decodeCompileProgram(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_RELEASE_PROGRAM ->
                    decodeReleaseProgram(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE ->
                    decodeBindStorage(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_SET_UNIFORM ->
                    decodeSetUniform(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_DISPATCH ->
                    decodeDispatch(command, qft, threadName);

            case PhoenixAwtOglComputeProtocol.OP_MEMORY_BARRIER ->
                    decodeMemoryBarrier(command, qft, threadName);

            default ->
                    Response.rejected(
                            command,
                            qft,
                            threadName,
                            "Unhandled Phoenix compute opcode "
                            + PhoenixAwtOglComputeProtocol.nameOf(command.opcode()));
        };
    }


    private static Response decodeQueryCapabilities(
            PhoenixAwtOglComputeCommand command,
            PhoenixAwtOglCapabilitiesProbe.Result oglCapabilities,
            boolean renderQueueTransportReady,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean qft,
            String threadName) {

        if (command.payloadBytes() != 0) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "QUERY_CAPABILITIES payload must be empty");
        }

        /*
         * La compatibilidad de la JVM se informa por separado. compute/SSBO sólo
         * serán true cuando exista una capacidad real expuesta por Java2D stock.
         */
        boolean stockComputeReady = false;

        PhoenixAwtOglComputeCapabilities capabilities =
                new PhoenixAwtOglComputeCapabilities(
                        PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                        oglCapabilities.isOpenGL43OrNewer(),
                        renderQueueTransportReady,
                        jvmCompatibility.stockJava2dReady(),
                        jvmCompatibility.vendorNeutral(),
                        stockComputeReady,
                        stockComputeReady,
                        oglCapabilities.adapterId());

        return Response.accepted(
                command,
                qft,
                threadName,
                capabilities,
                null,
                null,
                "QUERY_CAPABILITIES decoded inside the AWT/Java2D OpenGL door");
    }


    private static Response decodeCreateBuffer(
            PhoenixAwtOglComputeCommand command,
            PhoenixAwtOglJvmCompatibilityProbe.Result jvmCompatibility,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload()
                .order(ByteOrder.nativeOrder());

        if (payload.remaining()
                != PhoenixAwtOglComputeProtocol.CREATE_BUFFER_PAYLOAD_BYTES) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "CREATE_BUFFER payload size mismatch");
        }

        long bytes = payload.getLong();
        int usageOrdinal = payload.getInt();
        int kindId = payload.getInt();

        if (bytes <= 0L) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "CREATE_BUFFER bytes must be > 0");
        }

        PhoenixGpuBufferUsage[] usages =
                PhoenixGpuBufferUsage.values();

        if (usageOrdinal < 0
                || usageOrdinal >= usages.length) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "CREATE_BUFFER usage invalid");
        }

        final PhoenixAwtOglComputeBufferKind kind;

        try {
            kind = PhoenixAwtOglComputeBufferKind.fromProtocolId(kindId);
        } catch (IllegalArgumentException ex) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "CREATE_BUFFER buffer kind invalid: " + kindId);
        }

        if (kind == PhoenixAwtOglComputeBufferKind.SURFACE
                && bytes > PhoenixAwtOglBuffer.MAX_V5_SURFACE_BYTES) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "CREATE_BUFFER bytes unsupported by AWT surface resource: "
                    + bytes);
        }

        if (kind == PhoenixAwtOglComputeBufferKind.STORAGE) {

            PhoenixAwtOglComputeBufferOperation operation =
                    new PhoenixAwtOglComputeBufferOperation(
                            command.opcode(),
                            0L,
                            0L,
                            bytes,
                            usages[usageOrdinal],
                            0,
                            kind,
                            "STORAGE_BUFFER_UNEXPOSED_BY_STOCK_JAVA2D",
                            true,
                            true,
                            false);

            return Response.accepted(
                    command,
                    qft,
                    threadName,
                    null,
                    operation,
                    null,
                    "STORAGE buffer request decoded and gated; stock Java2D exposes no general storage-buffer materialization path");
        }

        PhoenixAwtOglComputeBufferOperation operation =
                new PhoenixAwtOglComputeBufferOperation(
                        command.opcode(),
                        0L,
                        0L,
                        bytes,
                        usages[usageOrdinal],
                        0,
                        kind,
                        "AWT_ACCELERATED_SURFACE",
                        false,
                        false,
                        true);

        return Response.accepted(
                command,
                qft,
                threadName,
                null,
                operation,
                null,
                "CREATE_BUFFER SURFACE decoded; materialization uses certified AWT/Java2D surface path");
    }


    private static Response decodeUploadBuffer(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload()
                .order(ByteOrder.nativeOrder());

        if (payload.remaining()
                < PhoenixAwtOglComputeProtocol.UPLOAD_BUFFER_PREFIX_BYTES) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "UPLOAD_BUFFER payload too small");
        }

        long token = payload.getLong();
        long offset = payload.getLong();
        int dataBytes = payload.getInt();
        int reserved = payload.getInt();

        if (token <= 0L
                || offset < 0L
                || dataBytes < 0
                || reserved != 0
                || payload.remaining() != dataBytes) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "UPLOAD_BUFFER payload invalid");
        }

        PhoenixAwtOglComputeBufferOperation operation =
                new PhoenixAwtOglComputeBufferOperation(
                        command.opcode(),
                        token,
                        offset,
                        dataBytes,
                        null,
                        dataBytes,
                        null,
                        "RESOURCE_BY_TOKEN",
                        false,
                        false,
                        true);

        return Response.accepted(
                command,
                qft,
                threadName,
                null,
                operation,
                null,
                "UPLOAD_BUFFER decoded; bytes remain inline in Phoenix V1 frame");
    }


    private static Response decodeDownloadBuffer(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload()
                .order(ByteOrder.nativeOrder());

        if (payload.remaining()
                != PhoenixAwtOglComputeProtocol.DOWNLOAD_BUFFER_PAYLOAD_BYTES) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "DOWNLOAD_BUFFER payload size mismatch");
        }

        long token = payload.getLong();
        long offset = payload.getLong();
        long bytes = payload.getLong();

        if (token <= 0L
                || offset < 0L
                || bytes < 0L) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "DOWNLOAD_BUFFER payload invalid");
        }

        PhoenixAwtOglComputeBufferOperation operation =
                new PhoenixAwtOglComputeBufferOperation(
                        command.opcode(),
                        token,
                        offset,
                        bytes,
                        null,
                        0,
                        null,
                        "RESOURCE_BY_TOKEN",
                        false,
                        false,
                        true);

        return Response.accepted(
                command,
                qft,
                threadName,
                null,
                operation,
                null,
                "DOWNLOAD_BUFFER decoded");
    }


    private static Response decodeReleaseBuffer(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload()
                .order(ByteOrder.nativeOrder());

        if (payload.remaining()
                != PhoenixAwtOglComputeProtocol.RELEASE_BUFFER_PAYLOAD_BYTES) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "RELEASE_BUFFER payload size mismatch");
        }

        long token = payload.getLong();

        if (token <= 0L) {
            return Response.rejected(
                    command,
                    qft,
                    threadName,
                    "RELEASE_BUFFER token invalid");
        }

        PhoenixAwtOglComputeBufferOperation operation =
                new PhoenixAwtOglComputeBufferOperation(
                        command.opcode(),
                        token,
                        0L,
                        0L,
                        null,
                        0,
                        null,
                        "RESOURCE_BY_TOKEN",
                        false,
                        false,
                        true);

        return Response.accepted(
                command,
                qft,
                threadName,
                null,
                operation,
                null,
                "RELEASE_BUFFER decoded");
    }



    private static Response decodeCompileProgram(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() < PhoenixAwtOglComputeProtocol.COMPILE_PROGRAM_PREFIX_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "COMPILE_PROGRAM payload too small");
        }

        int programType = payload.getInt();
        int nameBytes = payload.getInt();
        int sourceBytes = payload.getInt();
        int reserved = payload.getInt();

        if (programType != 0 || nameBytes <= 0 || sourceBytes <= 0 || reserved != 0
                || payload.remaining() != Math.addExact(nameBytes, sourceBytes)) {
            return Response.rejected(command, qft, threadName,
                    "COMPILE_PROGRAM payload invalid");
        }

        byte[] nameRaw = new byte[nameBytes];
        payload.get(nameRaw);
        byte[] sourceRaw = new byte[sourceBytes];
        payload.get(sourceRaw);

        String name = new String(nameRaw, java.nio.charset.StandardCharsets.UTF_8);
        String source = new String(sourceRaw, java.nio.charset.StandardCharsets.UTF_8);
        if (name.isBlank() || source.isBlank()) {
            return Response.rejected(command, qft, threadName,
                    "COMPILE_PROGRAM name/source must not be blank");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), 0L, 0L, -1, 0, 0, 0, 0,
                        null, 0, name, "", sourceBytes, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "COMPILE_PROGRAM decoded and gated; stock Java2D general compute is not exposed");
    }

    private static Response decodeReleaseProgram(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() != PhoenixAwtOglComputeProtocol.RELEASE_PROGRAM_PAYLOAD_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "RELEASE_PROGRAM payload size mismatch");
        }
        long programToken = payload.getLong();
        if (programToken <= 0L) {
            return Response.rejected(command, qft, threadName,
                    "RELEASE_PROGRAM token invalid");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), programToken, 0L, -1, 0, 0, 0, 0,
                        null, 0, "", "", 0, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "RELEASE_PROGRAM decoded and gated");
    }

    private static Response decodeBindStorage(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() != PhoenixAwtOglComputeProtocol.BIND_STORAGE_PAYLOAD_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "BIND_STORAGE payload size mismatch");
        }
        long programToken = payload.getLong();
        int binding = payload.getInt();
        int reserved = payload.getInt();
        long bufferToken = payload.getLong();
        if (programToken <= 0L || bufferToken <= 0L || binding < 0 || reserved != 0) {
            return Response.rejected(command, qft, threadName,
                    "BIND_STORAGE payload invalid");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), programToken, bufferToken, binding, 0, 0, 0, 0,
                        null, 0, "", "", 0, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "BIND_STORAGE decoded and gated; physical SSBO is not exposed by stock Java2D");
    }

    private static Response decodeSetUniform(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() < PhoenixAwtOglComputeProtocol.SET_UNIFORM_PREFIX_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "SET_UNIFORM payload too small");
        }
        long programToken = payload.getLong();
        int typeId = payload.getInt();
        int count = payload.getInt();
        int nameBytes = payload.getInt();
        int dataBytes = payload.getInt();

        final PhoenixAwtOglComputeUniformType uniformType;
        try {
            uniformType = PhoenixAwtOglComputeUniformType.fromProtocolId(typeId);
        } catch (IllegalArgumentException ex) {
            return Response.rejected(command, qft, threadName,
                    "SET_UNIFORM type invalid: " + typeId);
        }

        if (programToken <= 0L || count <= 0 || nameBytes <= 0 || dataBytes <= 0
                || dataBytes != Math.multiplyExact(count, uniformType.elementBytes())
                || payload.remaining() != Math.addExact(nameBytes, dataBytes)) {
            return Response.rejected(command, qft, threadName,
                    "SET_UNIFORM payload invalid");
        }

        byte[] nameRaw = new byte[nameBytes];
        payload.get(nameRaw);
        payload.position(payload.position() + dataBytes);
        String uniformName = new String(nameRaw, java.nio.charset.StandardCharsets.UTF_8);
        if (uniformName.isBlank()) {
            return Response.rejected(command, qft, threadName,
                    "SET_UNIFORM name must not be blank");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), programToken, 0L, -1, 0, 0, 0, 0,
                        uniformType, count, "", uniformName, 0, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "SET_UNIFORM decoded and gated");
    }

    private static Response decodeDispatch(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() != PhoenixAwtOglComputeProtocol.DISPATCH_PAYLOAD_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "DISPATCH payload size mismatch");
        }
        long programToken = payload.getLong();
        int groupsX = payload.getInt();
        int groupsY = payload.getInt();
        int groupsZ = payload.getInt();
        int reserved = payload.getInt();
        if (programToken <= 0L || groupsX <= 0 || groupsY <= 0 || groupsZ <= 0 || reserved != 0) {
            return Response.rejected(command, qft, threadName,
                    "DISPATCH payload invalid");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), programToken, 0L, -1,
                        groupsX, groupsY, groupsZ, 0, null, 0, "", "", 0, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "DISPATCH decoded and gated; general compute dispatch is not exposed by stock Java2D");
    }

    private static Response decodeMemoryBarrier(
            PhoenixAwtOglComputeCommand command,
            boolean qft,
            String threadName) {

        ByteBuffer payload = command.payload().order(ByteOrder.nativeOrder());
        if (payload.remaining() != PhoenixAwtOglComputeProtocol.MEMORY_BARRIER_PAYLOAD_BYTES) {
            return Response.rejected(command, qft, threadName,
                    "MEMORY_BARRIER payload size mismatch");
        }
        int barrierMask = payload.getInt();
        int reserved = payload.getInt();
        if (barrierMask <= 0 || reserved != 0) {
            return Response.rejected(command, qft, threadName,
                    "MEMORY_BARRIER payload invalid");
        }

        PhoenixAwtOglComputeExecutionOperation operation =
                new PhoenixAwtOglComputeExecutionOperation(
                        command.opcode(), 0L, 0L, -1, 0, 0, 0, barrierMask,
                        null, 0, "", "", 0, true, false);

        return Response.accepted(command, qft, threadName, null, null, operation,
                "MEMORY_BARRIER decoded and gated");
    }

    public record Response(
            boolean recognized,
            int opcode,
            long sequence,
            int protocolVersion,
            int encodedBytes,
            boolean contextActive,
            boolean queueFlusherThread,
            String threadName,
            boolean emittedToStockNativeDecoder,
            PhoenixAwtOglComputeCapabilities capabilities,
            PhoenixAwtOglComputeBufferOperation bufferOperation,
            PhoenixAwtOglComputeExecutionOperation executionOperation,
            String detail) {

        private static Response accepted(
                PhoenixAwtOglComputeCommand command,
                boolean qft,
                String threadName,
                PhoenixAwtOglComputeCapabilities capabilities,
                PhoenixAwtOglComputeBufferOperation bufferOperation,
                PhoenixAwtOglComputeExecutionOperation executionOperation,
                String detail) {

            return new Response(
                    true,
                    command.opcode(),
                    command.sequence(),
                    command.protocolVersion(),
                    command.encodedBytes(),
                    true,
                    qft,
                    threadName,
                    false,
                    capabilities,
                    bufferOperation,
                    executionOperation,
                    detail);
        }

        private static Response rejected(
                PhoenixAwtOglComputeCommand command,
                boolean qft,
                String threadName,
                String detail) {

            return new Response(
                    false,
                    command.opcode(),
                    command.sequence(),
                    command.protocolVersion(),
                    command.encodedBytes(),
                    PhoenixAwtComputeContext.isActive(),
                    qft,
                    threadName,
                    false,
                    null,
                    null,
                    null,
                    detail);
        }
    }
}
