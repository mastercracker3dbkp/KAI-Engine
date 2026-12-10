package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/**
 * Frame Java-side del protocolo Phoenix compute V1.
 *
 * En V6.32.0 el framing transporta buffers SURFACE/STORAGE y el contrato
 * completo de programa/dispatch requerido por compute. El framing es neutral
 * al proveedor de JVM y no expone llamadas OpenGL directas. SURFACE conserva
 * la ruta AWT/Java2D; STORAGE expresa el contrato SSBO y queda bloqueado
 * mientras Java2D stock no exponga una primitiva general reutilizable.
 */
public final class PhoenixAwtOglComputeCommand {

    private final int protocolVersion;
    private final int opcode;
    private final int flags;
    private final long sequence;
    private final ByteBuffer payload;

    public PhoenixAwtOglComputeCommand(
            int protocolVersion,
            int opcode,
            int flags,
            long sequence,
            ByteBuffer payload) {

        if (protocolVersion <= 0) {
            throw new IllegalArgumentException("protocolVersion must be > 0");
        }

        if (sequence <= 0L) {
            throw new IllegalArgumentException("sequence must be > 0");
        }

        this.protocolVersion = protocolVersion;
        this.opcode = opcode;
        this.flags = flags;
        this.sequence = sequence;

        ByteBuffer source = Objects.requireNonNull(payload, "payload").duplicate();
        ByteBuffer copy = ByteBuffer.allocate(source.remaining());
        copy.put(source);
        copy.flip();
        this.payload = copy.asReadOnlyBuffer();
    }

    public static PhoenixAwtOglComputeCommand queryCapabilities(long sequence) {
        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_QUERY_CAPABILITIES,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                ByteBuffer.allocate(0));
    }


    public static PhoenixAwtOglComputeCommand createBuffer(
            long sequence,
            long bytes,
            PhoenixGpuBufferUsage usage) {

        return createBuffer(
                sequence,
                bytes,
                usage,
                PhoenixAwtOglComputeBufferKind.SURFACE);
    }


    public static PhoenixAwtOglComputeCommand createBuffer(
            long sequence,
            long bytes,
            PhoenixGpuBufferUsage usage,
            PhoenixAwtOglComputeBufferKind bufferKind) {

        if (bytes <= 0L) {
            throw new IllegalArgumentException("bytes must be > 0");
        }

        Objects.requireNonNull(usage, "usage");
        Objects.requireNonNull(bufferKind, "bufferKind");

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.CREATE_BUFFER_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());

        payload.putLong(bytes);
        payload.putInt(usage.ordinal());
        payload.putInt(bufferKind.protocolId());
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_CREATE_BUFFER,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand uploadBuffer(
            long sequence,
            long bufferToken,
            long offset,
            ByteBuffer data) {

        if (bufferToken <= 0L) {
            throw new IllegalArgumentException("bufferToken must be > 0");
        }
        if (offset < 0L) {
            throw new IllegalArgumentException("offset must be >= 0");
        }

        ByteBuffer source = Objects.requireNonNull(data, "data").duplicate();
        int dataBytes = source.remaining();
        ByteBuffer payload = ByteBuffer
                .allocate(Math.addExact(
                        PhoenixAwtOglComputeProtocol.UPLOAD_BUFFER_PREFIX_BYTES,
                        dataBytes))
                .order(ByteOrder.nativeOrder());

        payload.putLong(bufferToken);
        payload.putLong(offset);
        payload.putInt(dataBytes);
        payload.putInt(0);
        payload.put(source);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_UPLOAD_BUFFER,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand downloadBuffer(
            long sequence,
            long bufferToken,
            long offset,
            long bytes) {

        if (bufferToken <= 0L) {
            throw new IllegalArgumentException("bufferToken must be > 0");
        }
        if (offset < 0L || bytes < 0L) {
            throw new IllegalArgumentException("offset/bytes must be >= 0");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.DOWNLOAD_BUFFER_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());

        payload.putLong(bufferToken);
        payload.putLong(offset);
        payload.putLong(bytes);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_DOWNLOAD_BUFFER,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand releaseBuffer(
            long sequence,
            long bufferToken) {

        if (bufferToken <= 0L) {
            throw new IllegalArgumentException("bufferToken must be > 0");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.RELEASE_BUFFER_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());

        payload.putLong(bufferToken);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_RELEASE_BUFFER,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }


    public static PhoenixAwtOglComputeCommand compileProgram(
            long sequence,
            String name,
            String source) {

        byte[] nameBytes = Objects.requireNonNull(name, "name")
                .getBytes(StandardCharsets.UTF_8);
        byte[] sourceBytes = Objects.requireNonNull(source, "source")
                .getBytes(StandardCharsets.UTF_8);

        if (nameBytes.length == 0 || sourceBytes.length == 0) {
            throw new IllegalArgumentException("name/source must not be empty");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(Math.addExact(
                        PhoenixAwtOglComputeProtocol.COMPILE_PROGRAM_PREFIX_BYTES,
                        Math.addExact(nameBytes.length, sourceBytes.length)))
                .order(ByteOrder.nativeOrder());

        payload.putInt(0); // PhoenixGpuProgramType.COMPUTE protocol id V1
        payload.putInt(nameBytes.length);
        payload.putInt(sourceBytes.length);
        payload.putInt(0);
        payload.put(nameBytes);
        payload.put(sourceBytes);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_COMPILE_PROGRAM,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand releaseProgram(
            long sequence,
            long programToken) {

        if (programToken <= 0L) {
            throw new IllegalArgumentException("programToken must be > 0");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.RELEASE_PROGRAM_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());
        payload.putLong(programToken).flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_RELEASE_PROGRAM,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand bindStorage(
            long sequence,
            long programToken,
            int binding,
            long bufferToken) {

        if (programToken <= 0L || bufferToken <= 0L || binding < 0) {
            throw new IllegalArgumentException("invalid bindStorage arguments");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.BIND_STORAGE_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());
        payload.putLong(programToken);
        payload.putInt(binding);
        payload.putInt(0);
        payload.putLong(bufferToken);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_BIND_STORAGE,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand setUniformInt(
            long sequence,
            long programToken,
            String name,
            int... values) {

        if (programToken <= 0L) {
            throw new IllegalArgumentException("programToken must be > 0");
        }
        byte[] nameBytes = Objects.requireNonNull(name, "name")
                .getBytes(StandardCharsets.UTF_8);
        if (nameBytes.length == 0 || values == null || values.length == 0) {
            throw new IllegalArgumentException("uniform name/values must not be empty");
        }

        int dataBytes = Math.multiplyExact(values.length, Integer.BYTES);
        ByteBuffer payload = ByteBuffer
                .allocate(Math.addExact(
                        PhoenixAwtOglComputeProtocol.SET_UNIFORM_PREFIX_BYTES,
                        Math.addExact(nameBytes.length, dataBytes)))
                .order(ByteOrder.nativeOrder());

        payload.putLong(programToken);
        payload.putInt(PhoenixAwtOglComputeUniformType.INT32.protocolId());
        payload.putInt(values.length);
        payload.putInt(nameBytes.length);
        payload.putInt(dataBytes);
        payload.put(nameBytes);
        for (int value : values) {
            payload.putInt(value);
        }
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_SET_UNIFORM,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand dispatch(
            long sequence,
            long programToken,
            int groupsX,
            int groupsY,
            int groupsZ) {

        if (programToken <= 0L || groupsX <= 0 || groupsY <= 0 || groupsZ <= 0) {
            throw new IllegalArgumentException("invalid dispatch arguments");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.DISPATCH_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());
        payload.putLong(programToken);
        payload.putInt(groupsX);
        payload.putInt(groupsY);
        payload.putInt(groupsZ);
        payload.putInt(0);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_DISPATCH,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public static PhoenixAwtOglComputeCommand memoryBarrier(
            long sequence,
            int logicalMask) {

        if (logicalMask <= 0) {
            throw new IllegalArgumentException("logicalMask must be > 0");
        }

        ByteBuffer payload = ByteBuffer
                .allocate(PhoenixAwtOglComputeProtocol.MEMORY_BARRIER_PAYLOAD_BYTES)
                .order(ByteOrder.nativeOrder());
        payload.putInt(logicalMask);
        payload.putInt(0);
        payload.flip();

        return new PhoenixAwtOglComputeCommand(
                PhoenixAwtOglComputeProtocol.PROTOCOL_VERSION,
                PhoenixAwtOglComputeProtocol.OP_MEMORY_BARRIER,
                PhoenixAwtOglComputeProtocol.FLAG_NONE,
                sequence,
                payload);
    }

    public int protocolVersion() {
        return protocolVersion;
    }

    public int opcode() {
        return opcode;
    }

    public int flags() {
        return flags;
    }

    public long sequence() {
        return sequence;
    }

    public ByteBuffer payload() {
        return payload.asReadOnlyBuffer();
    }

    public int payloadBytes() {
        return payload.remaining();
    }

    public int encodedBytes() {
        return Math.addExact(
                PhoenixAwtOglComputeProtocol.FRAME_HEADER_BYTES,
                payloadBytes());
    }


    public boolean validateEncoded(ByteBuffer encoded) {
        ByteBuffer frame = Objects.requireNonNull(encoded, "encoded")
                .duplicate()
                .order(ByteOrder.nativeOrder());

        if (frame.remaining() != encodedBytes()
                || frame.remaining() < PhoenixAwtOglComputeProtocol.FRAME_HEADER_BYTES) {
            return false;
        }

        int magic = frame.getInt();
        int version = frame.getInt();
        int encodedOpcode = frame.getInt();
        int encodedFlags = frame.getInt();
        long encodedSequence = frame.getLong();
        int encodedPayloadBytes = frame.getInt();
        int reserved = frame.getInt();

        return magic == PhoenixAwtOglComputeProtocol.FRAME_MAGIC
                && version == protocolVersion
                && encodedOpcode == opcode
                && encodedFlags == flags
                && encodedSequence == sequence
                && encodedPayloadBytes == payloadBytes()
                && reserved == 0
                && frame.remaining() == encodedPayloadBytes;
    }

    public ByteBuffer encode() {
        ByteBuffer encoded = ByteBuffer
                .allocate(encodedBytes())
                .order(ByteOrder.nativeOrder());

        encoded.putInt(PhoenixAwtOglComputeProtocol.FRAME_MAGIC);
        encoded.putInt(protocolVersion);
        encoded.putInt(opcode);
        encoded.putInt(flags);
        encoded.putLong(sequence);
        encoded.putInt(payloadBytes());
        encoded.putInt(0); // reserved V1
        encoded.put(payload());
        encoded.flip();

        return encoded.asReadOnlyBuffer().order(ByteOrder.nativeOrder());
    }
}
