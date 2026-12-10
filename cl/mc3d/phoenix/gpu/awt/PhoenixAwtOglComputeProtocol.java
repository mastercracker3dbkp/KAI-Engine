package cl.mc3d.phoenix.gpu.awt;

/**
 * Protocolo lógico Phoenix Compute transportado y validado dentro de la puerta
 * AWT/Java2D.
 *
 * V6.32.0 elimina cualquier dependencia de una JVM parcheada o de un proveedor
 * concreto. Los frames PHXC son una representación interna Java-side para
 * planificación, validación y futura reutilización de capacidades que una JVM
 * stock realmente exponga. Nunca se emiten como opcodes privados desconocidos
 * al decoder stock de OGLRenderQueue.
 *
 * SURFACE usa recursos acelerados AWT/Java2D ya certificados. STORAGE y las
 * operaciones generales de compute permanecen bloqueadas mientras la JVM stock
 * no exponga una primitiva reutilizable por esta misma puerta.
 */
public final class PhoenixAwtOglComputeProtocol {

    public static final int PROTOCOL_VERSION = 1;
    /** ASCII "PHXC"; magic del frame lógico Phoenix, no opcode stock Java2D. */
    public static final int FRAME_MAGIC = 0x50485843;
    public static final int FRAME_HEADER_BYTES = 32;
    public static final int FLAG_NONE = 0;

    public static final int CREATE_BUFFER_PAYLOAD_BYTES = 16;
    public static final int DOWNLOAD_BUFFER_PAYLOAD_BYTES = 24;
    public static final int RELEASE_BUFFER_PAYLOAD_BYTES = 8;
    public static final int UPLOAD_BUFFER_PREFIX_BYTES = 24;
    public static final int COMPILE_PROGRAM_PREFIX_BYTES = 16;
    public static final int RELEASE_PROGRAM_PAYLOAD_BYTES = 8;
    public static final int BIND_STORAGE_PAYLOAD_BYTES = 24;
    public static final int SET_UNIFORM_PREFIX_BYTES = 24;
    public static final int DISPATCH_PAYLOAD_BYTES = 24;
    public static final int MEMORY_BARRIER_PAYLOAD_BYTES = 8;

    public static final int BARRIER_STORAGE = 1;

    public static final int OP_QUERY_CAPABILITIES = 0x50480001;
    public static final int OP_CREATE_BUFFER      = 0x50480002;
    public static final int OP_UPLOAD_BUFFER      = 0x50480003;
    public static final int OP_DOWNLOAD_BUFFER    = 0x50480004;
    public static final int OP_RELEASE_BUFFER     = 0x50480005;
    public static final int OP_COMPILE_PROGRAM    = 0x50480006;
    public static final int OP_RELEASE_PROGRAM    = 0x50480007;
    public static final int OP_BIND_STORAGE       = 0x50480008;
    public static final int OP_SET_UNIFORM        = 0x50480009;
    public static final int OP_DISPATCH           = 0x5048000A;
    public static final int OP_MEMORY_BARRIER     = 0x5048000B;

    private PhoenixAwtOglComputeProtocol() {
    }

    public static boolean isKnownOpcode(int opcode) {
        return opcode >= OP_QUERY_CAPABILITIES && opcode <= OP_MEMORY_BARRIER;
    }

    public static String nameOf(int opcode) {
        return switch (opcode) {
            case OP_QUERY_CAPABILITIES -> "QUERY_CAPABILITIES";
            case OP_CREATE_BUFFER -> "CREATE_BUFFER";
            case OP_UPLOAD_BUFFER -> "UPLOAD_BUFFER";
            case OP_DOWNLOAD_BUFFER -> "DOWNLOAD_BUFFER";
            case OP_RELEASE_BUFFER -> "RELEASE_BUFFER";
            case OP_COMPILE_PROGRAM -> "COMPILE_PROGRAM";
            case OP_RELEASE_PROGRAM -> "RELEASE_PROGRAM";
            case OP_BIND_STORAGE -> "BIND_STORAGE";
            case OP_SET_UNIFORM -> "SET_UNIFORM";
            case OP_DISPATCH -> "DISPATCH";
            case OP_MEMORY_BARRIER -> "MEMORY_BARRIER";
            default -> "UNKNOWN";
        };
    }

    public static String hex(int value) {
        return String.format("0x%08x", value);
    }
}
