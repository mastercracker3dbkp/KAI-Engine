package cl.mc3d.phoenix.gpu.awt;

/**
 * Tipo lógico de recurso solicitado por el protocolo Phoenix compute.
 *
 * SURFACE:
 *   recurso acelerado AWT/Java2D ya certificado (TEXTURE/FBO).
 *
 * STORAGE:
 *   buffer de almacenamiento para compute general. En una JVM stock sólo se
 *   materializa si Java2D expone una primitiva reutilizable equivalente; nunca
 *   se degrada silenciosamente a una superficie AWT.
 */
public enum PhoenixAwtOglComputeBufferKind {

    SURFACE(0, false),
    STORAGE(1, true);

    private final int protocolId;
    private final boolean storageBuffer;

    PhoenixAwtOglComputeBufferKind(
            int protocolId,
            boolean storageBuffer) {
        this.protocolId = protocolId;
        this.storageBuffer = storageBuffer;
    }

    public int protocolId() {
        return protocolId;
    }

    public boolean storageBuffer() {
        return storageBuffer;
    }

    public static PhoenixAwtOglComputeBufferKind fromProtocolId(int id) {
        for (PhoenixAwtOglComputeBufferKind kind : values()) {
            if (kind.protocolId == id) {
                return kind;
            }
        }
        throw new IllegalArgumentException(
                "Unknown Phoenix compute buffer kind id: " + id);
    }
}
