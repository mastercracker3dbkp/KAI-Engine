package cl.mc3d.phoenix.gpu.awt;

/**
 * Tipos escalares del framing SET_UNIFORM V1. Son tipos lógicos Phoenix, no
 * constantes OpenGL. El runtime java.desktop será responsable del mapeo.
 */
public enum PhoenixAwtOglComputeUniformType {
    INT32(1, Integer.BYTES),
    FLOAT32(2, Float.BYTES);

    private final int protocolId;
    private final int elementBytes;

    PhoenixAwtOglComputeUniformType(int protocolId, int elementBytes) {
        this.protocolId = protocolId;
        this.elementBytes = elementBytes;
    }

    public int protocolId() {
        return protocolId;
    }

    public int elementBytes() {
        return elementBytes;
    }

    public static PhoenixAwtOglComputeUniformType fromProtocolId(int id) {
        for (PhoenixAwtOglComputeUniformType value : values()) {
            if (value.protocolId == id) {
                return value;
            }
        }
        throw new IllegalArgumentException("Unknown uniform type: " + id);
    }
}
