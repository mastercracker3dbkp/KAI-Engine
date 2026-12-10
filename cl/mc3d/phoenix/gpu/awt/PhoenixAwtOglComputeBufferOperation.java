package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuBufferUsage;

/**
 * Operación de buffer decodificada por el protocolo Phoenix compute V1.
 *
 * V6.32.0 distingue explícitamente entre:
 * - SURFACE: recurso acelerado AWT/Java2D materializable en una JVM stock;
 * - STORAGE: contrato lógico que NO se degrada a FBO/TEXTURE y permanece
 *   bloqueado mientras Java2D stock no exponga una primitiva general de
 *   storage-buffer reutilizable desde la puerta AWT.
 */
public record PhoenixAwtOglComputeBufferOperation(
        int opcode,
        long bufferToken,
        long offset,
        long bytes,
        PhoenixGpuBufferUsage usage,
        int inlinePayloadBytes,
        PhoenixAwtOglComputeBufferKind bufferKind,
        String resourceKind,
        boolean storageBuffer,
        boolean generalComputeRequired,
        boolean materializationAllowed) {
}
