package cl.mc3d.phoenix.gpu.awt;

/**
 * Operación lógica del protocolo compute V1 posterior al lifecycle de buffer.
 *
 * V6.32.0 certifica framing/decoding/gating dentro de Java2D Queue Flusher sin
 * requerir una JVM modificada. Este record NO afirma compilación GLSL, SSBO ni
 * dispatch físico.
 */
public record PhoenixAwtOglComputeExecutionOperation(
        int opcode,
        long programToken,
        long bufferToken,
        int binding,
        int groupsX,
        int groupsY,
        int groupsZ,
        int barrierMask,
        PhoenixAwtOglComputeUniformType uniformType,
        int uniformCount,
        String programName,
        String uniformName,
        int sourceBytes,
        boolean generalComputeRequired,
        boolean executionAllowed) {
}
