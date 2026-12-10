package cl.mc3d.phoenix.gpu;

/**
 * Handle abstracto de un programa/kernel GPU compilado.
 *
 * En el backend OpenGL representa internamente:
 *
 *     GLuint programId
 *
 * pero KAI sólo ve PhoenixGpuProgram.
 *
 * Arquitectura:
 *
 * KAI
 *  ↓
 * PhoenixGpuProgram
 *  ↓
 * PhoenixGpuCompute
 *  ↓
 * PhoenixOpenGLCompute
 *  ↓
 * OpenGL Program
 *  ↓
 * Compute Shader
 *  ↓
 * GPU
 */
public interface PhoenixGpuProgram {

    /**
     * Identificador lógico Phoenix.
     *
     * No debe confundirse con el GLuint real.
     */
    long id();

    /**
     * Nombre lógico del programa.
     *
     * Ejemplos:
     *
     * q4_k_matmul
     * rms_norm
     * rope
     * attention
     * softmax
     */
    String name();

    /**
     * Tipo lógico del programa.
     *
     * En la primera versión será principalmente:
     *
     * COMPUTE
     */
    PhoenixGpuProgramType type();

    /**
     * Indica si la compilación/link fue exitosa.
     */
    boolean isValid();

    /**
     * Log de compilación/link.
     *
     * Útil para depuración de GLSL.
     */
    String buildLog();

    /**
     * Indica si el recurso GPU ya fue liberado.
     */
    boolean isReleased();
}