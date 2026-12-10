package cl.mc3d.phoenix.gpu;

/**
 * Tipo lógico de programa GPU administrado por Phoenix.
 *
 * No representa directamente constantes OpenGL.
 *
 * La implementación concreta del backend será responsable
 * de mapear estos valores al tipo real de shader/programa.
 *
 *
 * Ejemplo KAI:
 *
 * KAI
 *  ↓
 * PhoenixGpuProgramType.COMPUTE
 *  ↓
 * PhoenixGpuCompute
 *  ↓
 * PhoenixOpenGLCompute
 *  ↓
 * OpenGL Compute Shader
 *  ↓
 * GPU
 */
public enum PhoenixGpuProgramType {

    /**
     * Programa de cómputo general.
     *
     * Es el tipo principal utilizado por KAI.
     *
     * En OpenGL corresponde conceptualmente a:
     *
     *     GL_COMPUTE_SHADER
     *
     * Ejemplos:
     *
     * - Q4_K matmul
     * - RMSNorm
     * - RoPE
     * - softmax
     * - attention
     * - dequantization
     */
    COMPUTE,

    /**
     * Programa gráfico tradicional.
     *
     * Puede representar una combinación de:
     *
     * - vertex shader
     * - fragment shader
     *
     * No es necesario para la primera versión de KAI,
     * pero puede ser útil para reutilizar la misma
     * abstracción Phoenix en otros componentes.
     */
    GRAPHICS,

    /**
     * Tipo desconocido o todavía no soportado.
     *
     * Útil para validación y extensiones futuras.
     */
    UNKNOWN;


    /**
     * Indica si este programa puede ejecutarse mediante
     * PhoenixGpuCompute.dispatch(...).
     */
    public boolean isCompute() {

        return this == COMPUTE;
    }

    /**
     * Indica si el programa pertenece al pipeline
     * gráfico tradicional.
     */
    public boolean isGraphics() {

        return this == GRAPHICS;
    }
}