package cl.mc3d.phoenix.gpu;

/**
 * Handle abstracto de un buffer residente en GPU.
 *
 * No expone detalles del backend.
 *
 * En OpenGL puede representar internamente:
 *
 *     GLuint bufferId
 *
 * pero KAI sólo ve PhoenixGpuBuffer.
 *
 *
 * Arquitectura:
 *
 * KAI Tensor
 *     │
 *     ▼
 * PhoenixGpuBuffer
 *     │
 *     ▼
 * PhoenixGpuCompute
 *     │
 *     ▼
 * AWT / Java2D
 *     │
 *     ▼
 * OpenGL
 *     │
 *     ▼
 * VRAM
 */
public interface PhoenixGpuBuffer {

    // =========================================================
    // IDENTIFICATION
    // =========================================================

    /**
     * Identificador lógico Phoenix.
     *
     * NO debe asumirse que corresponde
     * directamente al GLuint de OpenGL.
     */
    long id();


    // =========================================================
    // MEMORY
    // =========================================================

    /**
     * Tamaño físico reservado para el buffer.
     */
    long sizeBytes();


    /**
     * Tipo de uso lógico del buffer.
     *
     * Permite distinguir:
     *
     * - pesos
     * - input
     * - output
     * - KV cache
     * - workspace
     * - logits
     */
    PhoenixGpuBufferUsage usage();


    // =========================================================
    // DEBUG
    // =========================================================

    /**
     * Nombre descriptivo.
     *
     * Ejemplos:
     *
     * blk.0.attn_q.weight
     * kv.keys
     * kv.values
     * logits
     * workspace
     */
    String name();


    // =========================================================
    // LIFECYCLE
    // =========================================================

    /**
     * Indica si el recurso GPU ya fue liberado.
     */
    boolean isReleased();
}