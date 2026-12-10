package cl.mc3d.kai.llama;

/**
 * Ubicación física/lógica actual de un tensor KAI.
 *
 * Un tensor puede moverse durante su ciclo de vida:
 *
 * GGUF/MMAP
 *    ↓
 * RAM
 *    ↓
 * VRAM
 *
 * o bien:
 *
 * IGNITE
 *    ↓
 * RAM local
 *    ↓
 * VRAM local
 *
 * Esta enum NO define:
 *
 * - el tipo del tensor
 * - el backend de cómputo
 * - el formato GGUF
 */
public enum KAITensorLocation {

    /**
     * Tensor accesible directamente desde el archivo
     * GGUF mapeado a memoria.
     *
     * Ejemplo:
     *
     * modelo.gguf
     *      ↓
     * mmap
     *      ↓
     * tensor Q4_K
     */
    MMAP,

    /**
     * Tensor residente explícitamente en RAM local.
     */
    RAM,

    /**
     * Tensor almacenado en memoria distribuida
     * mediante Ignite.
     *
     * Esto NO significa que la GPU pueda utilizarlo
     * directamente.
     *
     * Para procesarlo localmente:
     *
     * IGNITE
     *   ↓
     * RAM local
     *   ↓
     * VRAM
     */
    IGNITE,

    /**
     * Tensor residente actualmente en VRAM.
     *
     * En el runtime actual, la residencia VRAM es administrada por
     * runtimes CUDA especializados cuando una ruta GPU está certificada.
     * El tensor store conserva la metadata lógica de residencia.
     */
    VRAM
}