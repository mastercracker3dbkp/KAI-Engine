package cl.mc3d.kai.llama;

/**
 * Estrategia de carga y residencia primaria del modelo GGUF.
 *
 * No define dónde se ejecuta la inferencia.
 *
 * La residencia del modelo es independiente del backend de cómputo.
 * La inferencia local actual usa CUDA directo cuando la ruta está certificada
 * y CPU como fallback. MMAP y RAM están implementados por el loader base;
 * IGNITE representa un contrato preparado para un loader distribuido especializado.
 */
public enum KAILlamaLoadMode {

    /**
     * El archivo GGUF se mantiene mapeado a memoria.
     *
     * Ventajas:
     *
     * - evita cargar todo el archivo en byte[]
     * - el sistema operativo administra las páginas
     * - permite cargar modelos grandes
     * - buena opción por defecto para ejecución local
     *
     * Flujo:
     *
     * GGUF
     *  ↓
     * mmap
     *  ↓
     * RAM / page cache
     *  ↓
     * tensores requeridos
     *  ↓
     * VRAM
     */
    MMAP,

    /**
     * El GGUF/tensores se cargan explícitamente
     * en memoria RAM.
     *
     * Útil cuando KAI quiere mantener el modelo
     * completamente caliente en memoria.
     *
     * Flujo:
     *
     * GGUF
     *  ↓
     * RAM
     *  ↓
     * TensorStore
     *  ↓
     * VRAM cache
     */
    RAM,

    /**
     * El modelo/tensores se obtienen desde un
     * almacenamiento distribuido Ignite.
     *
     * Ignite representa la residencia distribuida
     * del modelo en RAM del cluster.
     *
     * Estado actual: contrato reservado para residencia distribuida.
     * KAIBasicGGUFLoader no implementa IGNITE; requiere un loader especializado.
     * La ejecución local del nodo seguirá usando CUDA directo o CPU fallback.
     */
    IGNITE
}