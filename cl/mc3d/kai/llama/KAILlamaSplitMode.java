package cl.mc3d.kai.llama;

/**
 * Estrategia de división del modelo entre múltiples
 * dispositivos o nodos de ejecución.
 *
 * Equivalente conceptual a:
 *
 *     enum llama_split_mode
 *
 * de llama.cpp.
 *
 * Esta configuración NO define dónde reside
 * el modelo maestro.
 *
 * Eso pertenece a:
 *
 *     KAILlamaLoadMode
 *
 * Tampoco define el backend base:
 *
 *     KAILlamaBackend
 *
 * Estado actual:
 *
 * NONE es la modalidad efectiva de producción local. LAYER y ROW describen
 * contratos de partición preparados para una futura ejecución multi-GPU o
 * distribuida; todavía no existe un scheduler que los materialice.
 */
public enum KAILlamaSplitMode {

    /**
     * No dividir el modelo.
     *
     * Todo el cálculo GPU se ejecuta sobre
     * un único dispositivo principal.
     *
     * Equivalente conceptual a:
     *
     *     LLAMA_SPLIT_MODE_NONE
     *
     * Ejemplo:
     *
     * GGUF
     *  ↓
     * RAM / mmap
     *  ↓
     * GPU 0
     */
    NONE,

    /**
     * Dividir el modelo por capas.
     *
     * Cada GPU/nodo mantiene un conjunto
     * diferente de capas transformer.
     *
     * Equivalente conceptual a:
     *
     *     LLAMA_SPLIT_MODE_LAYER
     *
     * Ejemplo:
     *
     * Modelo de 32 capas
     *
     * GPU 0
     * layers 0..10
     *
     * GPU 1
     * layers 11..21
     *
     * GPU 2
     * layers 22..31
     *
     * Flujo:
     *
     * input
     *   ↓
     * GPU 0
     * layers 0..10
     *   ↓
     * activaciones
     *   ↓
     * GPU 1
     * layers 11..21
     *   ↓
     * activaciones
     *   ↓
     * GPU 2
     * layers 22..31
     *   ↓
     * logits
     */
    LAYER,

    /**
     * Dividir determinados tensores entre
     * varios dispositivos.
     *
     * Equivalente conceptual a:
     *
     *     LLAMA_SPLIT_MODE_ROW
     *
     * En vez de colocar un tensor completo
     * en una sola GPU:
     *
     * tensor W
     * ┌─────────────────────────┐
     * │                         │
     * └─────────────────────────┘
     *
     * se reparte:
     *
     * GPU 0
     * ┌──────────┐
     * │ W part 0 │
     * └──────────┘
     *
     * GPU 1
     * ┌──────────┐
     * │ W part 1 │
     * └──────────┘
     *
     * GPU 2
     * ┌──────────┐
     * │ W part 2 │
     * └──────────┘
     *
     * Requiere sincronización y reducción
     * entre dispositivos.
     */
    ROW
}