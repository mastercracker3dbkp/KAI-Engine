package cl.mc3d.kai.llama;

/**
 * Tipo de sampler utilizado por KAI.
 *
 * Equivalente conceptual a las distintas
 * implementaciones de llama_sampler en llama.cpp.
 *
 * No ejecuta sampling por sí mismo.
 * Sólo identifica la estrategia asociada
 * a un KAILlamaSampler.
 */
public enum KAILlamaSamplerType {

    /**
     * Cadena de samplers.
     *
     * Ejemplo:
     *
     * TOP_K
     *   ↓
     * TOP_P
     *   ↓
     * TEMPERATURE
     *   ↓
     * DIST
     */
    CHAIN,

    /**
     * Selecciona siempre el token con mayor probabilidad.
     */
    GREEDY,

    /**
     * Sampling probabilístico a partir de la distribución.
     */
    DIST,

    /**
     * Conserva sólo los K candidatos con mayor score.
     */
    TOP_K,

    /**
     * Nucleus sampling.
     *
     * Conserva los candidatos cuya probabilidad
     * acumulada alcanza P.
     */
    TOP_P,

    /**
     * Modifica la distribución mediante temperatura.
     */
    TEMPERATURE,

    /**
     * Min-P sampling.
     *
     * Puede incorporarse después manteniendo
     * compatibilidad semántica con llama.cpp.
     */
    MIN_P,

    /**
     * Typical sampling.
     */
    TYPICAL,

    /**
     * Tail-Free Sampling.
     */
    TFS_Z,

    /**
     * Mirostat v1.
     */
    MIROSTAT,

    /**
     * Mirostat v2.
     */
    MIROSTAT_V2,

    /**
     * Penalización por repetición, presencia
     * o frecuencia.
     */
    PENALTIES,

    /**
     * Restricción mediante grammar.
     */
    GRAMMAR,

    /**
     * Sampler específico de KAI o extensión futura.
     */
    CUSTOM
}