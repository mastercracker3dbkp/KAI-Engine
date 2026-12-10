package cl.mc3d.kai.llama;

/**
 * Estado interno asociado a un KAILlamaSampler.
 *
 * Equivalente conceptual al contexto interno:
 *
 *     llama_sampler->ctx
 *
 * de llama.cpp.
 *
 * Ejemplos de implementaciones:
 *
 *     KAITopKSamplerState
 *     KAITopPSamplerState
 *     KAITemperatureSamplerState
 *     KAIDistSamplerState
 *     KAIPenaltiesSamplerState
 *
 *
 * Arquitectura:
 *
 * KAILlamaSampler
 *      │
 *      ├── type
 *      ├── name
 *      └── KAILlamaSamplerState
 *              │
 *              └── estado específico
 *
 *
 * Ejemplo:
 *
 * KAILlamaSampler
 *      type = TOP_K
 *      state
 *          ↓
 * KAITopKSamplerState
 *      k = 40
 */
public interface KAILlamaSamplerState {

    /**
     * Reinicia el estado mutable del sampler.
     *
     * No necesariamente cambia su configuración.
     *
     * Ejemplo:
     *
     * DIST:
     *   reinicia RNG
     *
     * PENALTIES:
     *   limpia historial de tokens
     *
     * TOP_K:
     *   normalmente no necesita hacer nada
     */
    void reset();

    /**
     * Notifica un token aceptado. V6.32.0 lo utiliza para samplers
     * con memoria, por ejemplo repeat penalty. Los samplers sin estado
     * histórico conservan el comportamiento no-op.
     */
    default void accept(int token) {
    }

    /**
     * Libera recursos específicos del sampler.
     *
     * La mayoría de samplers Java no necesitarán
     * liberar nada, por lo que el comportamiento
     * por defecto es vacío.
     */
    default void close() {
    }
}