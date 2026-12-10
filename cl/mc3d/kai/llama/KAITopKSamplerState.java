package cl.mc3d.kai.llama;

/**
 * Estado interno del sampler TOP_K.
 *
 * Conserva la cantidad máxima de candidatos
 * que pueden sobrevivir al filtro.
 *
 *
 * Flujo:
 *
 * logits
 *   ↓
 * TOP_K
 *   │
 *   └── KAITopKSamplerState
 *          └── k
 *   ↓
 * candidatos filtrados
 *
 *
 * Ejemplo:
 *
 * k = 40
 *
 * Sólo los 40 logits más altos continúan
 * hacia los siguientes samplers.
 */
final class KAITopKSamplerState
        implements KAILlamaSamplerState {

    /**
     * Número máximo de candidatos conservados.
     */
    private final int k;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    KAITopKSamplerState(
            int k) {

        if (k <= 0) {

            throw new IllegalArgumentException(
                    "k must be > 0");
        }

        this.k =
                k;
    }


    // =========================================================
    // CONFIGURATION
    // =========================================================

    int k() {

        return k;
    }


    // =========================================================
    // STATE
    // =========================================================

    /**
     * TOP_K no mantiene estado mutable entre llamadas.
     *
     * reset() es deliberadamente no-op.
     */
    @Override
    public void reset() {
    }


    /**
     * No posee recursos externos.
     */
    @Override
    public void close() {
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAITopKSamplerState{" +
                "k=" + k +
                '}';
    }
}