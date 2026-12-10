package cl.mc3d.kai.llama;

/**
 * Estado interno del sampler TOP_P.
 *
 * TOP_P aplica nucleus sampling:
 *
 * conserva el conjunto mínimo de candidatos cuya
 * probabilidad acumulada alcanza "probability".
 *
 *
 * Flujo:
 *
 * logits
 *   ↓
 * softmax
 *   ↓
 * TOP_P
 *   │
 *   └── KAITopPSamplerState
 *          ├── probability
 *          └── minKeep
 *   ↓
 * candidatos filtrados
 *
 *
 * Ejemplo:
 *
 * probability = 0.90
 * minKeep     = 1
 *
 * Se ordenan los candidatos por probabilidad
 * descendente y se conservan hasta alcanzar
 * al menos 90% de probabilidad acumulada.
 */
final class KAITopPSamplerState
        implements KAILlamaSamplerState {

    /**
     * Umbral acumulado de probabilidad.
     *
     * Rango válido:
     *
     * 0 < probability <= 1
     */
    private final float probability;

    /**
     * Número mínimo de candidatos que deben conservarse,
     * incluso si el umbral TOP_P ya se alcanzó.
     */
    private final int minKeep;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    KAITopPSamplerState(
            float probability,
            int minKeep) {

        if (!Float.isFinite(probability)
                || probability <= 0.0f
                || probability > 1.0f) {

            throw new IllegalArgumentException(
                    "probability must be in (0, 1]");
        }

        if (minKeep <= 0) {

            throw new IllegalArgumentException(
                    "minKeep must be > 0");
        }

        this.probability =
                probability;

        this.minKeep =
                minKeep;
    }


    // =========================================================
    // CONFIGURATION
    // =========================================================

    float probability() {

        return probability;
    }

    int minKeep() {

        return minKeep;
    }


    // =========================================================
    // STATE
    // =========================================================

    /**
     * TOP_P no conserva estado mutable
     * entre invocaciones.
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

        return "KAITopPSamplerState{" +
                "probability=" +
                probability +
                ", minKeep=" +
                minKeep +
                '}';
    }
}