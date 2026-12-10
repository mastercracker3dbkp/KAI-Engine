package cl.mc3d.kai.llama;

/**
 * Estado interno del sampler TEMPERATURE.
 *
 * La temperatura modifica la distribución de logits:
 *
 *     adjustedLogit = logit / temperature
 *
 *
 * Comportamiento:
 *
 * temperature < 1.0
 *     distribución más determinista.
 *
 * temperature = 1.0
 *     distribución original.
 *
 * temperature > 1.0
 *     distribución más aleatoria.
 *
 * temperature = 0.0
 *     tratamiento especial equivalente
 *     conceptualmente a selección greedy.
 *
 *
 * Flujo:
 *
 * logits
 *   ↓
 * TEMPERATURE
 *   │
 *   └── KAITemperatureSamplerState
 *          └── temperature
 *   ↓
 * logits ajustados
 */
final class KAITemperatureSamplerState
        implements KAILlamaSamplerState {

    /**
     * Temperatura aplicada a los logits.
     *
     * Debe ser:
     *
     * temperature >= 0
     */
    private final float temperature;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    KAITemperatureSamplerState(
            float temperature) {

        if (!Float.isFinite(temperature)
                || temperature < 0.0f) {

            throw new IllegalArgumentException(
                    "temperature must be finite and >= 0");
        }

        this.temperature =
                temperature;
    }


    // =========================================================
    // CONFIGURATION
    // =========================================================

    float temperature() {

        return temperature;
    }


    /**
     * Indica si la temperatura fuerza comportamiento
     * determinista tipo greedy.
     */
    boolean isGreedy() {

        return temperature == 0.0f;
    }


    /**
     * Indica si la temperatura deja los logits
     * matemáticamente sin modificación.
     */
    boolean isNeutral() {

        return temperature == 1.0f;
    }


    // =========================================================
    // STATE
    // =========================================================

    /**
     * TEMPERATURE no conserva estado mutable
     * entre tokens.
     */
    @Override
    public void reset() {
    }


    /**
     * No posee recursos que liberar.
     */
    @Override
    public void close() {
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAITemperatureSamplerState{" +
                "temperature=" +
                temperature +
                '}';
    }
}