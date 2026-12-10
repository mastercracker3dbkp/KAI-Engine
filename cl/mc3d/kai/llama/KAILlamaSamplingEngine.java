package cl.mc3d.kai.llama;

/**
 * Motor de sampling de KAI.
 *
 * Responsabilidad:
 *
 * logits
 *   │
 *   ▼
 * KAILlamaSamplingEngine
 *   │
 *   ├── GREEDY
 *   ├── TOP_K
 *   ├── TOP_P
 *   ├── TEMPERATURE
 *   ├── DIST
 *   └── CHAIN
 *           │
 *           ▼
 *      token seleccionado
 *
 *
 * Esta interfaz representa la semántica de sampling
 * equivalente conceptualmente a los samplers de llama.cpp.
 *
 *
 * NO:
 *
 * - ejecuta el transformer
 * - carga GGUF
 * - tokeniza
 * - conoce OpenGL
 * - conoce PhoenixGpuCompute
 *
 * El sampling general se ejecuta en CPU sobre los logits obtenidos desde
 * KAILlamaInferenceEngine. Desde V6.32.0, un sampler GREEDY certificado puede
 * consumir directamente el argmax CUDA del buffer de logits residente sin
 * materializar el vocabulario completo en CPU.
 */
public interface KAILlamaSamplingEngine {

    /**
     * Selecciona un token a partir de los logits.
     *
     * El comportamiento depende del tipo de sampler:
     *
     * GREEDY
     *     selecciona argmax.
     *
     * TOP_K
     *     restringe candidatos.
     *
     * TOP_P
     *     restringe por probabilidad acumulada.
     *
     * TEMPERATURE
     *     modifica la distribución.
     *
     * DIST
     *     realiza selección probabilística.
     *
     * CHAIN
     *     aplica los samplers hijos secuencialmente.
     *
     *
     * @param sampler
     *      sampler o chain de samplers.
     *
     * @param logits
     *      logits del vocabulario.
     *
     * @return
     *      token seleccionado.
     */
    int sample(
            KAILlamaSampler sampler,
            float[] logits);
}