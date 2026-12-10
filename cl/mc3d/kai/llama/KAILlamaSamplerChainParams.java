package cl.mc3d.kai.llama;

/**
 * Parámetros de creación de una cadena de samplers KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_sampler_chain_params;
 *
 * de llama.cpp.
 *
 * La chain se comporta como un pipeline:
 *
 * logits
 *   ↓
 * sampler 1
 *   ↓
 * sampler 2
 *   ↓
 * sampler 3
 *   ↓
 * token
 */
public final class KAILlamaSamplerChainParams {

    /**
     * Permite recopilar métricas de rendimiento
     * del pipeline de sampling.
     *
     * Conceptualmente equivalente a:
     *
     *     no_perf
     *
     * pero expresado de forma positiva.
     */
    public boolean collectPerformanceMetrics = false;

    /**
     * Si true, KAI puede reutilizar buffers temporales
     * entre samplers de la misma chain.
     *
     * Extensión KAI.
     */
    public boolean reuseBuffers = true;

    /**
     * Si true, KAI puede fusionar operaciones compatibles.
     *
     * Ejemplo:
     *
     * top-k
     *   +
     * top-p
     *
     * podrían compartir ordenamiento/candidatos.
     *
     * Extensión KAI.
     */
    public boolean allowFusion = true;

    /**
     * Si true, la chain es propietaria de los samplers
     * que se añaden mediante samplerChainAdd().
     *
     * Al liberar la chain:
     *
     * samplerFree(chain)
     *
     * se liberan también sus hijos.
     */
    public boolean ownsChildren = true;


    // =========================================================
    // COPY
    // =========================================================

    public KAILlamaSamplerChainParams copy() {

        KAILlamaSamplerChainParams copy =
                new KAILlamaSamplerChainParams();

        copy.collectPerformanceMetrics =
                collectPerformanceMetrics;

        copy.reuseBuffers =
                reuseBuffers;

        copy.allowFusion =
                allowFusion;

        copy.ownsChildren =
                ownsChildren;

        return copy;
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    public void validate() {

        /*
         * Actualmente no hay restricciones complejas.
         *
         * Se deja el método porque mantiene consistencia
         * con KAILlamaModelParams y KAILlamaContextParams.
         */
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaSamplerChainParams{" +
                "collectPerformanceMetrics=" +
                collectPerformanceMetrics +
                ", reuseBuffers=" +
                reuseBuffers +
                ", allowFusion=" +
                allowFusion +
                ", ownsChildren=" +
                ownsChildren +
                '}';
    }
}