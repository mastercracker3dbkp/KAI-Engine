package cl.mc3d.kai.llama;

/**
 * Tipo de almacenamiento utilizado por el KV cache.
 *
 * El KV cache pertenece a un KAILlamaContext y contiene
 * las claves (K) y valores (V) generados durante la inferencia.
 *
 * No define el tipo de los pesos del modelo GGUF.
 *
 * Ejemplo:
 *
 * Modelo:
 *
 *     Q4_K
 *
 * KV cache:
 *
 *     F16
 *
 * Son conceptos independientes.
 *
 * Arquitectura:
 *
 * KAILlamaModel
 *      │
 *      └── pesos GGUF Q4/Q5/Q8...
 *
 * KAILlamaContext
 *      │
 *      └── KV Cache
 *             │
 *             ├── K : KAIKVType
 *             └── V : KAIKVType
 */
public enum KAIKVType {

    /**
     * 32 bits floating point.
     *
     * Máxima precisión entre los tipos iniciales,
     * pero mayor consumo de memoria.
     *
     * 4 bytes por elemento.
     */
    F32(4, false),

    /**
     * 16 bits floating point.
     *
     * Buen equilibrio entre precisión y memoria.
     *
     * Primera opción recomendada para KAI.
     *
     * 2 bytes por elemento.
     */
    F16(2, false),

    /**
     * KV cache cuantizado a 8 bits.
     *
     * Reduce aproximadamente a la mitad la memoria
     * respecto de F16.
     *
     * Requiere kernels que conozcan esta representación.
     */
    Q8_0(1, true),

    /**
     * KV cache cuantizado a 4 bits.
     *
     * Reduce aún más el consumo de memoria.
     *
     * No debe asumirse que ocupa exactamente
     * 0.5 bytes por elemento porque los bloques
     * cuantizados contienen escalas y metadata.
     */
    Q4_0(0, true);


    /**
     * Tamaño base aproximado por elemento.
     *
     * Para formatos cuantizados por bloques este valor
     * no representa necesariamente el tamaño físico exacto.
     */
    private final int bytesPerElement;

    /**
     * Indica si el formato utiliza cuantización.
     */
    private final boolean quantized;


    KAIKVType(
            int bytesPerElement,
            boolean quantized) {

        this.bytesPerElement =
                bytesPerElement;

        this.quantized =
                quantized;
    }


    /**
     * Tamaño base del elemento.
     *
     * Para Q4_0 puede retornar 0 porque el cálculo real
     * depende del tamaño de bloque y de su metadata.
     */
    public int bytesPerElement() {

        return bytesPerElement;
    }


    /**
     * Indica si el KV cache está cuantizado.
     */
    public boolean isQuantized() {

        return quantized;
    }


    /**
     * Indica si se trata de floating point directo.
     */
    public boolean isFloatingPoint() {

        return !quantized;
    }
}