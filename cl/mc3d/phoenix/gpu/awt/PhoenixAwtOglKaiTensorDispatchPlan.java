package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.kai.llama.KAITensorType;

/**
 * Plan lógico de dispatch para una operación tensorial KAI.
 *
 * V6.32.0 conserva la metadata tensorial de KAI con el protocolo Phoenix
 * Compute V1 sin afirmar todavía ejecución física de compute. El plan
 * describe exactamente cuántos elementos/bytes se transportan, qué tipo
 * GGUF/KAI se conserva y qué geometría de dispatch requeriría una capacidad general de compute si una JVM stock la expusiera por Java2D.
 */
public record PhoenixAwtOglKaiTensorDispatchPlan(
        String operation,
        KAITensorType tensorType,
        long elementCount,
        long tensorBytes,
        int inputTensorCount,
        int outputTensorCount,
        int localSizeX,
        int groupsX,
        int groupsY,
        int groupsZ,
        int commandCount,
        int totalFrameBytes,
        int shaderSourceBytes) {

    public PhoenixAwtOglKaiTensorDispatchPlan {
        if (operation == null || operation.isBlank()) {
            throw new IllegalArgumentException("operation must not be blank");
        }
        if (tensorType == null) {
            throw new NullPointerException("tensorType");
        }
        if (elementCount <= 0L || tensorBytes <= 0L) {
            throw new IllegalArgumentException("tensor sizes must be > 0");
        }
        if (inputTensorCount <= 0 || outputTensorCount <= 0) {
            throw new IllegalArgumentException("tensor counts must be > 0");
        }
        if (localSizeX <= 0 || groupsX <= 0 || groupsY <= 0 || groupsZ <= 0) {
            throw new IllegalArgumentException("dispatch dimensions must be > 0");
        }
        if (commandCount <= 0 || totalFrameBytes <= 0 || shaderSourceBytes <= 0) {
            throw new IllegalArgumentException("protocol plan sizes must be > 0");
        }
    }
}
