package cl.mc3d.kai.llama;

import java.nio.file.Path;

/**
 * Cargador de modelos GGUF para KAI.
 *
 * Responsabilidad:
 *
 * archivo / fuente GGUF
 *          │
 *          ▼
 *   KAIGGUFLoader
 *          │
 *          ▼
 * KAIGGUFModelData
 *
 *
 * El loader:
 *
 * - valida el encabezado GGUF
 * - lee metadata
 * - lee descriptores de tensores
 * - determina arquitectura
 * - determina parámetros principales del modelo
 * - prepara el backing storage
 *
 *
 * NO:
 *
 * - crea KAILlamaModel
 * - ejecuta inferencia
 * - mueve tensores a VRAM
 * - conoce AWT
 * - conoce OpenGL
 *
 *
 * La transferencia a GPU ocurre posteriormente:
 *
 * KAIGGUFModelData
 *       ↓
 * KAILlamaRuntime
 *       ↓
 * PhoenixGpuCompute
 */
public interface KAIGGUFLoader {

    /**
     * Carga y parsea un modelo GGUF.
     *
     * @param path
     *      archivo GGUF.
     *
     * @param loadMode
     *      estrategia de residencia inicial:
     *
     *      MMAP
     *      RAM
     *      IGNITE
     *
     * @return modelo GGUF parseado.
     */
    KAIGGUFModelData load(
            Path path,
            KAILlamaLoadMode loadMode);


    /**
     * Variante String por comodidad.
     */
    default KAIGGUFModelData load(
            String path,
            KAILlamaLoadMode loadMode) {

        if (path == null
                || path.isBlank()) {

            throw new IllegalArgumentException(
                    "GGUF path is empty");
        }

        return load(
                Path.of(path),
                loadMode);
    }


    /**
     * Carga usando MMAP como estrategia por defecto.
     */
    default KAIGGUFModelData load(
            Path path) {

        return load(
                path,
                KAILlamaLoadMode.MMAP);
    }


    /**
     * Variante String usando MMAP.
     */
    default KAIGGUFModelData load(
            String path) {

        return load(
                path,
                KAILlamaLoadMode.MMAP);
    }


    /**
     * Indica si esta implementación soporta
     * un determinado modo de carga.
     */
    boolean supports(
            KAILlamaLoadMode loadMode);
}