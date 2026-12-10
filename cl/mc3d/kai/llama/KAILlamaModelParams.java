package cl.mc3d.kai.llama;

import java.util.Arrays;

/**
 * Parámetros de carga de modelo KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_model_params;
 *
 * de llama.cpp.
 *
 * Define:
 *
 * - estrategia de carga
 * - offload a GPU
 * - GPU principal
 * - split entre dispositivos
 * - validación
 * - mmap
 *
 * En KAI, la inferencia GPU usa los runtimes CUDA directos. Si CUDA no
 * está disponible/certificado, el mismo grafo utiliza CPU como fallback.
 */
public final class KAILlamaModelParams {

    /**
     * Número de capas que intentaremos mantener/procesar
     * en GPU.
     *
     * Convención KAI:
     *
     *   0  = CPU solamente
     *  >0  = ese número de capas
     *  -1  = intentar todas las capas
     *
     * Equivalente conceptual a:
     *
     * llama_model_params.n_gpu_layers
     */
    public int gpuLayers = -1;

    /**
     * Estrategia de reparto del modelo cuando existen
     * múltiples dispositivos/nodos.
     */
    public KAILlamaSplitMode splitMode =
            KAILlamaSplitMode.NONE;

    /**
     * GPU/dispositivo principal.
     *
     * 0 = dispositivo CUDA principal. La selección multi-GPU puede
     * ampliarse sin depender de una GraphicsConfiguration.
     */
    public int mainGpu = 0;

    /**
     * Distribución proporcional de tensores entre GPUs.
     *
     * Ejemplo:
     *
     * { 0.5f, 0.5f }
     *
     * KAI puede usarlo después para multi-GPU.
     */
    public float[] tensorSplit;

    /**
     * Estrategia utilizada para mantener el GGUF.
     *
     * Normalmente:
     *
     * MMAP
     */
    public KAILlamaLoadMode loadMode =
            KAILlamaLoadMode.MMAP;

    /**
     * Backend seleccionado.
     */
    public KAILlamaBackend backend =
            KAILlamaBackend.CUDA_CPU;

    /**
     * Sólo cargar vocabulario/metadata.
     *
     * No cargar pesos.
     */
    public boolean vocabOnly = false;

    /**
     * Validar los tensores GGUF durante la carga.
     */
    public boolean checkTensors = true;

    /**
     * Solicitar mmap.
     *
     * Se mantiene separado de loadMode para conservar
     * semántica similar a llama.cpp.
     */
    public boolean useMmap = true;

    /**
     * Solicitar que las páginas del modelo permanezcan
     * residentes en RAM.
     *
     * Primera implementación KAI puede ignorarlo si
     * todavía no implementamos mlock.
     */
    public boolean useMlock = false;

    /**
     * Intentar offload GPU.
     */
    public boolean gpuOffload = true;

    /**
     * Mantener el modelo maestro accesible en RAM/mmap
     * aunque algunos tensores estén cacheados en VRAM.
     *
     * Esto será importante para:
     *
     * - eviction de VRAM
     * - streaming
     * - Ignite
     * - recuperación
     */
    public boolean keepHostCopy = true;

    /**
     * Límite opcional de VRAM que KAI puede utilizar.
     *
     * -1 = automático
     *
     * No corresponde directamente a llama.cpp;
     * es una extensión KAI.
     */
    public long maxVramBytes = -1L;

    /**
     * Memoria de VRAM que KAI debe reservar para
     * Phoenix gráfico/AWT/JavaFX/Java3D.
     *
     * 0 = no reservar explícitamente.
     *
     * Extensión KAI.
     */
    public long reservedVramBytes = 0L;

    /**
     * Activar precarga de la siguiente capa/tensor
     * mientras la GPU procesa el actual.
     *
     * Extensión KAI.
     */
    public boolean prefetch = true;

    /**
     * Si KAI puede desalojar tensores de VRAM cuando
     * necesita espacio.
     *
     * Extensión KAI.
     */
    public boolean allowVramEviction = true;


    // =========================================================
    // COPY
    // =========================================================

    /**
     * Crea una copia independiente.
     *
     * Útil para evitar que cambios posteriores del caller
     * modifiquen parámetros ya asociados a una carga.
     */
    public KAILlamaModelParams copy() {

        KAILlamaModelParams copy =
                new KAILlamaModelParams();

        copy.gpuLayers =
                gpuLayers;

        copy.splitMode =
                splitMode;

        copy.mainGpu =
                mainGpu;

        copy.tensorSplit =
                tensorSplit != null
                        ? tensorSplit.clone()
                        : null;

        copy.loadMode =
                loadMode;

        copy.backend =
                backend;

        copy.vocabOnly =
                vocabOnly;

        copy.checkTensors =
                checkTensors;

        copy.useMmap =
                useMmap;

        copy.useMlock =
                useMlock;

        copy.gpuOffload =
                gpuOffload;

        copy.keepHostCopy =
                keepHostCopy;

        copy.maxVramBytes =
                maxVramBytes;

        copy.reservedVramBytes =
                reservedVramBytes;

        copy.prefetch =
                prefetch;

        copy.allowVramEviction =
                allowVramEviction;

        return copy;
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    public void validate() {

        if (gpuLayers < -1) {

            throw new IllegalArgumentException(
                    "gpuLayers must be -1, 0 or greater");
        }

        if (mainGpu < 0) {

            throw new IllegalArgumentException(
                    "mainGpu < 0");
        }

        if (maxVramBytes < -1) {

            throw new IllegalArgumentException(
                    "maxVramBytes must be -1 or >= 0");
        }

        if (reservedVramBytes < 0) {

            throw new IllegalArgumentException(
                    "reservedVramBytes < 0");
        }

        if (tensorSplit != null) {

            if (tensorSplit.length == 0) {

                throw new IllegalArgumentException(
                        "tensorSplit is empty");
            }

            float total = 0.0f;

            for (float value : tensorSplit) {

                if (!Float.isFinite(value)
                        || value < 0.0f) {

                    throw new IllegalArgumentException(
                            "Invalid tensorSplit value: "
                            + value);
                }

                total += value;
            }

            if (total <= 0.0f) {

                throw new IllegalArgumentException(
                        "tensorSplit total must be > 0");
            }
        }

        if (!gpuOffload
                && gpuLayers != 0) {

            /*
             * Normalizamos la interpretación:
             *
             * gpuOffload=false manda sobre gpuLayers.
             */
            gpuLayers = 0;
        }

        if (backend == KAILlamaBackend.CPU) {

            gpuLayers = 0;
            gpuOffload = false;
        }

        if (loadMode == KAILlamaLoadMode.MMAP) {
            useMmap = true;
        }
    }


    // =========================================================
    // HELPERS
    // =========================================================

    public boolean allLayersToGpu() {

        return gpuOffload
                && gpuLayers == -1;
    }

    public boolean cpuOnly() {

        return !gpuOffload
                || gpuLayers == 0
                || backend == KAILlamaBackend.CPU;
    }

    public boolean hasVramLimit() {

        return maxVramBytes >= 0;
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaModelParams{" +
                "gpuLayers=" + gpuLayers +
                ", splitMode=" + splitMode +
                ", mainGpu=" + mainGpu +
                ", tensorSplit=" +
                Arrays.toString(tensorSplit) +
                ", loadMode=" + loadMode +
                ", backend=" + backend +
                ", vocabOnly=" + vocabOnly +
                ", checkTensors=" + checkTensors +
                ", useMmap=" + useMmap +
                ", useMlock=" + useMlock +
                ", gpuOffload=" + gpuOffload +
                ", keepHostCopy=" + keepHostCopy +
                ", maxVramBytes=" + maxVramBytes +
                ", reservedVramBytes=" + reservedVramBytes +
                ", prefetch=" + prefetch +
                ", allowVramEviction=" +
                allowVramEviction +
                '}';
    }
}