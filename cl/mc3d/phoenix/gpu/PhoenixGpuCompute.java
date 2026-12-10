package cl.mc3d.phoenix.gpu;

import cl.mc3d.kai.llama.KAITensorType;

import java.nio.ByteBuffer;

/**
 * API de cómputo GPU de Phoenix.
 *
 * Esta interfaz NO obtiene el contexto gráfico.
 *
 * Debe utilizarse mientras:
 *
 * PhoenixAwtGpuGateway.withSharedContext(...)
 *
 * mantiene activo el contexto OpenGL de AWT/Java2D.
 *
 *
 * Arquitectura:
 *
 * KAI
 *  ↓
 * PhoenixGpuCompute
 *  ↓
 * implementación OpenGL
 *  ↓
 * contexto proporcionado por AWT/Java2D
 *  ↓
 * GPU
 *
 *
 * NO debe exponer directamente:
 *
 * glBindBuffer(...)
 * glDispatchCompute(...)
 * GLuint
 * GLenum
 *
 * La API pública permanece independiente de OpenGL.
 */
public interface PhoenixGpuCompute {

    // =========================================================
    // LIFECYCLE
    // =========================================================

    /**
     * Inicializa el backend utilizando el contexto GPU
     * actualmente activo.
     *
     * Debe llamarse dentro de:
     *
     * PhoenixAwtGpuGateway.withSharedContext(...)
     */
    void initialize();

    /**
     * Libera recursos globales del backend.
     *
     * También debe ejecutarse con contexto GPU activo.
     */
    void shutdown();

    /**
     * Indica si initialize() fue ejecutado correctamente.
     */
    boolean isInitialized();


    // =========================================================
    // CAPABILITIES
    // =========================================================

    /**
     * Información del dispositivo/contexto GPU.
     */
    PhoenixGpuInfo getInfo();

    /**
     * Indica si el contexto actual permite
     * compute shaders.
     */
    boolean supportsCompute();

    /**
     * Indica si existen Shader Storage Buffer Objects.
     */
    boolean supportsStorageBuffers();

    /**
     * Tamaño máximo de un SSBO.
     */
    long maxStorageBufferBytes();

    /**
     * Número máximo de grupos de trabajo por dimensión.
     */
    int maxWorkGroupsX();

    int maxWorkGroupsY();

    int maxWorkGroupsZ();


    // =========================================================
    // BUFFERS
    // =========================================================

    /**
     * Crea un buffer GPU sin datos iniciales.
     */
    PhoenixGpuBuffer createBuffer(
            long bytes
    );

    /**
     * Crea un buffer GPU y copia los datos iniciales.
     */
    PhoenixGpuBuffer createBuffer(
            ByteBuffer data
    );

    /**
     * Copia datos host -> GPU.
     */
    void upload(
            PhoenixGpuBuffer buffer,
            ByteBuffer data
    );

    /**
     * Copia una región host -> GPU.
     */
    void upload(
            PhoenixGpuBuffer buffer,
            long destinationOffset,
            ByteBuffer data
    );

    /**
     * Lee GPU -> host.
     */
    ByteBuffer download(
            PhoenixGpuBuffer buffer
    );

    /**
     * Lee una región GPU -> host.
     */
    ByteBuffer download(
            PhoenixGpuBuffer buffer,
            long offset,
            long bytes
    );


    // =========================================================
    // KAI TENSORS
    // =========================================================

    /**
     * Sube directamente un tensor KAI/GGUF.
     *
     * IMPORTANTE:
     *
     * Un tensor Q4_K se mantiene Q4_K.
     *
     * No debe convertirse automáticamente
     * todo el tensor a F32.
     */
    PhoenixGpuBuffer uploadTensor(
            String name,
            ByteBuffer data,
            long byteSize,
            KAITensorType type,
            long[] shape
    );

    /**
     * Busca un tensor ya residente. Los backends que no mantienen una cache
     * de pesos pueden devolver null.
     */
    default PhoenixGpuBuffer findTensor(String name) {
        return null;
    }


    // =========================================================
    // COMPUTE PROGRAMS
    // =========================================================

    /**
     * Compila un Compute Shader.
     *
     * Para el backend OpenGL:
     *
     * source = GLSL Compute Shader.
     */
    PhoenixGpuProgram compileCompute(
            String source
    );

    /**
     * Variante con nombre útil para debug/cache.
     */
    PhoenixGpuProgram compileCompute(
            String name,
            String source
    );


    // =========================================================
    // BUFFER BINDINGS
    // =========================================================

    /**
     * Asocia un buffer a un binding point del kernel.
     *
     * OpenGL internamente puede mapear esto a:
     *
     * glBindBufferBase(
     *     GL_SHADER_STORAGE_BUFFER,
     *     binding,
     *     buffer
     * )
     */
    void bindStorageBuffer(
            int binding,
            PhoenixGpuBuffer buffer
    );


    // =========================================================
    // UNIFORMS
    // =========================================================

    void setInt(
            PhoenixGpuProgram program,
            String name,
            int value
    );

    void setFloat(
            PhoenixGpuProgram program,
            String name,
            float value
    );

    void setInts(
            PhoenixGpuProgram program,
            String name,
            int... values
    );

    void setFloats(
            PhoenixGpuProgram program,
            String name,
            float... values
    );


    // =========================================================
    // EXECUTION
    // =========================================================

    /**
     * Ejecuta un compute shader.
     *
     * Internamente OpenGL:
     *
     * glUseProgram(...)
     * glDispatchCompute(x, y, z)
     */
    void dispatch(
            PhoenixGpuProgram program,
            int groupsX,
            int groupsY,
            int groupsZ
    );

    /**
     * Barrera de memoria entre operaciones GPU.
     *
     * Internamente podrá mapear a:
     *
     * glMemoryBarrier(...)
     */
    void memoryBarrier();


    /**
     * Espera a que terminen las operaciones pendientes.
     *
     * Debe utilizarse sólo cuando realmente sea necesario,
     * porque fuerza sincronización CPU/GPU.
     */
    void synchronize();


    // =========================================================
    // RELEASE
    // =========================================================

    /**
     * Libera un buffer GPU.
     */
    void release(
            PhoenixGpuBuffer buffer
    );

    /**
     * Libera un programa/kernel GPU.
     */
    void release(
            PhoenixGpuProgram program
    );

    /**
     * Libera todos los recursos GPU asociados
     * a un modelo concreto.
     *
     * Legacy hook for backends that own model-scoped GPU resources.
     */
    void releaseModel(
            long modelId
    );
}