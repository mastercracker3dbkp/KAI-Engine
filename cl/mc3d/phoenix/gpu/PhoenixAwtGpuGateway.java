package cl.mc3d.phoenix.gpu;

import java.awt.Graphics;
import java.awt.GraphicsConfiguration;

/**
 * Gateway de acceso a GPU a través del pipeline OpenGL de AWT/Java2D.
 *
 * Esta interfaz NO expone OpenGL directamente.
 *
 * Su única responsabilidad es ejecutar código mientras
 * el contexto OpenGL administrado por Java2D está activo.
 *
 * Arquitectura:
 *
 * KAI
 *   ↓
 * PhoenixGpuCompute
 *   ↓
 * PhoenixAwtGpuGateway
 *   ↓
 * AWT / Java2D
 *   ↓
 * OpenGL
 *   ↓
 * GPU
 */
public interface PhoenixAwtGpuGateway {

    /**
     * Ejecuta una operación utilizando el contexto OpenGL
     * asociado a una superficie Graphics concreta.
     *
     * Útil principalmente para interoperabilidad gráfica.
     *
     * @param graphics superficie AWT/Java2D
     * @param operation operación que se ejecutará con
     *                  el contexto OpenGL activo
     *
     * @return true si fue posible entrar al contexto OpenGL
     */
    boolean withSurfaceContext(
            Graphics graphics,
            Runnable operation
    );

    /**
     * Ejecuta una operación utilizando el contexto OpenGL
     * compartido asociado a una GraphicsConfiguration.
     *
     * Esta es la operación preferida para KAI Compute,
     * porque no requiere una superficie de dibujo concreta.
     *
     * @param configuration configuración gráfica AWT
     * @param operation operación que se ejecutará con
     *                  el contexto OpenGL activo
     *
     * @return true si fue posible entrar al contexto OpenGL
     */
    boolean withSharedContext(
            GraphicsConfiguration configuration,
            Runnable operation
    );

    /**
     * Indica si el gateway puede utilizar el pipeline
     * OpenGL de Java2D para esta configuración.
     */
    boolean isAvailable(
            GraphicsConfiguration configuration
    );
}