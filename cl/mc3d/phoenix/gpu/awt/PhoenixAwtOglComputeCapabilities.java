package cl.mc3d.phoenix.gpu.awt;

/**
 * Respuesta de QUERY_CAPABILITIES del decoder Phoenix V1.
 *
 * V6.32.0 mantiene Phoenix portable entre JVMs: no se requiere una JVM
 * parcheada ni un runtime de proveedor concreto. OpenGL 4.3+ por sí solo no
 * habilita compute general si Java2D stock no expone las primitivas necesarias.
 */
public record PhoenixAwtOglComputeCapabilities(
        int protocolVersion,
        boolean openGL43OrNewer,
        boolean renderQueueTransportReady,
        boolean stockJava2dReady,
        boolean vendorNeutralRuntime,
        boolean computeAvailable,
        boolean storageBuffersAvailable,
        String adapterId) {
}
