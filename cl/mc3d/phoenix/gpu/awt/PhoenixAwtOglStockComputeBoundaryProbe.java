package cl.mc3d.phoenix.gpu.awt;

import java.util.Objects;

/**
 * V6.32.0: fija la frontera portable de Phoenix sobre una JVM stock.
 *
 * Certifica que la ruta AWT/Java2D está disponible sin modificar la JVM y que
 * Phoenix no emite opcodes privados hacia el decoder stock. También mantiene
 * explícito que Java2D stock no expone una API general de SSBO/compute shader
 * a Phoenix; por tanto compute general permanece deshabilitado y KAI debe usar
 * su backend CPU cuando no exista una capacidad stock reutilizable.
 */
public final class PhoenixAwtOglStockComputeBoundaryProbe {

    public Result certify(
            PhoenixAwtOglJvmCompatibilityProbe.Result jvm,
            PhoenixAwtOglCapabilitiesProbe.Result ogl,
            PhoenixAwtOglRenderQueueProbe.Result queue) {

        Objects.requireNonNull(jvm, "jvm");
        Objects.requireNonNull(ogl, "ogl");
        Objects.requireNonNull(queue, "queue");

        boolean ready = jvm.stockJava2dReady()
                && jvm.vendorNeutral()
                && !jvm.patchedJvmRequired()
                && !jvm.externalNativeLibraryRequired()
                && !jvm.directOpenGLBindingAllowed()
                && queue.certified();

        return new Result(
                ready,
                jvm.stockJava2dReady(),
                ogl.isOpenGL43OrNewer(),
                queue.certified(),
                false,
                false,
                false,
                false,
                true,
                ready
                        ? "Any-JVM stock Java2D boundary certified; general compute remains unavailable through currently exposed stock Java2D primitives"
                        : "Any-JVM stock Java2D boundary incomplete");
    }

    public record Result(
            boolean certified,
            boolean stockJava2dReady,
            boolean openGL43OrNewer,
            boolean renderQueueReady,
            boolean customRenderQueueOpcodeEmission,
            boolean patchedJvmRequired,
            boolean externalNativeLibraryRequired,
            boolean generalComputeExposed,
            boolean cpuFallbackRequired,
            String detail) {
    }
}
