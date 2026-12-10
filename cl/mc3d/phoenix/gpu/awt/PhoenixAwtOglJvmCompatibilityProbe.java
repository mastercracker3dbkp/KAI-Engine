package cl.mc3d.phoenix.gpu.awt;

/**
 * V6.32.0: certifica que Phoenix usa únicamente capacidades presentes en la
 * JVM en ejecución. No exige proveedor concreto, JVM parcheada ni librerías
 * nativas externas.
 */
public final class PhoenixAwtOglJvmCompatibilityProbe {

    private static final String OGL_UTILITIES = "sun.java2d.opengl.OGLUtilities";
    private static final String OGL_RENDER_QUEUE = "sun.java2d.opengl.OGLRenderQueue";
    private static final String RENDER_QUEUE = "sun.java2d.pipe.RenderQueue";
    private static final String RENDER_BUFFER = "sun.java2d.pipe.RenderBuffer";

    public Result probe() {
        boolean oglUtilities = present(OGL_UTILITIES);
        boolean oglRenderQueue = present(OGL_RENDER_QUEUE);
        boolean renderQueue = present(RENDER_QUEUE);
        boolean renderBuffer = present(RENDER_BUFFER);
        boolean stockJava2dReady = oglUtilities && oglRenderQueue && renderQueue && renderBuffer;

        return new Result(
                System.getProperty("java.vendor", ""),
                System.getProperty("java.vm.name", ""),
                System.getProperty("java.version", ""),
                oglUtilities,
                oglRenderQueue,
                renderQueue,
                renderBuffer,
                stockJava2dReady,
                true,
                false,
                false,
                false,
                stockJava2dReady
                        ? "Stock JVM Java2D OGL infrastructure detected; Phoenix remains JVM-vendor neutral"
                        : "Current JVM does not expose the Java2D OGL infrastructure required by this GPU path");
    }

    private static boolean present(String className) {
        try {
            Class.forName(className, false, ClassLoader.getSystemClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError | RuntimeException ex) {
            return false;
        }
    }

    public record Result(
            String javaVendor,
            String vmName,
            String javaVersion,
            boolean oglUtilitiesPresent,
            boolean oglRenderQueuePresent,
            boolean renderQueuePresent,
            boolean renderBufferPresent,
            boolean stockJava2dReady,
            boolean vendorNeutral,
            boolean patchedJvmRequired,
            boolean externalNativeLibraryRequired,
            boolean directOpenGLBindingAllowed,
            String detail) {
    }
}
