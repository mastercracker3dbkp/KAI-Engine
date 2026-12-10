package cl.mc3d.kai.compute;

import cl.mc3d.kai.llama.KAICudaPrimitiveRoadmapProbe;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVecProbe;

/**
 * Model-independent CUDA device bootstrap.
 *
 * <p>This gate certifies the CUDA driver and generic primitive layer without
 * opening, materializing, or making resident any LLM/VLM/embedding model.
 * Model-specific quantization-plan certification and weight preload remain the
 * responsibility of the model runtime that later consumes CUDA.</p>
 */
public final class KAICudaComputeRuntime {
    public static final String VERSION = "v6.54.4";
    private KAICudaComputeRuntime() { }

    public static Status initialize(int deviceOrdinal) {
        long started = System.nanoTime();
        System.setProperty("kai.cuda.device.ordinal", Integer.toString(Math.max(0, deviceOrdinal)));
        System.out.println("[KAI-CUDA-COMPUTE-RUNTIME] stage=BEGIN device=" + Math.max(0, deviceOrdinal)
                + " model=NONE role=COMPUTE_ONLY");
        boolean driver = PhoenixCudaF32MatVecProbe.run();
        boolean primitives = driver && KAICudaPrimitiveRoadmapProbe.run();
        boolean ready = driver && primitives;
        long elapsedMs = (System.nanoTime() - started) / 1_000_000L;
        System.setProperty("kai.cuda.compute.ready", Boolean.toString(ready));
        System.setProperty("kai.cuda.compute.driverCertified", Boolean.toString(driver));
        System.setProperty("kai.cuda.compute.primitivesCertified", Boolean.toString(primitives));
        System.setProperty("kai.cuda.compute.elapsedMs", Long.toString(elapsedMs));
        String reason = ready ? "CUDA_COMPUTE_READY" : (!driver ? "CUDA_DRIVER_NOT_CERTIFIED" : "CUDA_PRIMITIVES_NOT_CERTIFIED");
        System.setProperty("kai.cuda.compute.reason", reason);
        System.out.println("[KAI-CUDA-COMPUTE-RUNTIME] stage=" + (ready ? "READY" : "FALLBACK")
                + " driverCertified=" + driver + " primitivesCertified=" + primitives
                + " model=NONE reason=" + reason + " elapsedMs=" + elapsedMs);
        return new Status(ready, driver, primitives, reason, elapsedMs);
    }

    public static Status initialize() { return initialize(Integer.getInteger("kai.cuda.device.ordinal", 0)); }

    public static boolean ready() { return Boolean.parseBoolean(System.getProperty("kai.cuda.compute.ready", "false")); }

    public record Status(boolean ready, boolean driverCertified, boolean primitivesCertified,
            String reason, long elapsedMs) { }
}
