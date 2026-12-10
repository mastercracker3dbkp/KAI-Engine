package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * V6.32.0: pipeline Phoenix seguro sobre los BIOP shaders stock de Java2D.
 *
 * La exploración V6.32.0..V6.32.0 confirmó dos capacidades distintas:
 *
 * 1) BufferedImage/managed TEXTURE -> BIOP shader -> FBO funciona.
 * 2) FBO/RTT -> FBO por Graphics2D.drawImage(VolatileImage) funciona.
 *
 * En cambio, forzar FBO/RTT -> BIOP -> FBO por la firma interna IsoBlit
 * no forma parte de la ruta soportada por OGLBufImgOps y V6.32.0 llegó a
 * provocar un crash nativo de awt.dll. Por seguridad, la composición BIOP
 * vuelve a usar el HOST_BRIDGE certificado en V6.32.0. El transporte FBO->FBO
 * GPU-resident se certifica por separado con PhoenixAwtOglResidentCopyProbe.
 */
public final class PhoenixAwtGpuPipeline {

    private static final int MAX_ACCEPTED_STAGE_DELTA =
            PhoenixAwtOglImageOpExecutor.MAX_ACCEPTED_STAGE_DELTA;

    private final PhoenixAwtOglImageOpExecutor executor;
    private final List<PhoenixAwtGpuOp> operations = new ArrayList<>();


    PhoenixAwtGpuPipeline(
            PhoenixAwtOglImageOpExecutor executor) {

        this.executor = Objects.requireNonNull(executor, "executor");
    }


    public PhoenixAwtGpuPipeline then(
            PhoenixAwtGpuOp operation) {

        operations.add(Objects.requireNonNull(operation, "operation"));
        return this;
    }


    public int size() {
        return operations.size();
    }


    public List<PhoenixAwtGpuOp> operations() {
        return Collections.unmodifiableList(operations);
    }


    /**
     * Ejecuta todas las operaciones por la ruta BIOP stock certificada.
     *
     * Entre etapas se usa el BufferedImage resultante del readback de la
     * etapa previa. Eso es deliberado en V6.32.0: evita la ruta FBO->BIOP
     * nativa no soportada y mantiene funcional la composición mientras se
     * desarrolla una extensión Java2D/Phoenix específica.
     */
    public Result execute(
            BufferedImage source) {

        Objects.requireNonNull(source, "source");

        if (operations.isEmpty()) {
            throw new IllegalStateException("Pipeline has no operations");
        }

        List<StageResult> stages = new ArrayList<>();

        BufferedImage gpuValue = source;
        BufferedImage cpuValue = source;
        BufferedImage finalOutput = null;

        int certifiedStages = 0;
        int hostBridges = 0;
        int verificationReadbacks = 0;
        int finalDelta = Integer.MAX_VALUE;

        for (int i = 0; i < operations.size(); i++) {

            PhoenixAwtGpuOp operation = operations.get(i);

            BufferedImage expectedChain =
                    operation.operation().filter(cpuValue, null);

            PhoenixAwtOglImageOpExecutor.StageExecution execution =
                    executor.execute(gpuValue, operation);

            verificationReadbacks++;

            if (!execution.certified()) {

                stages.add(new StageResult(
                        i,
                        operation.name(),
                        operation.type(),
                        false,
                        i == 0 ? "HOST_TEXTURE" : "HOST_BRIDGE",
                        execution.surfaceType(),
                        execution.textureTarget(),
                        execution.maxRgbDelta(),
                        "TEXTURE_SOURCE_BIOP",
                        Integer.MAX_VALUE,
                        execution.detail()));

                return new Result(
                        false,
                        operations.size(),
                        certifiedStages,
                        hostBridges,
                        operations.size() > 1 ? "HOST_BRIDGE" : "SINGLE_STAGE_FBO",
                        0,
                        verificationReadbacks,
                        finalDelta,
                        stages,
                        finalOutput,
                        "Safe BIOP pipeline stopped at stage " + (i + 1));
            }

            finalOutput = execution.output();

            finalDelta =
                    PhoenixAwtOglImageOpExecutor.maxRgbDelta(
                            expectedChain,
                            finalOutput);

            boolean stageCertified =
                    execution.maxRgbDelta() <= MAX_ACCEPTED_STAGE_DELTA
                    && finalDelta <= MAX_ACCEPTED_STAGE_DELTA;

            stages.add(new StageResult(
                    i,
                    operation.name(),
                    operation.type(),
                    stageCertified,
                    i == 0 ? "HOST_TEXTURE" : "HOST_BRIDGE",
                    execution.surfaceType(),
                    execution.textureTarget(),
                    execution.maxRgbDelta(),
                    "TEXTURE_SOURCE_BIOP",
                    Integer.MAX_VALUE,
                    execution.detail()
                    + "; cumulativeDelta=" + finalDelta
                    + "; safe HOST_BRIDGE input=" + (i > 0)));

            if (!stageCertified) {
                return new Result(
                        false,
                        operations.size(),
                        certifiedStages,
                        hostBridges,
                        operations.size() > 1 ? "HOST_BRIDGE" : "SINGLE_STAGE_FBO",
                        0,
                        verificationReadbacks,
                        finalDelta,
                        stages,
                        finalOutput,
                        "Safe BIOP pipeline output differs from CPU reference at stage "
                        + (i + 1));
            }

            certifiedStages++;

            if (i > 0) {
                hostBridges++;
            }

            gpuValue = finalOutput;
            cpuValue = expectedChain;
        }

        return new Result(
                certifiedStages == operations.size(),
                operations.size(),
                certifiedStages,
                hostBridges,
                operations.size() > 1 ? "HOST_BRIDGE" : "SINGLE_STAGE_FBO",
                0,
                verificationReadbacks,
                finalDelta,
                stages,
                finalOutput,
                "Safe composable BIOP pipeline certified; resident FBO transport is certified separately");
    }


    public record StageResult(
            int index,
            String name,
            PhoenixAwtGpuOp.Type type,
            boolean certified,
            String sourceSurfaceType,
            String surfaceType,
            int textureTarget,
            int maxRgbDelta,
            String residentSamplingMode,
            int alternateMaxRgbDelta,
            String detail) {

        public boolean hasPerStageReadback() {
            return maxRgbDelta >= 0 && maxRgbDelta != Integer.MAX_VALUE;
        }
    }


    public record Result(
            boolean certified,
            int stageCount,
            int certifiedStages,
            int hostBridgeCount,
            String interStageResidency,
            int residentTransitionCount,
            int verificationReadbackCount,
            int finalMaxRgbDelta,
            List<StageResult> stages,
            BufferedImage output,
            String detail) {

        public Result {
            stages = List.copyOf(stages);
        }

        public boolean gpuResidentBetweenStages() {
            return certified
                    && hostBridgeCount == 0
                    && residentTransitionCount == Math.max(0, stageCount - 1)
                    && (stageCount <= 1 || "GPU_FBO_CHAIN".equals(interStageResidency));
        }
    }
}
