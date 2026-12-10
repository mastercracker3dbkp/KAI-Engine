package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImage;
import java.util.Objects;

/**
 * V6.32.0: conserva la certificación de que el transporte FBO/RTT -> FBO de Java2D es
 * realmente GPU-resident aun cuando los BufferedImageOp shaders no puedan
 * reutilizar esa misma FBO como fuente programable.
 *
 * Ruta probada:
 *
 * BufferedImage -> Rescale shader -> FBO A
 * FBO A -> Graphics2D.drawImage(VolatileImage) -> FBO B
 * FBO B -> Graphics2D.drawImage(VolatileImage) -> FBO C
 *
 * Los snapshots se usan exclusivamente para certificar el resultado.
 */
public final class PhoenixAwtOglResidentCopyProbe {

    private static final int MAX_ACCEPTED_DELTA =
            PhoenixAwtOglImageOpExecutor.MAX_ACCEPTED_STAGE_DELTA;

    private final PhoenixAwtOglImageOpExecutor executor;
    private final PhoenixAwtGpuOps gpuOps;


    PhoenixAwtOglResidentCopyProbe(
            PhoenixAwtOglImageOpExecutor executor,
            PhoenixAwtGpuOps gpuOps) {

        this.executor =
                Objects.requireNonNull(
                        executor,
                        "executor");

        this.gpuOps =
                Objects.requireNonNull(
                        gpuOps,
                        "gpuOps");
    }


    public Result certify(
            BufferedImage source) {

        Objects.requireNonNull(
                source,
                "source");

        PhoenixAwtGpuOp affine =
                gpuOps.affine(
                        new float[]{
                                0.80f,
                                0.90f,
                                0.70f
                        },
                        new float[]{
                                20.0f,
                                12.0f,
                                28.0f
                        });

        BufferedImage expected =
                affine.operation()
                        .filter(
                                source,
                                null);

        PhoenixAwtOglImageOpExecutor.ResidentSurface first =
                null;

        PhoenixAwtOglImageOpExecutor.ResidentSurface second =
                null;

        PhoenixAwtOglImageOpExecutor.ResidentSurface third =
                null;

        try {

            PhoenixAwtOglImageOpExecutor.ResidentStageExecution firstExecution =
                    executor.executeFirstResident(
                            source,
                            affine);

            if (!firstExecution.certified()) {

                return Result.failed(
                        "First shader stage could not create the resident FBO");
            }

            first =
                    firstExecution.output();

            BufferedImage firstImage =
                    executor.snapshot(
                            first);

            int firstDelta =
                    PhoenixAwtOglImageOpExecutor.maxRgbDelta(
                            expected,
                            firstImage);

            PhoenixAwtOglImageOpExecutor.ResidentCopyExecution copy1 =
                    executor.copyResident(
                            first);

            if (!copy1.certified()) {

                return new Result(
                        false,
                        firstDelta,
                        Integer.MAX_VALUE,
                        Integer.MAX_VALUE,
                        0,
                        1,
                        first.surface().surfaceTypeName(),
                        first.surface().textureTarget(),
                        copy1.detail());
            }

            second =
                    copy1.output();

            BufferedImage secondImage =
                    executor.snapshot(
                            second);

            int secondDelta =
                    PhoenixAwtOglImageOpExecutor.maxRgbDelta(
                            expected,
                            secondImage);

            PhoenixAwtOglImageOpExecutor.ResidentCopyExecution copy2 =
                    executor.copyResident(
                            second);

            if (!copy2.certified()) {

                return new Result(
                        false,
                        firstDelta,
                        secondDelta,
                        Integer.MAX_VALUE,
                        1,
                        2,
                        second.surface().surfaceTypeName(),
                        second.surface().textureTarget(),
                        copy2.detail());
            }

            third =
                    copy2.output();

            BufferedImage thirdImage =
                    executor.snapshot(
                            third);

            int thirdDelta =
                    PhoenixAwtOglImageOpExecutor.maxRgbDelta(
                            expected,
                            thirdImage);

            boolean certified =
                    firstDelta <= MAX_ACCEPTED_DELTA
                    && secondDelta <= MAX_ACCEPTED_DELTA
                    && thirdDelta <= MAX_ACCEPTED_DELTA;

            return new Result(
                    certified,
                    firstDelta,
                    secondDelta,
                    thirdDelta,
                    2,
                    3,
                    third.surface().surfaceTypeName(),
                    third.surface().textureTarget(),
                    certified
                            ? "Java2D AWT RTT/FBO resident copy chain certified"
                            : "Resident copy output differs from CPU reference");

        } finally {

            try {
                executor.flushQueue();
            } catch (RuntimeException ignored) {
                // Preserve probe result.
            }

            if (third != null) {
                third.close();
            }

            if (second != null) {
                second.close();
            }

            if (first != null) {
                first.close();
            }
        }
    }


    public record Result(
            boolean certified,
            int firstStageDelta,
            int firstCopyDelta,
            int secondCopyDelta,
            int residentTransitions,
            int verificationReadbacks,
            String surfaceType,
            int textureTarget,
            String detail) {

        static Result failed(
                String detail) {

            return new Result(
                    false,
                    Integer.MAX_VALUE,
                    Integer.MAX_VALUE,
                    Integer.MAX_VALUE,
                    0,
                    0,
                    "UNAVAILABLE",
                    0,
                    detail);
        }
    }
}
