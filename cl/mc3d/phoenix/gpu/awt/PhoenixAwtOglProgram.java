package cl.mc3d.phoenix.gpu.awt;

import cl.mc3d.phoenix.gpu.PhoenixGpuProgram;
import cl.mc3d.phoenix.gpu.PhoenixGpuProgramType;

import java.util.Objects;

final class PhoenixAwtOglProgram
        implements PhoenixGpuProgram {

    private final long id;
    private final String name;
    private final PhoenixGpuProgramType type;
    private final boolean valid;
    private final String buildLog;

    private volatile boolean released;


    PhoenixAwtOglProgram(
            long id,
            String name,
            PhoenixGpuProgramType type,
            boolean valid,
            String buildLog) {

        if (id <= 0) {
            throw new IllegalArgumentException("id must be > 0");
        }

        this.id = id;
        this.name = name != null ? name : "gpu-program-" + id;
        this.type = Objects.requireNonNull(type, "type");
        this.valid = valid;
        this.buildLog = buildLog != null ? buildLog : "";
    }


    @Override
    public long id() {
        return id;
    }


    @Override
    public String name() {
        return name;
    }


    @Override
    public PhoenixGpuProgramType type() {
        return type;
    }


    @Override
    public boolean isValid() {
        return valid;
    }


    @Override
    public String buildLog() {
        return buildLog;
    }


    @Override
    public boolean isReleased() {
        return released;
    }


    void markReleased() {
        released = true;
    }


    void ensureAlive() {

        if (released) {

            throw new IllegalStateException(
                    "GPU program already released: "
                    + name);
        }

        if (!valid) {

            throw new IllegalStateException(
                    "GPU program is invalid: "
                    + name
                    + "\n"
                    + buildLog);
        }
    }
}
