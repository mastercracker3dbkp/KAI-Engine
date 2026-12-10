package cl.mc3d.phoenix.gpu.awt;

import java.awt.image.BufferedImageOp;
import java.util.Objects;

/**
 * Operación numérica Phoenix ejecutable por la infraestructura de
 * fragment shaders que ya pertenece a AWT/Java2D.
 *
 * No representa GLSL ni un GL_COMPUTE_SHADER. Es una descripción
 * semántica que Phoenix traduce a una primitiva Java2D acelerada.
 */
public final class PhoenixAwtGpuOp {

    public enum Type {
        AFFINE,
        LOOKUP,
        WEIGHTED_NEIGHBORHOOD_3X3,
        WEIGHTED_NEIGHBORHOOD_5X5
    }

    private final Type type;
    private final String name;
    private final BufferedImageOp operation;


    PhoenixAwtGpuOp(
            Type type,
            String name,
            BufferedImageOp operation) {

        this.type =
                Objects.requireNonNull(
                        type,
                        "type");

        this.name =
                Objects.requireNonNull(
                        name,
                        "name");

        this.operation =
                Objects.requireNonNull(
                        operation,
                        "operation");
    }


    public Type type() {
        return type;
    }


    public String name() {
        return name;
    }


    BufferedImageOp operation() {
        return operation;
    }


    @Override
    public String toString() {

        return "PhoenixAwtGpuOp{" 
                + "type="
                + type
                + ", name='"
                + name
                + '\''
                + '}';
    }
}
