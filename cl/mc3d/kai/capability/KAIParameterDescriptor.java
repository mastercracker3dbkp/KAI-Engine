package cl.mc3d.kai.capability;

import java.util.Objects;

/** Declarative argument contract for a capability operation. */
public record KAIParameterDescriptor(String name,
                                     String type,
                                     boolean required,
                                     String description) {
    public KAIParameterDescriptor {
        name = requireToken(name, "name");
        type = requireToken(type, "type");
        description = Objects.requireNonNullElse(description, "").trim();
    }

    public static KAIParameterDescriptor required(String name, String type, String description) {
        return new KAIParameterDescriptor(name, type, true, description);
    }

    public static KAIParameterDescriptor optional(String name, String type, String description) {
        return new KAIParameterDescriptor(name, type, false, description);
    }

    private static String requireToken(String value, String label) {
        String v = Objects.requireNonNull(value, label).trim();
        if (v.isEmpty()) throw new IllegalArgumentException(label + " is empty");
        return v;
    }
}
