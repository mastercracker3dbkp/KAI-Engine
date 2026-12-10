package cl.mc3d.kai.capability;

import java.util.*;
import java.util.regex.Pattern;

/**
 * Stable planner-visible description of one KAI operation.
 *
 * The registry is descriptive in V6.43.0: KAIManager controls plan state while
 * the existing engines remain the execution implementations.
 */
public record KAICapability(String id,
                            String component,
                            String operation,
                            String description,
                            Set<KAIDataKind> inputs,
                            Set<KAIDataKind> outputs,
                            Set<KAICapabilityRequirement> requirements,
                            List<KAIParameterDescriptor> parameters,
                            boolean plannerVisible) {
    private static final Pattern ID = Pattern.compile("[a-z][a-z0-9]*(?:[._-][a-z0-9]+)+");
    private static final Pattern TOKEN = Pattern.compile("[a-z][a-z0-9_-]*");

    public KAICapability {
        id = normalized(id, "id");
        component = normalized(component, "component");
        operation = normalized(operation, "operation");
        if (!ID.matcher(id).matches()) throw new IllegalArgumentException("invalid capability id: " + id);
        if (!TOKEN.matcher(component).matches()) throw new IllegalArgumentException("invalid component: " + component);
        if (!TOKEN.matcher(operation).matches()) throw new IllegalArgumentException("invalid operation: " + operation);
        description = Objects.requireNonNullElse(description, "").trim();
        inputs = immutableEnumSet(inputs, KAIDataKind.class);
        outputs = immutableEnumSet(outputs, KAIDataKind.class);
        requirements = immutableEnumSet(requirements, KAICapabilityRequirement.class);
        parameters = parameters == null ? List.of() : List.copyOf(parameters);
        HashSet<String> names = new HashSet<>();
        for (KAIParameterDescriptor p : parameters) {
            if (!names.add(p.name())) throw new IllegalArgumentException("duplicate parameter " + p.name() + " in " + id);
        }
        if (outputs.isEmpty()) throw new IllegalArgumentException("capability must declare at least one output: " + id);
    }

    public boolean accepts(KAIDataKind kind) {
        return inputs.contains(kind);
    }

    public boolean produces(KAIDataKind kind) {
        return outputs.contains(kind);
    }

    private static String normalized(String value, String label) {
        String v = Objects.requireNonNull(value, label).trim().toLowerCase(Locale.ROOT);
        if (v.isEmpty()) throw new IllegalArgumentException(label + " is empty");
        return v;
    }

    private static <E extends Enum<E>> Set<E> immutableEnumSet(Set<E> values, Class<E> type) {
        if (values == null || values.isEmpty()) return Set.of();
        return Collections.unmodifiableSet(EnumSet.copyOf(values));
    }
}
