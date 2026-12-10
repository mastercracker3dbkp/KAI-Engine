package cl.mc3d.kai.capability;

import java.util.*;

/** Grouping of capabilities by KAI subsystem/component. */
public record KAIComponentDescriptor(String id,
                                     String description,
                                     List<KAICapability> capabilities) {
    public KAIComponentDescriptor {
        id = Objects.requireNonNull(id, "id").trim().toLowerCase(Locale.ROOT);
        if (id.isEmpty()) throw new IllegalArgumentException("component id is empty");
        description = Objects.requireNonNullElse(description, "").trim();
        capabilities = capabilities == null ? List.of() : List.copyOf(capabilities);
        for (KAICapability c : capabilities) {
            if (!c.component().equals(id)) {
                throw new IllegalArgumentException("capability " + c.id() + " belongs to " + c.component() + ", not " + id);
            }
        }
    }
}
