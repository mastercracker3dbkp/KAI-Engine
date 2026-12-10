package cl.mc3d.kai.llama;

import java.util.EnumMap;
import java.util.Map;

/**
 * V6.32.0 lightweight CPU-only MATVEC profile.
 *
 * Whole-projection latency is recorded simultaneously by physical GGUF tensor
 * type, Transformer role and the exact type+role cross-tab.  The cross-tab is
 * important for mixed Q4_K_M models: a role subtotal must never be assumed to
 * belong to one tensor type merely because that is common in a particular
 * quantization recipe.
 */
public final class KAICpuKernelProfile {

    public enum Role {
        ATTN_Q, ATTN_K, ATTN_V, ATTN_OUTPUT,
        FFN_GATE, FFN_UP, FFN_DOWN,
        OUTPUT, OTHER
    }

    private final EnumMap<KAITensorType, Mutable> byType =
            new EnumMap<>(KAITensorType.class);
    private final EnumMap<Role, Mutable> byRole = new EnumMap<>(Role.class);
    private final EnumMap<KAITensorType, EnumMap<Role, Mutable>> byTypeRole =
            new EnumMap<>(KAITensorType.class);
    private long totalCalls;
    private long totalNanos;
    private long totalRows;
    private long totalElements;

    public void record(KAITensorType type, String name, int rows, int cols, long nanos) {
        if (type == null || rows <= 0 || cols <= 0 || nanos < 0L) {
            throw new IllegalArgumentException("invalid kernel profile sample");
        }
        Role role = role(name);
        add(byType.computeIfAbsent(type, ignored -> new Mutable()), rows, cols, nanos);
        add(byRole.computeIfAbsent(role, ignored -> new Mutable()), rows, cols, nanos);
        EnumMap<Role, Mutable> roleMap = byTypeRole.computeIfAbsent(
                type, ignored -> new EnumMap<>(Role.class));
        add(roleMap.computeIfAbsent(role, ignored -> new Mutable()), rows, cols, nanos);
        totalCalls++;
        totalNanos += nanos;
        totalRows += rows;
        totalElements += (long) rows * cols;
    }

    private static void add(Mutable m, int rows, int cols, long nanos) {
        m.calls++;
        m.nanos += nanos;
        m.rows += rows;
        m.elements += (long) rows * cols;
    }

    private static Role role(String name) {
        if (name == null) return Role.OTHER;
        if (name.equals("token_embd.weight") || name.equals("output.weight")) return Role.OUTPUT;
        if (name.contains("attn_q.weight")) return Role.ATTN_Q;
        if (name.contains("attn_k.weight")) return Role.ATTN_K;
        if (name.contains("attn_v.weight")) return Role.ATTN_V;
        if (name.contains("attn_output.weight")) return Role.ATTN_OUTPUT;
        if (name.contains("ffn_gate.weight")) return Role.FFN_GATE;
        if (name.contains("ffn_up.weight")) return Role.FFN_UP;
        if (name.contains("ffn_down.weight")) return Role.FFN_DOWN;
        return Role.OTHER;
    }

    public Snapshot snapshot() {
        EnumMap<KAITensorType, TypeSnapshot> typeCopy = new EnumMap<>(KAITensorType.class);
        for (Map.Entry<KAITensorType, Mutable> entry : byType.entrySet()) {
            typeCopy.put(entry.getKey(), snapshot(entry.getValue()));
        }
        EnumMap<Role, TypeSnapshot> roleCopy = new EnumMap<>(Role.class);
        for (Map.Entry<Role, Mutable> entry : byRole.entrySet()) {
            roleCopy.put(entry.getKey(), snapshot(entry.getValue()));
        }
        EnumMap<KAITensorType, Map<Role, TypeSnapshot>> crossCopy =
                new EnumMap<>(KAITensorType.class);
        for (Map.Entry<KAITensorType, EnumMap<Role, Mutable>> typeEntry : byTypeRole.entrySet()) {
            EnumMap<Role, TypeSnapshot> oneType = new EnumMap<>(Role.class);
            for (Map.Entry<Role, Mutable> roleEntry : typeEntry.getValue().entrySet()) {
                oneType.put(roleEntry.getKey(), snapshot(roleEntry.getValue()));
            }
            crossCopy.put(typeEntry.getKey(), Map.copyOf(oneType));
        }
        return new Snapshot(totalCalls, totalNanos, totalRows, totalElements,
                typeCopy, roleCopy, crossCopy);
    }

    private static TypeSnapshot snapshot(Mutable m) {
        return new TypeSnapshot(m.calls, m.nanos, m.rows, m.elements);
    }

    public void reset() {
        byType.clear();
        byRole.clear();
        byTypeRole.clear();
        totalCalls = 0L;
        totalNanos = 0L;
        totalRows = 0L;
        totalElements = 0L;
    }

    private static final class Mutable {
        long calls;
        long nanos;
        long rows;
        long elements;
    }

    public record TypeSnapshot(long calls, long nanos, long rows, long elements) {
        public double millis() { return nanos / 1_000_000.0; }
        public double avgMillis() { return calls == 0 ? 0.0 : millis() / calls; }
        public TypeSnapshot plus(TypeSnapshot other) {
            return new TypeSnapshot(calls + other.calls, nanos + other.nanos,
                    rows + other.rows, elements + other.elements);
        }
    }

    public record Snapshot(
            long calls,
            long nanos,
            long rows,
            long elements,
            Map<KAITensorType, TypeSnapshot> byType,
            Map<Role, TypeSnapshot> byRole,
            Map<KAITensorType, Map<Role, TypeSnapshot>> byTypeRole) {

        public Snapshot {
            byType = Map.copyOf(byType);
            byRole = Map.copyOf(byRole);
            byTypeRole = Map.copyOf(byTypeRole);
        }

        public static Snapshot zero() {
            return new Snapshot(0L, 0L, 0L, 0L, Map.of(), Map.of(), Map.of());
        }

        public TypeSnapshot type(KAITensorType type) {
            return byType.getOrDefault(type, new TypeSnapshot(0L, 0L, 0L, 0L));
        }

        public TypeSnapshot role(Role role) {
            return byRole.getOrDefault(role, new TypeSnapshot(0L, 0L, 0L, 0L));
        }

        public TypeSnapshot typeRole(KAITensorType type, Role role) {
            Map<Role, TypeSnapshot> roles = byTypeRole.get(type);
            return roles == null
                    ? new TypeSnapshot(0L, 0L, 0L, 0L)
                    : roles.getOrDefault(role, new TypeSnapshot(0L, 0L, 0L, 0L));
        }

        /** Sum of all cross-tab roles for one type; must equal type(type). */
        public TypeSnapshot typeRoleTotal(KAITensorType type) {
            TypeSnapshot total = new TypeSnapshot(0L, 0L, 0L, 0L);
            for (Role role : Role.values()) total = total.plus(typeRole(type, role));
            return total;
        }

        public boolean crossTabInvariant(KAITensorType type) {
            TypeSnapshot a = type(type);
            TypeSnapshot b = typeRoleTotal(type);
            return a.calls == b.calls && a.nanos == b.nanos
                    && a.rows == b.rows && a.elements == b.elements;
        }

        public double millis() { return nanos / 1_000_000.0; }
    }
}
