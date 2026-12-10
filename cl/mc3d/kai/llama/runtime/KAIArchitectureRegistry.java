package cl.mc3d.kai.llama.runtime;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/** Architecture registry keyed only by the GGUF general.architecture metadata. */
public final class KAIArchitectureRegistry {
    private final Map<String, KAIArchitectureAdapter> adapters = new HashMap<>();

    public synchronized KAIArchitectureRegistry register(String id, KAIArchitectureAdapter adapter) {
        Objects.requireNonNull(adapter, "adapter");
        String key = key(id);
        if (adapters.putIfAbsent(key, adapter) != null)
            throw new IllegalArgumentException("ARCHITECTURE_ALREADY_REGISTERED " + key);
        return this;
    }

    public synchronized KAIArchitectureAdapter resolve(String arch) {
        KAIArchitectureAdapter found = adapters.get(key(arch));
        if (found == null)
            throw new UnsupportedOperationException("GGUF_ARCHITECTURE_ADAPTER_UNAVAILABLE " + arch);
        return found;
    }

    public synchronized KAIExecutionGraph compile(KAIModelDescriptor descriptor) {
        Objects.requireNonNull(descriptor, "descriptor");
        return resolve(descriptor.architecture()).buildGraph(descriptor);
    }

    public static KAIArchitectureRegistry defaults() {
        KAIArchitectureRegistry registry = new KAIArchitectureRegistry();
        KAIArchitectureAdapter transformer = descriptor -> {
            KAIExecutionGraph.Builder graph = KAIExecutionGraph.builder(descriptor.embeddingSize());
            String previous = KAIExecutionGraph.INPUT;
            for (int layer = 0; layer < descriptor.layerCount(); layer++) {
                String id = "layer." + layer;
                graph.add(id, KAIExecutionGraph.Operation.TRANSFORMER_BLOCK,
                        layer, KAIExecutionGraph.StateKind.KV_CACHE, previous);
                previous = id;
            }
            return graph.build();
        };
        // These model families already use the conventional transformer block
        // through the legacy path; this is a graph description, not certification.
        registry.register("llama", transformer);
        registry.register("qwen3", transformer);
        registry.register("qwen3moe", transformer);
        registry.register("qwen3vl", transformer);
        KAIArchitectureAdapter qwen35 = KAIArchitectureRegistry::qwen35;
        registry.register("qwen35", qwen35);
        registry.register("qwen3.5", qwen35);
        return registry;
    }

    private static KAIExecutionGraph qwen35(KAIModelDescriptor descriptor) {
        int layers = descriptor.layerCount();
        // Explicit mask takes precedence over interval as in llama.cpp.
        boolean[] recurrent = recurrentMask(descriptor.metadata("qwen35.attention.recurrent_layers"), layers);
        if (recurrent == null) {
            int interval = descriptor.metadataInt("qwen35.full_attention_interval", 4);
            if (interval <= 1) throw new IllegalArgumentException("QWEN35_ATTENTION_INTERVAL_INVALID");
            recurrent = new boolean[layers];
            for (int i = 0; i < layers; i++) recurrent[i] = ((i + 1) % interval) != 0;
        }
        KAIExecutionGraph.Builder graph = KAIExecutionGraph.builder(descriptor.embeddingSize());
        String previous = KAIExecutionGraph.INPUT;
        for (int i = 0; i < layers; i++) {
            boolean delta = recurrent[i];
            String id = "layer." + i;
            graph.add(id,
                    delta ? KAIExecutionGraph.Operation.GATED_DELTA_BLOCK
                          : KAIExecutionGraph.Operation.GATED_ATTENTION_BLOCK,
                    i, delta ? KAIExecutionGraph.StateKind.RECURRENT
                             : KAIExecutionGraph.StateKind.KV_CACHE,
                    previous);
            previous = id;
        }
        return graph.build();
    }

    private static boolean[] recurrentMask(Object value, int count) {
        if (value == null) return null;
        boolean[] mask = new boolean[count];
        final java.util.List<?> source;
        if (value instanceof boolean[] a) {
            if (a.length != count) throw new IllegalArgumentException("QWEN35_RECURRENT_MASK_LENGTH");
            return a.clone();
        } else if (value instanceof byte[] a) {
            java.util.ArrayList<Byte> bytes = new java.util.ArrayList<>(a.length);
            for (byte x : a) bytes.add(x);
            source = bytes;
        } else if (value instanceof short[] a) {
            java.util.ArrayList<Short> shorts = new java.util.ArrayList<>(a.length);
            for (short x : a) shorts.add(x);
            source = shorts;
        } else if (value instanceof int[] a) {
            source = java.util.Arrays.stream(a).boxed().toList();
        } else if (value instanceof long[] a) {
            source = java.util.Arrays.stream(a).boxed().toList();
        } else if (value instanceof Object[] a) {
            source = java.util.Arrays.asList(a);
        } else if (value instanceof java.util.List<?> a) {
            source = a;
        } else throw new IllegalArgumentException("QWEN35_RECURRENT_MASK_FORMAT");
        if (source.size() != count) throw new IllegalArgumentException("QWEN35_RECURRENT_MASK_LENGTH");
        for (int i = 0; i < count; i++) {
            Object v = source.get(i);
            if (v instanceof Boolean b) mask[i] = b;
            else if (v instanceof Number n && (n.intValue() == 0 || n.intValue() == 1)
                    && n.doubleValue() == n.intValue()) mask[i] = n.intValue() != 0;
            else throw new IllegalArgumentException("QWEN35_RECURRENT_MASK_VALUE at " + i);
        }
        return mask;
    }

    private static String key(String id) {
        if (id == null || id.isBlank()) throw new IllegalArgumentException("ARCHITECTURE_ID_EMPTY");
        return id.trim().toLowerCase(Locale.ROOT);
    }
}
