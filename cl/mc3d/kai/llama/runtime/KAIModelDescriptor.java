package cl.mc3d.kai.llama.runtime;

import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Architecture-independent GGUF descriptor. No model filename, device, tokenizer
 * implementation or inference kernel is consulted to identify the architecture.
 * Tensor names are an inventory for future binding; their presence is NOT proof
 * that a numerical kernel for a model is available.
 */
public final class KAIModelDescriptor {
    private final String architecture;
    private final int layers;
    private final int embedding;
    private final Map<String, Object> metadata;
    private final Set<String> tensorNames;

    private KAIModelDescriptor(String architecture, int layers, int embedding,
            Map<String, Object> metadata, Set<String> tensorNames) {
        this.architecture = architecture;
        this.layers = layers;
        this.embedding = embedding;
        this.metadata = Collections.unmodifiableMap(metadata);
        this.tensorNames = Collections.unmodifiableSet(tensorNames);
    }

    public static KAIModelDescriptor fromGGUF(Map<String, ?> metadata, Set<String> tensorNames) {
        Objects.requireNonNull(metadata, "metadata");
        Objects.requireNonNull(tensorNames, "tensorNames");
        Object raw = metadata.get("general.architecture");
        if (!(raw instanceof String name) || name.isBlank()) {
            throw new IllegalArgumentException("GGUF_ARCHITECTURE_MISSING");
        }
        String arch = name.trim().toLowerCase(Locale.ROOT);
        int layers = positiveInt(metadata.get(arch + ".block_count"), arch + ".block_count");
        int embedding = positiveInt(metadata.get(arch + ".embedding_length"), arch + ".embedding_length");
        Map<String, Object> copy = new HashMap<>();
        for (Map.Entry<String, ?> e : metadata.entrySet()) {
            if (e.getKey() == null || e.getValue() == null) {
                throw new IllegalArgumentException("GGUF_NULL_METADATA_ENTRY");
            }
            // Immutable descriptor must not expose mutable GGUF array values.
            copy.put(e.getKey(), defensiveValue(e.getValue()));
        }
        Set<String> tensors = new HashSet<>();
        for (String tensor : tensorNames) {
            if (tensor == null || tensor.isBlank())
                throw new IllegalArgumentException("GGUF_EMPTY_TENSOR_NAME");
            tensors.add(tensor);
        }
        return new KAIModelDescriptor(arch, layers, embedding, copy, tensors);
    }

    private static Object defensiveValue(Object value) {
        if (value instanceof boolean[] arr) return arr.clone();
        if (value instanceof byte[] arr) return arr.clone();
        if (value instanceof short[] arr) return arr.clone();
        if (value instanceof char[] arr) return arr.clone();
        if (value instanceof int[] arr) return arr.clone();
        if (value instanceof long[] arr) return arr.clone();
        if (value instanceof float[] arr) return arr.clone();
        if (value instanceof double[] arr) return arr.clone();
        if (value instanceof Object[] arr) return arr.clone();
        if (value instanceof java.util.List<?> list) return java.util.List.copyOf(list);
        return value;
    }

    private static int positiveInt(Object raw, String key) {
        if (!(raw instanceof Number n) || !Double.isFinite(n.doubleValue())
                || n.doubleValue() < 1 || n.doubleValue() > Integer.MAX_VALUE
                || n.doubleValue() != Math.rint(n.doubleValue()))
            throw new IllegalArgumentException("GGUF_INVALID_INTEGER " + key);
        return n.intValue();
    }

    public String architecture() { return architecture; }
    public int layerCount() { return layers; }
    public int embeddingSize() { return embedding; }
    public Object metadata(String key) { return defensiveValue(metadata.get(key)); }
    public boolean hasTensor(String name) { return tensorNames.contains(name); }
    public Set<String> tensorNames() { return tensorNames; }
    public Map<String, Object> metadataSnapshot() {
        Map<String,Object> result = new HashMap<>();
        metadata.forEach((k,v) -> result.put(k, defensiveValue(v)));
        return Collections.unmodifiableMap(result);
    }
    public int metadataInt(String key, int defaultValue) {
        Object raw = metadata.get(key);
        return raw == null ? defaultValue : positiveInt(raw, key);
    }
}
