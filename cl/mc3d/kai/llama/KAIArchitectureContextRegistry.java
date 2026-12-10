package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.PhoenixGpuCompute;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * GGUF-driven context factory registry, distinct from graph compilation.
 * A new architecture registers its state factory here; KAILlamaRuntime does
 * not gain another family-specific token loop. Missing factory means the
 * established inference engine retains ownership of that architecture.
 */
public final class KAIArchitectureContextRegistry {
    @FunctionalInterface public interface Factory {
        Resources create(KAILlamaModel model, KAILlamaContextParams params, PhoenixGpuCompute compute);
    }
    public record Resources(KAIKVCache cache, KAIArchitectureBoundState state) {
        public Resources {
            Objects.requireNonNull(cache, "cache");
            Objects.requireNonNull(state, "state");
        }
    }
    private final Map<String,Factory> factories = new HashMap<>();
    public synchronized KAIArchitectureContextRegistry register(String architecture, Factory factory) {
        Objects.requireNonNull(factory, "factory");
        String key = normalize(architecture);
        if (factories.putIfAbsent(key, factory) != null)
            throw new IllegalArgumentException("ARCHITECTURE_CONTEXT_ALREADY_REGISTERED " + key);
        return this;
    }
    public Resources createIfRegistered(KAILlamaModel model, KAILlamaContextParams params,
            PhoenixGpuCompute compute) {
        Objects.requireNonNull(model);Objects.requireNonNull(params);Objects.requireNonNull(compute);
        // General.architecture from the loaded GGUF is the authority, never
        // the filename or the selected UI model alias.
        Object raw = model.metadata().get("general.architecture");
        String architecture = normalize(raw instanceof String text ? text : model.architecture());
        if (!architecture.equals(normalize(model.architecture())))
            throw new IllegalArgumentException("ARCHITECTURE_CONTEXT_GGUF_MISMATCH");
        Factory factory;
        synchronized (this) { factory = factories.get(architecture); }
        if (factory == null) return null;
        return factory.create(model, params, compute);
    }
    public static KAIArchitectureContextRegistry defaults() {
        return new KAIArchitectureContextRegistry()
                .register("qwen35", KAIQwen35HybridInferenceEngine::create)
                .register("qwen3.5", KAIQwen35HybridInferenceEngine::create);
    }
    private static String normalize(String text) {
        if (text == null || text.isBlank())
            throw new IllegalArgumentException("ARCHITECTURE_CONTEXT_ID_MISSING");
        return text.trim().toLowerCase(Locale.ROOT);
    }
}
