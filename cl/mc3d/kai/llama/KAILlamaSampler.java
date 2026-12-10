package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Sampler KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_sampler;
 *
 * de llama.cpp.
 *
 * Un sampler puede representar:
 *
 * - greedy
 * - distribution
 * - top-k
 * - top-p
 * - temperature
 * - sampler chain
 *
 * La clase representa el HANDLE/ESTADO del sampler.
 *
 * El algoritmo de sampling es ejecutado por KAILlama
 * o por la implementación concreta:
 *
 *     KAILlamaRuntime
 *     KAILlamaCPU
 *     etc.
 *
 * Arquitectura:
 *
 * logits
 *   ↓
 * KAILlamaSampler
 *   │
 *   ├── top-k
 *   ├── top-p
 *   ├── temperature
 *   └── dist
 *        ↓
 *      token
 */
public final class KAILlamaSampler {

    /**
     * Identificador interno.
     */
    private final long id;

    /**
     * Tipo del sampler.
     */
    private final KAILlamaSamplerType type;

    /**
     * Nombre descriptivo.
     *
     * Equivalente conceptual a:
     *
     * llama_sampler_name()
     */
    private final String name;

    /**
     * Configuración/estado específico del sampler.
     *
     * Equivalente conceptual al:
     *
     *     sampler->ctx
     *
     * de llama.cpp.
     *
     * Se mantiene interno para permitir distintos
     * algoritmos sin contaminar la API pública.
     */
    private final Object state;

    /**
     * Samplers hijos.
     *
     * Sólo utilizado cuando:
     *
     * type == CHAIN
     */
    private final List<KAILlamaSampler> children;

    /**
     * Último token aceptado.
     */
    private int lastAcceptedToken =
            KAILlama.TOKEN_NULL;

    /**
     * Número de tokens aceptados por este sampler.
     */
    private long acceptedTokens;

    /**
     * Estado lifecycle.
     */
    private volatile boolean closed;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    KAILlamaSampler(
            long id,
            KAILlamaSamplerType type,
            String name,
            Object state) {

        this.id = id;

        this.type =
                Objects.requireNonNull(
                        type,
                        "type");

        this.name =
                name != null
                        ? name
                        : type.name().toLowerCase();

        this.state = state;

        if (type == KAILlamaSamplerType.CHAIN) {

            this.children =
                    new ArrayList<>();

        } else {

            this.children =
                    null;
        }
    }


    // =========================================================
    // IDENTIFICATION
    // =========================================================

    public long id() {
        return id;
    }

    /**
     * Equivalente conceptual:
     *
     * llama_sampler_name()
     */
    public String name() {

        ensureOpen();

        return name;
    }

    public KAILlamaSamplerType type() {

        ensureOpen();

        return type;
    }


    // =========================================================
    // CHAIN
    //
    // llama_sampler_chain_add()
    // llama_sampler_chain_get()
    // llama_sampler_chain_n()
    // =========================================================

    void add(
            KAILlamaSampler sampler) {

        ensureOpen();

        ensureChain();

        Objects.requireNonNull(
                sampler,
                "sampler");

        if (sampler == this) {

            throw new IllegalArgumentException(
                    "A sampler chain cannot contain itself");
        }

        children.add(sampler);
    }

    KAILlamaSampler get(
            int index) {

        ensureOpen();

        ensureChain();

        return children.get(index);
    }

    int childCount() {

        ensureOpen();

        ensureChain();

        return children.size();
    }

    List<KAILlamaSampler> children() {

        ensureOpen();

        ensureChain();

        return Collections.unmodifiableList(
                children);
    }


    // =========================================================
    // ACCEPT
    //
    // llama_sampler_accept()
    // =========================================================

    void accept(
            int token) {

        ensureOpen();

        lastAcceptedToken =
                token;

        acceptedTokens++;

        if (state instanceof KAILlamaSamplerState samplerState) {
            samplerState.accept(token);
        }

        if (children != null) {
            for (KAILlamaSampler child : children) {
                child.accept(token);
            }
        }
    }

    public int lastAcceptedToken() {

        ensureOpen();

        return lastAcceptedToken;
    }

    public long acceptedTokens() {

        ensureOpen();

        return acceptedTokens;
    }


    // =========================================================
    // RESET
    //
    // llama_sampler_reset()
    // =========================================================

    void reset() {

        ensureOpen();

        lastAcceptedToken =
                KAILlama.TOKEN_NULL;

        acceptedTokens = 0;

        /*
         * En un chain propagamos reset
         * a todos los samplers.
         */
        if (children != null) {

            for (KAILlamaSampler sampler
                    : children) {

                sampler.reset();
            }
        }

        /*
         * Estado específico del sampler.
         */
        if (state instanceof KAILlamaSamplerState samplerState) {

            samplerState.reset();
        }
    }


    // =========================================================
    // INTERNAL STATE
    // =========================================================

    Object state() {

        ensureOpen();

        return state;
    }

    <T> T state(
            Class<T> stateClass) {

        ensureOpen();

        Objects.requireNonNull(
                stateClass,
                "stateClass");

        if (!stateClass.isInstance(state)) {

            throw new IllegalStateException(
                    "Sampler "
                    + name
                    + " does not contain state "
                    + stateClass.getName());
        }

        return stateClass.cast(
                state);
    }


    // =========================================================
    // LIFECYCLE
    //
    // llama_sampler_free()
    // =========================================================

    public boolean isClosed() {
        return closed;
    }

    void close() {

        if (closed) {
            return;
        }

        closed = true;

        /*
         * Si es una chain, la chain es propietaria
         * de los samplers añadidos.
         *
         * Esto sigue el mismo concepto de ownership
         * de llama_sampler_chain.
         */
        if (children != null) {

            for (KAILlamaSampler sampler
                    : children) {

                sampler.close();
            }

            children.clear();
        }

        if (state instanceof AutoCloseable closeable) {

            try {

                closeable.close();

            } catch (Exception e) {

                throw new IllegalStateException(
                        "Could not release sampler "
                        + name,
                        e);
            }
        }
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    private void ensureChain() {

        if (type
                != KAILlamaSamplerType.CHAIN) {

            throw new IllegalStateException(
                    "Sampler is not a chain: "
                    + name);
        }
    }

    private void ensureOpen() {

        if (closed) {

            throw new IllegalStateException(
                    "KAILlamaSampler has already been freed: "
                    + name);
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaSampler{" +
                "id=" + id +
                ", type=" + type +
                ", name='" + name + '\'' +
                ", children=" +
                (children != null
                        ? children.size()
                        : 0) +
                ", acceptedTokens=" +
                acceptedTokens +
                '}';
    }
}