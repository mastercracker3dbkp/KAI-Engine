package cl.mc3d.kai.llama;

import java.util.Random;

/**
 * Estado interno del sampler DIST de KAI.
 *
 * Equivalente conceptual al estado del sampler
 * de distribución de llama.cpp.
 *
 * Flujo:
 *
 * logits
 *   ↓
 * TOP_K
 *   ↓
 * TOP_P
 *   ↓
 * TEMPERATURE
 *   ↓
 * DIST
 *   │
 *   └── KAIDistSamplerState
 *          ├── seed
 *          └── random
 *   ↓
 * token seleccionado
 */
final class KAIDistSamplerState
        implements KAILlamaSamplerState {

    /**
     * Seed configurado.
     *
     * KAILlama.DEFAULT_SEED significa:
     * generar una seed automáticamente.
     */
    private final int seed;

    /**
     * Seed efectiva utilizada.
     *
     * Puede diferir de "seed" cuando el valor solicitado
     * fue DEFAULT_SEED.
     */
    private long effectiveSeed;

    /**
     * Generador pseudoaleatorio.
     */
    private Random random;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    KAIDistSamplerState(
            int seed) {

        this.seed = seed;

        reset();
    }


    // =========================================================
    // CONFIGURATION
    // =========================================================

    int seed() {

        return seed;
    }

    long effectiveSeed() {

        return effectiveSeed;
    }


    // =========================================================
    // RANDOM
    // =========================================================

    /**
     * Generador utilizado por el sampling engine.
     *
     * Package-private deliberadamente.
     */
    Random random() {

        return random;
    }


    /**
     * Devuelve un float en:
     *
     * [0.0, 1.0)
     */
    float nextFloat() {

        return random.nextFloat();
    }


    /**
     * Devuelve un double en:
     *
     * [0.0, 1.0)
     */
    double nextDouble() {

        return random.nextDouble();
    }


    /**
     * Devuelve un entero:
     *
     * 0 <= value < bound
     */
    int nextInt(
            int bound) {

        if (bound <= 0) {

            throw new IllegalArgumentException(
                    "bound must be > 0");
        }

        return random.nextInt(
                bound);
    }


    // =========================================================
    // RESET
    // =========================================================

    /**
     * Reinicia el RNG.
     *
     * Con una seed fija:
     *
     * reset() produce nuevamente la misma secuencia.
     *
     * Con DEFAULT_SEED:
     *
     * se genera una nueva seed.
     */
    @Override
    public void reset() {

        if (seed == KAILlama.DEFAULT_SEED) {

            effectiveSeed =
                    createRandomSeed();

        } else {

            effectiveSeed =
                    Integer.toUnsignedLong(
                            seed);
        }

        random =
                new Random(
                        effectiveSeed);
    }


    // =========================================================
    // LIFECYCLE
    // =========================================================

    @Override
    public void close() {

        /*
         * java.util.Random no requiere liberación.
         *
         * Eliminamos simplemente la referencia.
         */
        random = null;
    }


    // =========================================================
    // INTERNAL
    // =========================================================

    private static long createRandomSeed() {

        long time =
                System.nanoTime();

        long thread =
                Thread.currentThread()
                        .getId();

        long identity =
                System.identityHashCode(
                        new Object());

        /*
         * Mezcla simple para evitar usar únicamente
         * System.nanoTime().
         */
        long value =
                time
                ^ (thread << 32)
                ^ identity;

        /*
         * MurmurHash3-style finalizer.
         */
        value ^= value >>> 33;

        value *=
                0xff51afd7ed558ccdL;

        value ^= value >>> 33;

        value *=
                0xc4ceb9fe1a85ec53L;

        value ^= value >>> 33;

        return value;
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAIDistSamplerState{" +
                "seed=" + seed +
                ", effectiveSeed=" +
                effectiveSeed +
                '}';
    }
}