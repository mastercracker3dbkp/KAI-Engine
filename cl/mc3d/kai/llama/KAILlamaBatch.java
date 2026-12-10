package cl.mc3d.kai.llama;

import java.util.Arrays;

/**
 * Batch de entrada para KAI.
 *
 * Equivalente conceptual a:
 *
 *     struct llama_batch;
 *
 * de llama.cpp.
 *
 * Puede contener:
 *
 * - tokens
 * - embeddings
 * - posiciones
 * - sequence IDs
 * - indicador de generación de logits
 *
 * Flujo:
 *
 * KAILlamaBatch
 *      ↓
 * KAILlama.decode()
 *      ↓
 * KAILlamaInferenceEngine
 *      ↓
 * CUDA directo (si está certificado) / CPU fallback
 */
public final class KAILlamaBatch {

    /**
     * Capacidad máxima de tokens/entradas.
     */
    private final int capacity;

    /**
     * Dimensión del embedding.
     *
     * 0 significa que el batch utiliza token IDs.
     */
    private final int embeddingSize;

    /**
     * Número máximo de secuencias.
     */
    private final int maxSequences;


    // =========================================================
    // DATA
    // =========================================================

    /**
     * Token IDs.
     *
     * Se usa cuando embeddingSize == 0.
     */
    private final int[] tokens;

    /**
     * Embeddings.
     *
     * Layout:
     *
     * embeddings[
     *     tokenIndex * embeddingSize + dimension
     * ]
     *
     * Se usa cuando embeddingSize > 0.
     */
    private final float[] embeddings;

    /**
     * Posición lógica de cada entrada.
     */
    private final int[] positions;

    /**
     * Optional 4-plane M-RoPE decoder positions, laid out per entry as
     * [t,x,y,z]. Normal text entries store the scalar logical position in all
     * four planes. Physical KV positions remain in {@link #positions}.
     */
    private final int[][] ropePositions;

    private boolean customRopePositions;

    /**
     * Número de secuencias a las que pertenece
     * cada token.
     */
    private final int[] sequenceCount;

    /**
     * IDs de secuencia.
     *
     * sequenceIds[token][sequence]
     */
    private final int[][] sequenceIds;

    /**
     * Indica si esa entrada debe generar logits.
     */
    private final boolean[] logits;


    // =========================================================
    // STATE
    // =========================================================

    /**
     * Número actual de entradas.
     */
    private int tokenCount;


    // =========================================================
    // CONSTRUCTOR
    // =========================================================

    public KAILlamaBatch(
            int maxTokens,
            int embeddingSize,
            int maxSequences) {

        if (maxTokens <= 0) {

            throw new IllegalArgumentException(
                    "maxTokens must be > 0");
        }

        if (embeddingSize < 0) {

            throw new IllegalArgumentException(
                    "embeddingSize < 0");
        }

        if (maxSequences <= 0) {

            throw new IllegalArgumentException(
                    "maxSequences must be > 0");
        }

        this.capacity =
                maxTokens;

        this.embeddingSize =
                embeddingSize;

        this.maxSequences =
                maxSequences;

        this.positions =
                new int[maxTokens];

        this.ropePositions =
                new int[maxTokens][4];

        this.sequenceCount =
                new int[maxTokens];

        this.sequenceIds =
                new int[maxTokens][maxSequences];

        this.logits =
                new boolean[maxTokens];

        /*
         * Batch basado en tokens.
         */
        if (embeddingSize == 0) {

            this.tokens =
                    new int[maxTokens];

            this.embeddings =
                    null;

        } else {

            /*
             * Batch basado en embeddings.
             */
            this.tokens =
                    null;

            this.embeddings =
                    new float[
                            maxTokens
                                    * embeddingSize];
        }
    }


    // =========================================================
    // ADD TOKEN
    // =========================================================

    /**
     * Añade un token perteneciente a una única secuencia.
     *
     * Es suficiente para el primer Main de KAI.
     */
    public void addToken(
            int token,
            int position,
            int sequenceId,
            boolean outputLogits) {

        ensureTokenMode();
        ensureCapacity();

        int index =
                tokenCount;

        tokens[index] =
                token;

        positions[index] =
                position;
        setScalarRopePosition(index, position);

        sequenceCount[index] =
                1;

        sequenceIds[index][0] =
                sequenceId;

        logits[index] =
                outputLogits;

        tokenCount++;
    }


    /**
     * Añade un token perteneciente a varias secuencias.
     *
     * Útil posteriormente para:
     *
     * - batching
     * - prompt sharing
     * - múltiples secuencias
     */
    public void addToken(
            int token,
            int position,
            int[] sequences,
            boolean outputLogits) {

        ensureTokenMode();
        ensureCapacity();

        if (sequences == null
                || sequences.length == 0) {

            throw new IllegalArgumentException(
                    "sequences is empty");
        }

        if (sequences.length
                > maxSequences) {

            throw new IllegalArgumentException(
                    "Too many sequences: "
                    + sequences.length);
        }

        int index =
                tokenCount;

        tokens[index] =
                token;

        positions[index] =
                position;
        setScalarRopePosition(index, position);

        sequenceCount[index] =
                sequences.length;

        System.arraycopy(
                sequences,
                0,
                sequenceIds[index],
                0,
                sequences.length);

        logits[index] =
                outputLogits;

        tokenCount++;
    }


    // =========================================================
    // ADD EMBEDDING
    // =========================================================

    /**
     * Añade un embedding de entrada.
     */
    public void addEmbedding(
            float[] embedding,
            int position,
            int sequenceId,
            boolean outputLogits) {

        ensureEmbeddingMode();
        ensureCapacity();

        if (embedding == null) {

            throw new IllegalArgumentException(
                    "embedding == null");
        }

        if (embedding.length
                != embeddingSize) {

            throw new IllegalArgumentException(
                    "Invalid embedding size: "
                    + embedding.length
                    + ", expected="
                    + embeddingSize);
        }

        int index =
                tokenCount;

        System.arraycopy(
                embedding,
                0,
                embeddings,
                index * embeddingSize,
                embeddingSize);

        positions[index] =
                position;
        setScalarRopePosition(index, position);

        sequenceCount[index] =
                1;

        sequenceIds[index][0] =
                sequenceId;

        logits[index] =
                outputLogits;

        tokenCount++;
    }


    /**
     * Adds an embedding whose physical KV slot is {@code position} but whose
     * decoder RoPE position is a Qwen-style 4-plane tuple [t,x,y,z].
     */
    public void addEmbeddingMrope(
            float[] embedding,
            int position,
            int[] ropePosition,
            int sequenceId,
            boolean outputLogits) {

        ensureEmbeddingMode();
        ensureCapacity();
        if (embedding == null || embedding.length != embeddingSize) {
            throw new IllegalArgumentException("Invalid M-RoPE embedding size");
        }
        if (ropePosition == null || ropePosition.length != 4) {
            throw new IllegalArgumentException("M-RoPE position must have 4 planes");
        }
        for (int p : ropePosition) if (p < 0) throw new IllegalArgumentException("negative M-RoPE position");

        int index = tokenCount;
        System.arraycopy(embedding, 0, embeddings, index * embeddingSize, embeddingSize);
        positions[index] = position;
        System.arraycopy(ropePosition, 0, ropePositions[index], 0, 4);
        if (!(ropePosition[0] == position && ropePosition[1] == position
                && ropePosition[2] == position && ropePosition[3] == position)) {
            customRopePositions = true;
        }
        sequenceCount[index] = 1;
        sequenceIds[index][0] = sequenceId;
        logits[index] = outputLogits;
        tokenCount++;
    }


    // =========================================================
    // INFO
    // =========================================================

    public int tokenCount() {
        return tokenCount;
    }

    public int capacity() {
        return capacity;
    }

    /**
     * Independent, exact slice of a logical input batch. Physical positions,
     * all four M-RoPE planes, sequence memberships, logits flags and the
     * original custom-RoPE mode are preserved byte-for-byte. In particular,
     * a slice containing only scalar positions must not lose the custom mode
     * when the original multimodal batch has already selected explicit axes.
     * No tokenization or visual re-projection is performed here.
     */
    public KAILlamaBatch slice(int fromInclusive, int length) {
        if (fromInclusive < 0 || length <= 0 || fromInclusive > tokenCount
                || length > tokenCount - fromInclusive) {
            throw new IndexOutOfBoundsException("KAI_BATCH_SLICE_INVALID from="
                    + fromInclusive + " length=" + length + " entries=" + tokenCount);
        }
        KAILlamaBatch result = new KAILlamaBatch(length, embeddingSize, maxSequences);
        if (usesTokens()) {
            System.arraycopy(tokens, fromInclusive, result.tokens, 0, length);
        } else {
            int offset = Math.multiplyExact(fromInclusive, embeddingSize);
            int floats = Math.multiplyExact(length, embeddingSize);
            System.arraycopy(embeddings, offset, result.embeddings, 0, floats);
        }
        System.arraycopy(positions, fromInclusive, result.positions, 0, length);
        System.arraycopy(sequenceCount, fromInclusive, result.sequenceCount, 0, length);
        System.arraycopy(logits, fromInclusive, result.logits, 0, length);
        for (int i = 0; i < length; i++) {
            System.arraycopy(ropePositions[fromInclusive + i], 0,
                    result.ropePositions[i], 0, 4);
            System.arraycopy(sequenceIds[fromInclusive + i], 0,
                    result.sequenceIds[i], 0, maxSequences);
        }
        result.customRopePositions = customRopePositions;
        result.tokenCount = length;
        return result;
    }

    public int embeddingSize() {
        return embeddingSize;
    }

    public int maxSequences() {
        return maxSequences;
    }

    public boolean usesTokens() {
        return tokens != null;
    }

    public boolean usesEmbeddings() {
        return embeddings != null;
    }

    public boolean isEmpty() {
        return tokenCount == 0;
    }

    public boolean isFull() {
        return tokenCount == capacity;
    }


    // =========================================================
    // TOKEN ACCESS
    // =========================================================

    public int token(
            int index) {

        ensureTokenMode();
        checkIndex(index);

        return tokens[index];
    }


    // =========================================================
    // EMBEDDING ACCESS
    // =========================================================

    public float embedding(
            int index,
            int dimension) {

        ensureEmbeddingMode();
        checkIndex(index);

        if (dimension < 0
                || dimension >= embeddingSize) {

            throw new IndexOutOfBoundsException(
                    "Invalid embedding dimension: "
                    + dimension);
        }

        return embeddings[
                index * embeddingSize
                        + dimension];
    }

    public void copyEmbedding(
            int index,
            float[] destination) {

        ensureEmbeddingMode();
        checkIndex(index);

        if (destination == null
                || destination.length
                < embeddingSize) {

            throw new IllegalArgumentException(
                    "Destination too small");
        }

        System.arraycopy(
                embeddings,
                index * embeddingSize,
                destination,
                0,
                embeddingSize);
    }


    // =========================================================
    // POSITION
    // =========================================================

    public int position(
            int index) {

        checkIndex(index);

        return positions[index];
    }

    public boolean hasCustomRopePositions() {
        return customRopePositions;
    }

    public void copyRopePosition(int index, int[] destination) {
        checkIndex(index);
        if (destination == null || destination.length < 4) {
            throw new IllegalArgumentException("RoPE destination too small");
        }
        System.arraycopy(ropePositions[index], 0, destination, 0, 4);
    }

    public int[][] ropePositionsCopy() {
        int[][] copy = new int[tokenCount][4];
        for (int i = 0; i < tokenCount; i++) {
            System.arraycopy(ropePositions[i], 0, copy[i], 0, 4);
        }
        return copy;
    }

    /** Next scalar logical position after this batch (Qwen mtmd n_pos semantics). */
    public int nextLogicalRopePosition() {
        if (tokenCount == 0) return 0;
        int max = 0;
        for (int i = 0; i < tokenCount; i++) {
            max = Math.max(max, ropePositions[i][0]);
            max = Math.max(max, ropePositions[i][1]);
            max = Math.max(max, ropePositions[i][2]);
        }
        return Math.addExact(max, 1);
    }


    // =========================================================
    // SEQUENCES
    // =========================================================

    public int sequenceCount(
            int index) {

        checkIndex(index);

        return sequenceCount[index];
    }

    public int sequenceId(
            int index,
            int sequenceIndex) {

        checkIndex(index);

        int count =
                sequenceCount[index];

        if (sequenceIndex < 0
                || sequenceIndex >= count) {

            throw new IndexOutOfBoundsException(
                    "Invalid sequence index: "
                    + sequenceIndex);
        }

        return sequenceIds[index][sequenceIndex];
    }


    // =========================================================
    // LOGITS
    // =========================================================

    public boolean outputLogits(
            int index) {

        checkIndex(index);

        return logits[index];
    }

    public void outputLogits(
            int index,
            boolean value) {

        checkIndex(index);

        logits[index] =
                value;
    }


    // =========================================================
    // INTERNAL ARRAYS
    //
    // Uso interno KAI.
    // Evitamos copiarlos durante decode().
    // =========================================================

    int[] tokensInternal() {
        return tokens;
    }

    float[] embeddingsInternal() {
        return embeddings;
    }

    int[] positionsInternal() {
        return positions;
    }

    int[] sequenceCountInternal() {
        return sequenceCount;
    }

    int[][] sequenceIdsInternal() {
        return sequenceIds;
    }

    boolean[] logitsInternal() {
        return logits;
    }


    // =========================================================
    // CLEAR
    // =========================================================

    /**
     * Reutiliza el batch sin volver a asignar memoria.
     */
    public void clear() {

        /*
         * No es necesario borrar todos los arrays
         * para la ejecución, porque tokenCount define
         * la región válida.
         *
         * Pero limpiamos metadata por seguridad/debug.
         */

        Arrays.fill(
                logits,
                0,
                tokenCount,
                false);

        Arrays.fill(
                sequenceCount,
                0,
                tokenCount,
                0);

        tokenCount = 0;
    }


    // =========================================================
    // VALIDATION
    // =========================================================

    private void ensureCapacity() {

        if (tokenCount >= capacity) {

            throw new IllegalStateException(
                    "KAILlamaBatch capacity exceeded: "
                    + capacity);
        }
    }

    private void setScalarRopePosition(int index, int position) {
        ropePositions[index][0] = position;
        ropePositions[index][1] = position;
        ropePositions[index][2] = position;
        ropePositions[index][3] = position;
    }

    private void ensureTokenMode() {

        if (tokens == null) {

            throw new IllegalStateException(
                    "This batch uses embeddings, not tokens");
        }
    }

    private void ensureEmbeddingMode() {

        if (embeddings == null) {

            throw new IllegalStateException(
                    "This batch uses tokens, not embeddings");
        }
    }

    private void checkIndex(
            int index) {

        if (index < 0
                || index >= tokenCount) {

            throw new IndexOutOfBoundsException(
                    "Invalid batch index: "
                    + index
                    + ", tokenCount="
                    + tokenCount);
        }
    }


    // =========================================================
    // DEBUG
    // =========================================================

    @Override
    public String toString() {

        return "KAILlamaBatch{" +
                "tokenCount=" + tokenCount +
                ", capacity=" + capacity +
                ", embeddingSize=" + embeddingSize +
                ", maxSequences=" + maxSequences +
                ", mode=" +
                (usesTokens()
                        ? "TOKENS"
                        : "EMBEDDINGS") +
                '}';
    }
}