package cl.mc3d.kai.llama;

/**
 * V6.32.0 transaction journal prepared for V6.32.0 replay.
 * In this release it records exact token checkpoint begin/commit/abort state;
 * sampler replay remains GREEDY-only metadata and is not an authority change.
 */
final class KAICudaRecoveryJournal {
    enum State { IDLE, ACTIVE, COMMITTED, ABORTED }

    private State state = State.IDLE;
    private int position = -1;
    private long epochStart;
    private long epochEnd;
    private String samplerMode = "GREEDY";
    private int kvValidThrough = -1;
    private int ropePosition = -1;
    private long activationGeneration;
    private long checkpointId;
    private long commits;
    private long aborts;

    void begin(int position, long epochStart) {
        this.position = position;
        this.epochStart = epochStart;
        this.epochEnd = epochStart;
        this.samplerMode = "GREEDY";
        this.kvValidThrough = position - 1;
        this.ropePosition = position;
        this.activationGeneration = epochStart;
        this.checkpointId = commits + aborts + 1L;
        this.state = State.ACTIVE;
    }

    void commit(long epochEnd) {
        this.epochEnd = epochEnd;
        this.state = State.COMMITTED;
        commits++;
    }

    void abort() {
        this.state = State.ABORTED;
        aborts++;
    }

    State state() { return state; }
    int position() { return position; }
    long epochStart() { return epochStart; }
    long epochEnd() { return epochEnd; }
    String samplerMode() { return samplerMode; }
    int kvValidThrough() { return kvValidThrough; }
    int ropePosition() { return ropePosition; }
    long activationGeneration() { return activationGeneration; }
    long checkpointId() { return checkpointId; }
    long commits() { return commits; }
    long aborts() { return aborts; }
}
