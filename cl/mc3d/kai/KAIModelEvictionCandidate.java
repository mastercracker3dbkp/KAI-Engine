package cl.mc3d.kai;

import java.util.Objects;

/**
 * One node-local model selected as an eligible RAM-eviction candidate.
 *
 * <p>V6.43.0 is advisory only: a candidate describes what could be evicted;
 * it never unloads the runtime.</p>
 */
public final class KAIModelEvictionCandidate {
    private final KAIModelResidency residency;
    private final long releasableBytes;
    private final int rank;

    KAIModelEvictionCandidate(KAIModelResidency residency, long releasableBytes, int rank) {
        this.residency = Objects.requireNonNull(residency, "residency");
        this.releasableBytes = Math.max(0L, releasableBytes);
        this.rank = Math.max(1, rank);
    }

    public KAIModelResidency residency() { return residency; }
    public KAIModelKey modelKey() { return residency.modelKey(); }
    public long releasableBytes() { return releasableBytes; }
    public int rank() { return rank; }
    public int priority() { return residency.priority(); }
    public long lastUsedEpochMs() { return residency.lastUsedEpochMs(); }

    @Override
    public String toString() {
        return "#" + rank + " " + modelKey().id()
                + " priority=" + priority()
                + " lastUsed=" + lastUsedEpochMs()
                + " releasableBytes=" + releasableBytes;
    }
}
