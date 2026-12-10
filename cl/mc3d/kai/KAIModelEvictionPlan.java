package cl.mc3d.kai;

import java.util.List;
import java.util.Objects;

/** Immutable advisory plan produced by {@link KAIModelEvictionPolicy}. */
public final class KAIModelEvictionPlan {
    private final String resource;
    private final long bytesToFree;
    private final String requiredModelId;
    private final List<KAIModelEvictionCandidate> candidates;
    private final long releasableBytes;
    private final int eligibleCount;

    KAIModelEvictionPlan(String resource, long bytesToFree, String requiredModelId,
            List<KAIModelEvictionCandidate> candidates, long releasableBytes, int eligibleCount) {
        this.resource = Objects.requireNonNull(resource, "resource");
        this.bytesToFree = Math.max(0L, bytesToFree);
        this.requiredModelId = requiredModelId == null ? "" : requiredModelId;
        this.candidates = List.copyOf(candidates);
        this.releasableBytes = Math.max(0L, releasableBytes);
        this.eligibleCount = Math.max(0, eligibleCount);
    }

    public String resource() { return resource; }
    public long bytesToFree() { return bytesToFree; }
    public String requiredModelId() { return requiredModelId; }
    public List<KAIModelEvictionCandidate> candidates() { return candidates; }
    public long releasableBytes() { return releasableBytes; }
    public int eligibleCount() { return eligibleCount; }
    public boolean satisfiable() { return bytesToFree == 0 || releasableBytes >= bytesToFree; }
    public boolean empty() { return candidates.isEmpty(); }

    @Override
    public String toString() {
        return "resource=" + resource + " bytesToFree=" + bytesToFree
                + " releasableBytes=" + releasableBytes + " satisfiable=" + satisfiable()
                + " candidates=" + candidates;
    }
}
