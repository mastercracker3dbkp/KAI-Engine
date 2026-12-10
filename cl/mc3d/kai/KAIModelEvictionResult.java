package cl.mc3d.kai;

import java.util.List;

/** Result of executing a node-local RAM/VRAM pressure plan. */
public record KAIModelEvictionResult(
        long requestedBytes,
        long releasedBytes,
        List<String> evictedModelIds,
        List<String> demotedModelIds,
        List<String> rejectedModelIds) {
    public KAIModelEvictionResult {
        requestedBytes = Math.max(0L, requestedBytes);
        releasedBytes = Math.max(0L, releasedBytes);
        evictedModelIds = List.copyOf(evictedModelIds == null ? List.of() : evictedModelIds);
        demotedModelIds = List.copyOf(demotedModelIds == null ? List.of() : demotedModelIds);
        rejectedModelIds = List.copyOf(rejectedModelIds == null ? List.of() : rejectedModelIds);
    }
    public KAIModelEvictionResult(long requestedBytes, long releasedBytes,
            List<String> evictedModelIds, List<String> rejectedModelIds) {
        this(requestedBytes, releasedBytes, evictedModelIds, List.of(), rejectedModelIds);
    }
    public boolean satisfied() { return requestedBytes == 0L || releasedBytes >= requestedBytes; }
}
