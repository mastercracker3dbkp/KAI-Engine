package cl.mc3d.kai.llama;

/**
 * Engine-level non-OOM signal emitted when LLAMA preflight proves that the
 * requested context cannot fit the configured memory budget.
 * Control Plane can classify this as RESOURCE_EXHAUSTED without retrying the
 * identical request under identical conditions.
 */
public final class KAIResourceExhaustedException extends IllegalStateException {
    private final String resourceKind;
    private final int requestedContext;
    private final long requestedBytes;
    private final long availableBytes;
    private final String reasonCode;

    public KAIResourceExhaustedException(String message, String resourceKind,
            int requestedContext, long requestedBytes, long availableBytes,
            String reasonCode) {
        super(message);
        this.resourceKind = resourceKind == null ? "" : resourceKind;
        this.requestedContext = requestedContext;
        this.requestedBytes = Math.max(0L, requestedBytes);
        this.availableBytes = Math.max(0L, availableBytes);
        this.reasonCode = reasonCode == null ? "" : reasonCode;
    }

    public String resourceKind() { return resourceKind; }
    public int requestedContext() { return requestedContext; }
    public long requestedBytes() { return requestedBytes; }
    public long availableBytes() { return availableBytes; }
    public String reasonCode() { return reasonCode; }
}
