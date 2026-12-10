package cl.mc3d.kai;

/**
 * Node-local safe-admission rejection. This is not a model/runtime corruption:
 * the request may be admitted on another node with a different RAM/VRAM budget.
 */
public final class KAILocalResourceAdmissionException extends IllegalStateException {
    private final String modelId;
    private final String resourceKind;
    private final long modelBytes;
    private final long requestedBytes;
    private final long availableBytes;
    private final long deficitBytes;
    private final String reasonCode;

    public KAILocalResourceAdmissionException(String message, String modelId,
            String resourceKind, long modelBytes, long requestedBytes,
            long availableBytes, long deficitBytes, String reasonCode) {
        super(message);
        this.modelId = modelId == null ? "" : modelId;
        this.resourceKind = resourceKind == null ? "" : resourceKind;
        this.modelBytes = Math.max(0L, modelBytes);
        this.requestedBytes = Math.max(0L, requestedBytes);
        this.availableBytes = Math.max(0L, availableBytes);
        this.deficitBytes = Math.max(0L, deficitBytes);
        this.reasonCode = reasonCode == null ? "" : reasonCode;
    }

    public String modelId() { return modelId; }
    public String resourceKind() { return resourceKind; }
    public long modelBytes() { return modelBytes; }
    public long requestedBytes() { return requestedBytes; }
    public long availableBytes() { return availableBytes; }
    public long deficitBytes() { return deficitBytes; }
    public String reasonCode() { return reasonCode; }
}
