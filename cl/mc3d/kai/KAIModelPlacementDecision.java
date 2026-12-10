package cl.mc3d.kai;

/** Immutable result of the node-local GPU/CPU placement decision. */
public final class KAIModelPlacementDecision {
    private final KAIModelPlacement placement;
    private final int deviceOrdinal;
    private final String deviceName;
    private final long modelBytes;
    private final long requiredVramBytes;
    private final long freeVramBytes;
    private final long totalVramBytes;
    private final long runtimeOverheadBytes;
    private final long safetyMarginBytes;
    private final String reason;

    public KAIModelPlacementDecision(KAIModelPlacement placement, int deviceOrdinal,
            String deviceName, long modelBytes, long requiredVramBytes,
            long freeVramBytes, long totalVramBytes, long runtimeOverheadBytes,
            long safetyMarginBytes, String reason) {
        this.placement = placement;
        this.deviceOrdinal = deviceOrdinal;
        this.deviceName = deviceName == null ? "" : deviceName;
        this.modelBytes = modelBytes;
        this.requiredVramBytes = requiredVramBytes;
        this.freeVramBytes = freeVramBytes;
        this.totalVramBytes = totalVramBytes;
        this.runtimeOverheadBytes = runtimeOverheadBytes;
        this.safetyMarginBytes = safetyMarginBytes;
        this.reason = reason == null ? "" : reason;
    }

    public KAIModelPlacement placement() { return placement; }
    public boolean gpu() { return placement == KAIModelPlacement.GPU; }
    public boolean cpu() { return placement == KAIModelPlacement.CPU; }
    public int deviceOrdinal() { return deviceOrdinal; }
    public String deviceName() { return deviceName; }
    public long modelBytes() { return modelBytes; }
    public long requiredVramBytes() { return requiredVramBytes; }
    public long freeVramBytes() { return freeVramBytes; }
    public long totalVramBytes() { return totalVramBytes; }
    public long runtimeOverheadBytes() { return runtimeOverheadBytes; }
    public long safetyMarginBytes() { return safetyMarginBytes; }
    public String reason() { return reason; }

    @Override
    public String toString() {
        return placement + " device=" + deviceOrdinal + " name=" + deviceName
                + " requiredVram=" + requiredVramBytes + " freeVram=" + freeVramBytes
                + " totalVram=" + totalVramBytes + " reason=" + reason;
    }
}
