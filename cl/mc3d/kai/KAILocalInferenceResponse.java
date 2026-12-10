package cl.mc3d.kai;

/** Result returned by a node-local model owner JVM. */
public record KAILocalInferenceResponse(
        String requestId,
        boolean success,
        String output,
        String error,
        String ownerInstanceId,
        String ownerRuntimeId,
        long elapsedNanos,
        boolean complete,
        String stopReason) {

    public KAILocalInferenceResponse {
        requestId = requestId == null ? "" : requestId;
        output = output == null ? "" : output;
        error = error == null ? "" : error;
        ownerInstanceId = ownerInstanceId == null ? "" : ownerInstanceId;
        ownerRuntimeId = ownerRuntimeId == null ? "" : ownerRuntimeId;
        stopReason = stopReason == null ? "" : stopReason;
    }

    /** Backward-compatible constructor for control/error paths without completion metadata. */
    public KAILocalInferenceResponse(String requestId, boolean success, String output, String error,
            String ownerInstanceId, String ownerRuntimeId, long elapsedNanos) {
        this(requestId, success, output, error, ownerInstanceId, ownerRuntimeId, elapsedNanos,
                success, success ? "COMPLETED" : "FAILED");
    }

    public static KAILocalInferenceResponse ok(KAILocalInferenceRequest request, String output,
            String ownerInstanceId, String ownerRuntimeId, long elapsedNanos) {
        return new KAILocalInferenceResponse(request.requestId(), true, output, "",
                ownerInstanceId, ownerRuntimeId, elapsedNanos, true, "COMPLETED");
    }

    public static KAILocalInferenceResponse partial(KAILocalInferenceRequest request, String output, String stopReason,
            String ownerInstanceId, String ownerRuntimeId, long elapsedNanos) {
        return new KAILocalInferenceResponse(request == null ? "" : request.requestId(), true, output, "",
                ownerInstanceId, ownerRuntimeId, elapsedNanos, false, stopReason);
    }

    public static KAILocalInferenceResponse error(KAILocalInferenceRequest request, String error,
            String ownerInstanceId, String ownerRuntimeId, long elapsedNanos) {
        return new KAILocalInferenceResponse(request == null ? "" : request.requestId(), false, "", error,
                ownerInstanceId, ownerRuntimeId, elapsedNanos, false, "FAILED");
    }
}
