package cl.mc3d.kai;

import java.util.Map;
import java.util.TreeMap;

/** Generic response from the JVM that owns one node-local heavy resource. */
public record KAILocalResourceResponse(
        String requestId,
        boolean success,
        Map<String,String> metadata,
        byte[] payload,
        String error,
        String ownerInstanceId,
        String ownerRuntimeId,
        long elapsedNanos) {

    public KAILocalResourceResponse {
        requestId = requestId == null ? "" : requestId;
        TreeMap<String,String> normalized = new TreeMap<>();
        if (metadata != null) metadata.forEach((k,v) -> { if (k != null && !k.isBlank() && v != null) normalized.put(k.trim(), v); });
        metadata = Map.copyOf(normalized);
        payload = payload == null ? new byte[0] : payload.clone();
        error = error == null ? "" : error;
        ownerInstanceId = ownerInstanceId == null ? "" : ownerInstanceId;
        ownerRuntimeId = ownerRuntimeId == null ? "" : ownerRuntimeId;
        if (elapsedNanos < 0) elapsedNanos = 0;
    }

    @Override public byte[] payload() { return payload.clone(); }

    public static KAILocalResourceResponse ok(KAILocalResourceRequest request, Map<String,String> metadata,
            byte[] payload, String ownerInstance, String ownerRuntime, long elapsedNanos) {
        return new KAILocalResourceResponse(request.requestId(), true, metadata, payload, "",
                ownerInstance, ownerRuntime, elapsedNanos);
    }

    public static KAILocalResourceResponse error(KAILocalResourceRequest request, String error,
            String ownerInstance, String ownerRuntime, long elapsedNanos) {
        return new KAILocalResourceResponse(request.requestId(), false, Map.of(), new byte[0], error,
                ownerInstance, ownerRuntime, elapsedNanos);
    }
}
