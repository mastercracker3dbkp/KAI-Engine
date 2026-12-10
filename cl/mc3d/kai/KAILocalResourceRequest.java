package cl.mc3d.kai;

import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;
import java.util.UUID;

/** Generic node-local operation for a heavy KAI resource (vision/audio/OCR/etc.). */
public record KAILocalResourceRequest(
        String requestId,
        String resourceId,
        String operation,
        Map<String,String> metadata,
        byte[] payload) {

    public KAILocalResourceRequest {
        requestId = requestId == null || requestId.isBlank() ? UUID.randomUUID().toString() : requestId.trim();
        resourceId = Objects.requireNonNull(resourceId, "resourceId").trim();
        operation = Objects.requireNonNull(operation, "operation").trim();
        if (resourceId.isEmpty()) throw new IllegalArgumentException("resourceId is blank");
        if (operation.isEmpty()) throw new IllegalArgumentException("operation is blank");
        TreeMap<String,String> normalized = new TreeMap<>();
        if (metadata != null) metadata.forEach((k,v) -> {
            if (k != null && !k.isBlank() && v != null) normalized.put(k.trim(), v);
        });
        metadata = Map.copyOf(normalized);
        payload = payload == null ? new byte[0] : payload.clone();
    }

    @Override public byte[] payload() { return payload.clone(); }

    public String meta(String key, String defaultValue) {
        String value = metadata.get(key);
        return value == null ? defaultValue : value;
    }

    public static KAILocalResourceRequest of(String resourceId, String operation, Map<String,String> metadata, byte[] payload) {
        return new KAILocalResourceRequest(UUID.randomUUID().toString(), resourceId, operation, metadata, payload);
    }
}
