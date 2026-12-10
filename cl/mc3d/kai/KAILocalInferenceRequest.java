package cl.mc3d.kai;

import java.util.List;
import java.util.Objects;
import java.util.UUID;

/** One node-local inference request delegated to the JVM that owns a model. */
public record KAILocalInferenceRequest(
        String requestId,
        String modelId,
        String prompt,
        boolean fullResponse,
        String mmprojPath,
        List<String> imagePaths,
        long deadlineEpochMillis) {

    public KAILocalInferenceRequest {
        requestId = requestId == null || requestId.isBlank() ? UUID.randomUUID().toString() : requestId.trim();
        modelId = Objects.requireNonNull(modelId, "modelId").trim();
        prompt = Objects.requireNonNull(prompt, "prompt");
        mmprojPath = mmprojPath == null ? "" : mmprojPath.trim();
        imagePaths = imagePaths == null ? List.of()
                : imagePaths.stream().filter(Objects::nonNull).map(String::trim).filter(s -> !s.isEmpty()).toList();
        if (modelId.isEmpty()) throw new IllegalArgumentException("modelId is blank");
        if (!imagePaths.isEmpty() && mmprojPath.isEmpty()) {
            throw new IllegalArgumentException("multimodal local inference requires mmprojPath");
        }
    }

    /** Backward source-compatible text/control constructor. */
    public KAILocalInferenceRequest(String requestId, String modelId, String prompt, boolean fullResponse) {
        this(requestId, modelId, prompt, fullResponse, "", List.of(), 0L);
    }

    /** Backward source-compatible multimodal constructor without transaction deadline. */
    public KAILocalInferenceRequest(String requestId, String modelId, String prompt, boolean fullResponse,
            String mmprojPath, List<String> imagePaths) {
        this(requestId, modelId, prompt, fullResponse, mmprojPath, imagePaths, 0L);
    }

    public static KAILocalInferenceRequest text(String modelId, String prompt, boolean fullResponse) {
        return text(modelId, prompt, fullResponse, 0L);
    }

    public static KAILocalInferenceRequest text(String modelId, String prompt, boolean fullResponse, long deadlineEpochMillis) {
        return new KAILocalInferenceRequest(UUID.randomUUID().toString(), modelId, prompt, fullResponse, "", List.of(), deadlineEpochMillis);
    }

    public static KAILocalInferenceRequest multimodal(String modelId, String prompt, boolean fullResponse,
            String mmprojPath, List<String> imagePaths) {
        return multimodal(modelId, prompt, fullResponse, mmprojPath, imagePaths, 0L);
    }

    public static KAILocalInferenceRequest multimodal(String modelId, String prompt, boolean fullResponse,
            String mmprojPath, List<String> imagePaths, long deadlineEpochMillis) {
        return new KAILocalInferenceRequest(UUID.randomUUID().toString(), modelId, prompt, fullResponse,
                mmprojPath, imagePaths, deadlineEpochMillis);
    }

    public boolean multimodal() { return !imagePaths.isEmpty(); }
}
