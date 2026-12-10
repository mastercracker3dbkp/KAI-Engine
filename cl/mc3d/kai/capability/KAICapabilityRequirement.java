package cl.mc3d.kai.capability;

/** Runtime/configuration prerequisites that KAIManager must verify before dispatch. */
public enum KAICapabilityRequirement {
    GENERAL_LLM_MODEL,
    MMPROJ_MODEL,
    OCR_MODEL,
    FACE_EMBEDDING_MODEL,
    FACE_DETECTOR,
    VEHICLE_DETECTOR_MODEL,
    VEHICLE_REID_MODEL,
    WHISPER_MODEL,
    KOKORO_MODEL,
    KOKORO_VOICE,
    RAG_INDEX,
    VIDEO_DECODER
}
