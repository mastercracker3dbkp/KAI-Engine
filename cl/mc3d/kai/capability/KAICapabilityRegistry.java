package cl.mc3d.kai.capability;

import java.util.*;
import static cl.mc3d.kai.capability.KAIDataKind.*;
import static cl.mc3d.kai.capability.KAICapabilityRequirement.*;

/**
 * Canonical catalog of operations that the general model is allowed to ask for.
 *
 * V6.43.0 keeps this registry authoritative: it is the deterministic vocabulary
 * consumed by KAIPlanner and revalidated by KAIManager before execution.
 */
public final class KAICapabilityRegistry {
    private final Map<String, KAICapability> byId;
    private final Map<String, KAIComponentDescriptor> components;

    private KAICapabilityRegistry(Collection<KAICapability> source, Map<String, String> componentDescriptions) {
        LinkedHashMap<String, KAICapability> ids = new LinkedHashMap<>();
        LinkedHashMap<String, List<KAICapability>> grouped = new LinkedHashMap<>();
        for (KAICapability c : source) {
            KAICapability previous = ids.putIfAbsent(c.id(), c);
            if (previous != null) throw new IllegalArgumentException("duplicate capability id: " + c.id());
            grouped.computeIfAbsent(c.component(), k -> new ArrayList<>()).add(c);
        }
        this.byId = Collections.unmodifiableMap(ids);

        LinkedHashMap<String, KAIComponentDescriptor> cmp = new LinkedHashMap<>();
        grouped.forEach((id, caps) -> cmp.put(id, new KAIComponentDescriptor(
                id, componentDescriptions.getOrDefault(id, ""), caps)));
        this.components = Collections.unmodifiableMap(cmp);
    }

    public static KAICapabilityRegistry standard() {
        return Holder.STANDARD;
    }

    public List<KAICapability> all() {
        return List.copyOf(byId.values());
    }

    public List<KAICapability> plannerVisible() {
        return byId.values().stream().filter(KAICapability::plannerVisible).toList();
    }

    public List<KAIComponentDescriptor> components() {
        return List.copyOf(components.values());
    }

    public Optional<KAICapability> find(String id) {
        if (id == null) return Optional.empty();
        return Optional.ofNullable(byId.get(id.trim().toLowerCase(Locale.ROOT)));
    }

    public KAICapability require(String id) {
        return find(id).orElseThrow(() -> new IllegalArgumentException("Unknown KAI capability: " + id));
    }

    public boolean contains(String id) {
        return find(id).isPresent();
    }

    public List<KAICapability> accepting(KAIDataKind input) {
        if (input == null) return List.of();
        return byId.values().stream().filter(c -> c.plannerVisible() && c.accepts(input)).toList();
    }

    /** Deterministic JSON-ish catalog intended to be injected into the general model prompt. */
    public String plannerCatalogJson() {
        StringBuilder b = new StringBuilder(8192);
        b.append("{\"catalogVersion\":1,\"capabilities\":[");
        boolean first = true;
        for (KAICapability c : plannerVisible()) {
            if (!first) b.append(',');
            first = false;
            b.append('{');
            field(b, "id", c.id()).append(',');
            field(b, "component", c.component()).append(',');
            field(b, "operation", c.operation()).append(',');
            field(b, "description", c.description()).append(',');
            enumArray(b, "inputs", c.inputs()).append(',');
            enumArray(b, "outputs", c.outputs()).append(',');
            enumArray(b, "requirements", c.requirements()).append(',');
            b.append("\"parameters\":[");
            boolean firstParam = true;
            for (KAIParameterDescriptor p : c.parameters()) {
                if (!firstParam) b.append(',');
                firstParam = false;
                b.append('{');
                field(b, "name", p.name()).append(',');
                field(b, "type", p.type()).append(',');
                b.append("\"required\":").append(p.required()).append(',');
                field(b, "description", p.description());
                b.append('}');
            }
            b.append("]}");
        }
        return b.append("]}").toString();
    }

    private static StringBuilder field(StringBuilder b, String name, String value) {
        return b.append('"').append(escape(name)).append("\":\"").append(escape(value)).append('"');
    }

    private static StringBuilder enumArray(StringBuilder b, String name, Collection<? extends Enum<?>> values) {
        b.append('"').append(escape(name)).append("\":[");
        boolean first = true;
        ArrayList<String> names = new ArrayList<>();
        for (Enum<?> e : values) names.add(e.name());
        Collections.sort(names);
        for (String n : names) {
            if (!first) b.append(',');
            first = false;
            b.append('"').append(escape(n)).append('"');
        }
        return b.append(']');
    }

    private static String escape(String value) {
        StringBuilder out = new StringBuilder(value.length() + 16);
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            switch (ch) {
                case '\\' -> out.append("\\\\");
                case '"' -> out.append("\\\"");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (ch < 0x20) out.append(String.format("\\u%04x", (int) ch));
                    else out.append(ch);
                }
            }
        }
        return out.toString();
    }

    private static KAICapability cap(String id, String component, String operation, String description,
                                     Set<KAIDataKind> inputs, Set<KAIDataKind> outputs,
                                     Set<KAICapabilityRequirement> requirements,
                                     List<KAIParameterDescriptor> parameters) {
        return new KAICapability(id, component, operation, description, inputs, outputs, requirements, parameters, true);
    }

    private static KAIParameterDescriptor req(String name, String type, String description) {
        return KAIParameterDescriptor.required(name, type, description);
    }

    private static KAIParameterDescriptor opt(String name, String type, String description) {
        return KAIParameterDescriptor.optional(name, type, description);
    }

    private static final class Holder {
        private static final KAICapabilityRegistry STANDARD = build();

        private static KAICapabilityRegistry build() {
            ArrayList<KAICapability> c = new ArrayList<>();

            c.add(cap("llm.generate", "llm", "generate",
                    "Generate or transform text with the configured general LLM.",
                    Set.of(TEXT, TASK_HTML, OBSERVATIONS), Set.of(TEXT), Set.of(GENERAL_LLM_MODEL),
                    List.of(req("prompt", "text", "Instruction/prompt for the general model"),
                            opt("context", "text", "Additional validated context or observations"))));

            c.add(cap("mmproj.encode-image", "mmproj", "encode-image",
                    "Encode an image into visual embeddings for multimodal LLM context.",
                    Set.of(IMAGE), Set.of(EMBEDDING), Set.of(MMPROJ_MODEL),
                    List.of(req("image", "asset:image", "Validated task image asset"))));

            // V6.54.25: semantic VLM operations reuse KAI ITT/VTT services. Unlike
            // mmproj.encode-image, they deliver human-readable, timestamped evidence.
            c.add(cap("multimodal.analyze", "multimodal", "analyze-image",
                    "Answer a visual question about one validated image using matching GGUF + MMProj; output grounded visual observations, not embeddings.",
                    Set.of(IMAGE, TEXT), Set.of(TEXT, OBSERVATIONS), Set.of(GENERAL_LLM_MODEL, MMPROJ_MODEL),
                    List.of(req("image", "asset:image", "Validated still image"),
                            req("prompt", "text", "Specific question about visible scene and hazards"),
                            opt("maxTokens", "integer", "Bounded text tokens (32..512)"),
                            opt("maxSeconds", "integer", "Bounded generation seconds (5..120)"),
                            opt("modelProfileId", "string", "Optional VLM Model Profile in a workspace"),
                            opt("workspaceId", "string", "Workspace for Model Profile resolution"))));
            c.add(cap("multimodal.analyze-video", "multimodal", "analyze-video",
                    "Interpret a bounded sample of timestamped video frames with GGUF + MMProj; never claim unsampled frames were inspected.",
                    Set.of(VIDEO, TEXT), Set.of(TEXT, OBSERVATIONS), Set.of(GENERAL_LLM_MODEL, MMPROJ_MODEL, VIDEO_DECODER),
                    List.of(req("video", "asset:video", "Validated video"),
                            req("prompt", "text", "Scene/safety question for each sampled frame"),
                            opt("intervalMs", "integer", "Frame sampling interval, minimum 1000 ms"),
                            opt("maxFrames", "integer", "Maximum video frames, 1..12"),
                            opt("maxTokens", "integer", "Tokens per frame, 32..512"),
                            opt("maxSeconds", "integer", "Seconds per frame, 5..120"),
                            opt("modelProfileId", "string", "Optional VLM Model Profile"),
                            opt("workspaceId", "string", "Workspace for Model Profile resolution"))));

            c.add(cap("ocr.recognize-image", "ocr", "recognize-image",
                    "Recognize text regions/content from an image.",
                    Set.of(IMAGE), Set.of(TEXT, OBSERVATIONS), Set.of(OCR_MODEL),
                    List.of(req("image", "asset:image", "Validated image asset"),
                            opt("profile", "string", "OCR profile when a specialized profile is desired"))));

            c.add(cap("face.embed-image", "face", "embed-image",
                    "Create a face embedding/probe from a reference image.",
                    Set.of(IMAGE), Set.of(EMBEDDING), Set.of(FACE_EMBEDDING_MODEL, FACE_DETECTOR),
                    List.of(req("image", "asset:image", "Reference image containing a face"))));
            c.add(cap("face.compare-images", "face", "compare-images",
                    "Compare a reference face against a candidate image.",
                    Set.of(IMAGE, EMBEDDING), Set.of(SEARCH_RESULTS), Set.of(FACE_EMBEDDING_MODEL, FACE_DETECTOR),
                    List.of(req("reference", "asset:image|step:embedding", "Reference face image or previous face embedding"),
                            req("candidate", "asset:image", "Candidate image"))));
            c.add(cap("face.search-image", "face", "search-image",
                    "Search a reference face/probe among all detected faces in an image.",
                    Set.of(IMAGE, EMBEDDING), Set.of(SEARCH_RESULTS, DETECTIONS), Set.of(FACE_EMBEDDING_MODEL, FACE_DETECTOR),
                    List.of(req("reference", "asset:image|step:embedding", "Reference face or embedding"),
                            req("image", "asset:image", "Target image"))));
            c.add(cap("face.search-video", "face", "search-video",
                    "Search a reference face/probe through video frames with temporal evidence.",
                    Set.of(IMAGE, EMBEDDING, VIDEO), Set.of(SEARCH_RESULTS, OBSERVATIONS),
                    Set.of(FACE_EMBEDDING_MODEL, FACE_DETECTOR, VIDEO_DECODER),
                    List.of(req("reference", "asset:image|step:embedding", "Reference face or embedding"),
                            req("video", "asset:video", "Target video"),
                            opt("intervalMs", "integer", "Frame sampling interval"))));

            c.add(cap("vehicle.detect-image", "vehicle", "detect-image",
                    "Detect vehicles and bounding boxes in an image.",
                    Set.of(IMAGE), Set.of(DETECTIONS), Set.of(VEHICLE_DETECTOR_MODEL),
                    List.of(req("image", "asset:image", "Image to analyze"))));
            c.add(cap("vehicle.reid-embed-image", "vehicle", "reid-embed-image",
                    "Create a vehicle Re-ID embedding from an image/crop.",
                    Set.of(IMAGE), Set.of(EMBEDDING), Set.of(VEHICLE_REID_MODEL),
                    List.of(req("image", "asset:image", "Vehicle reference image or crop"))));
            c.add(cap("vehicle.search-image", "vehicle", "search-image",
                    "Search a reference vehicle in a target image using detector + Re-ID.",
                    Set.of(IMAGE, EMBEDDING), Set.of(SEARCH_RESULTS, DETECTIONS),
                    Set.of(VEHICLE_DETECTOR_MODEL, VEHICLE_REID_MODEL),
                    List.of(req("reference", "asset:image|step:embedding", "Reference vehicle or embedding"),
                            req("image", "asset:image", "Target image"))));
            c.add(cap("vehicle.search-video", "vehicle", "search-video",
                    "Search/track a reference vehicle through video frames using Re-ID evidence.",
                    Set.of(IMAGE, EMBEDDING, VIDEO), Set.of(SEARCH_RESULTS, OBSERVATIONS),
                    Set.of(VEHICLE_DETECTOR_MODEL, VEHICLE_REID_MODEL, VIDEO_DECODER),
                    List.of(req("reference", "asset:image|step:embedding", "Reference vehicle or embedding"),
                            req("video", "asset:video", "Target video"),
                            opt("from", "timestamp", "Optional start time"),
                            opt("to", "timestamp", "Optional end time"))));
            c.add(cap("vehicle.read-plate", "vehicle", "read-plate",
                    "Recognize license-plate text associated with detected vehicle evidence.",
                    Set.of(IMAGE, DETECTIONS), Set.of(TEXT, OBSERVATIONS),
                    Set.of(VEHICLE_DETECTOR_MODEL, OCR_MODEL),
                    List.of(req("image", "asset:image", "Scene or vehicle crop"),
                            opt("detections", "step:detections", "Existing vehicle detections when available"))));

            c.add(cap("vehicle.read-plates-image", "vehicle", "read-plates-image",
                    "Detect vehicles in a full scene and read visible plate pixels. Return only observed plates with confidence and bounding boxes.",
                    Set.of(IMAGE), Set.of(TEXT, OBSERVATIONS, DETECTIONS),
                    Set.of(VEHICLE_DETECTOR_MODEL),
                    List.of(req("image", "asset:image", "Scene photograph; not necessarily cropped to a vehicle"),
                            opt("vehicleDetectorProfileId", "string", "Configured detector profile"),
                            opt("ocrModelProfileId", "string", "Configured OCR profile"),
                            opt("workspaceId", "string", "Workspace for profiles"))));
            c.add(cap("vehicle.read-plates-video", "vehicle", "read-plates-video",
                    "Sample time-stamped video frames, detect vehicles and OCR visible plates; return evidence with timestamps, not inferred identities.",
                    Set.of(VIDEO), Set.of(TEXT, OBSERVATIONS, DETECTIONS),
                    Set.of(VEHICLE_DETECTOR_MODEL, VIDEO_DECODER),
                    List.of(req("video", "asset:video", "Validated video"),
                            opt("intervalMs", "integer", "Sampling interval, minimum 1000 ms"),
                            opt("maxFrames", "integer", "At most 48 decoded frames"),
                            opt("vehicleDetectorProfileId", "string", "Configured detector profile"),
                            opt("ocrModelProfileId", "string", "Configured OCR profile"),
                            opt("workspaceId", "string", "Workspace for profiles"))));
            // V6.54.26: plate evidence verification and arbitration are separate,
            // optional, planner-selected steps. No fixed ANPR->OCR->VLM pipeline.
            c.add(cap("vehicle.verify-plates-image", "vehicle", "verify-plates-image",
                    "Re-read bounded ANPR plate crops from the validated ORIGINAL image with OCR; optionally ask VLM to visually verify OCR candidates. Produces independent evidence, never a fabricated registration.",
                    Set.of(IMAGE, OBSERVATIONS), Set.of(OBSERVATIONS, TEXT),
                    Set.of(VEHICLE_DETECTOR_MODEL),
                    List.of(req("image", "asset:image", "Same original validated image used by the ANPR step"),
                            req("readings", "step:observations", "Prior vehicle.read-plates-image result"),
                            opt("useVlm", "boolean", "Also verify plate crops with GGUF + MMProj if available"),
                            opt("maxCrops", "integer", "At most 4 bounded plate crops"))));
            c.add(cap("vehicle.verify-plates-video", "vehicle", "verify-plates-video",
                    "Re-read bounded ANPR plate crops from the original video at known timestamps; OCR and optional visual verification, no cross-frame identity inference.",
                    Set.of(VIDEO, OBSERVATIONS), Set.of(OBSERVATIONS, TEXT),
                    Set.of(VIDEO_DECODER, VEHICLE_DETECTOR_MODEL),
                    List.of(req("video", "asset:video", "Same original validated video used by ANPR"),
                            req("readings", "step:observations", "Prior vehicle.read-plates-video result"),
                            opt("useVlm", "boolean", "Also verify selected crops using the visual model"),
                            opt("maxCrops", "integer", "At most 4 bounded crops"))));
            c.add(cap("vehicle.reconcile-plates", "vehicle", "reconcile-plates",
                    "Compare up to eight completed ANPR/OCR/crop-VLM evidence results. Preserve exact readings per vehicle and video timestamp; general LLM may rank up to two observed candidates, never invent strings. Return ambiguity and review flag.",
                    Set.of(OBSERVATIONS, TEXT), Set.of(JSON, OBSERVATIONS, TEXT),
                    Set.of(GENERAL_LLM_MODEL),
                    List.of(opt("evidence1", "step:observations", "Completed ANPR or verification result"),
                            opt("evidence2", "step:observations", "Additional completed result"),
                            opt("evidence3", "step:observations", "Additional completed result"),
                            opt("evidence4", "step:observations", "Additional completed result"),
                            opt("evidence5", "step:observations", "Additional completed result"),
                            opt("evidence6", "step:observations", "Additional completed result"),
                            opt("evidence7", "step:observations", "Additional completed result"),
                            opt("evidence8", "step:observations", "Additional completed result"))));

            c.add(cap("safety.assess-evidence", "safety", "assess-evidence",
                    "Consolidate completed visual/vehicle/OCR step results into a structured safety assessment. Use only cited evidence; never fabricate plates. Include limits of video sampling.",
                    Set.of(OBSERVATIONS, TEXT, DETECTIONS), Set.of(JSON, OBSERVATIONS, TEXT),
                    Set.of(GENERAL_LLM_MODEL),
                    List.of(req("question", "text", "User's safety question and desired decision"),
                            opt("criteria", "text", "Specific red/amber/green risk criteria when supplied"),
                            opt("evidence1", "step:observations", "First completed observation step"),
                            opt("evidence2", "step:observations", "Second completed observation step"),
                            opt("evidence3", "step:observations", "Third completed observation step"),
                            opt("evidence4", "step:observations", "Fourth completed observation step"),
                            opt("evidence5", "step:observations", "Fifth completed observation step"),
                            opt("evidence6", "step:observations", "Sixth completed observation step"),
                            opt("evidence7", "step:observations", "Seventh completed observation step"),
                            opt("evidence8", "step:observations", "Eighth completed observation step"))));

            c.add(cap("whisper.transcribe-audio", "whisper", "transcribe-audio",
                    "Transcribe speech from an audio asset, optionally producing subtitle cues.",
                    Set.of(AUDIO), Set.of(TRANSCRIPT, TEXT), Set.of(WHISPER_MODEL),
                    List.of(req("audio", "asset:audio", "Audio asset"),
                            opt("subtitles", "boolean", "Request timestamped subtitle cues"))));

            c.add(cap("kokoro.synthesize-speech", "kokoro", "synthesize-speech",
                    "Synthesize speech audio from text using Kokoro and a configured voice pack.",
                    Set.of(TEXT), Set.of(SPEECH_AUDIO), Set.of(KOKORO_MODEL, KOKORO_VOICE),
                    List.of(req("text", "text", "Text to synthesize"),
                            opt("voice", "path", "Voice pack; manager may use configured default"),
                            opt("speed", "number", "Speech speed multiplier"),
                            opt("language", "string", "Optional BCP-47 pronunciation language; response.html lang is authoritative when present"))));

            c.add(cap("rag.search", "rag", "search",
                    "Search a configured Lucene RAG knowledge base and return relevant chunks.",
                    Set.of(TEXT), Set.of(SEARCH_RESULTS, TEXT), Set.of(RAG_INDEX),
                    List.of(req("query", "text", "Knowledge query"),
                            opt("knowledgeBase", "string", "Knowledge-base identifier"),
                            opt("topK", "integer", "Maximum number of chunks"))));

            // Object count operations reuse shared YOLO/YOLOX detector + FFmpeg.
            // They do not unlock the uncertified standalone Marqo/scene pipelines.
            c.add(cap("vision.count-objects-image", "vision", "count-objects-image",
                    "Count visually detected objects of a requested class in a PHOTO. Resolve class IDs only against the configured checkpoint class map. Can request bounded, opt-in independent Marqo scene evidence, never assume a match.",
                    Set.of(IMAGE,TEXT), Set.of(JSON,DETECTIONS,OBSERVATIONS,TEXT),Set.of(VEHICLE_DETECTOR_MODEL),
                    List.of(req("image","asset:image","Validated photograph"),
                            req("object","string","Object category e.g. naranja, orange, persona"),
                            opt("confidence","number","YOLO detector threshold 0.05..0.99"),
                            opt("verifyWithMarqo","boolean","Optional installed and certified scene-agent review"),
                            opt("modelProfileId","string","Detector model profile in configured workspace"),
                            opt("workspaceId","string","Workspace for model profile"))));
            c.add(cap("vision.count-objects-video", "vision", "count-objects-video",
                    "Detect requested objects in sampled VIDEO frames with YOLO/YOLOX, associate tracks and report both maximum simultaneous visible and estimated unique objects. Re-entry/occlusions may cause count errors. Optional bounded Marqo review only if installed and explicitly enabled.",
                    Set.of(VIDEO,TEXT),Set.of(JSON,DETECTIONS,OBSERVATIONS,TEXT),
                    Set.of(VEHICLE_DETECTOR_MODEL,VIDEO_DECODER),
                    List.of(req("video","asset:video","Validated video asset"),
                            req("object","string","Category of objects to count"),
                            opt("confidence","number","YOLO threshold 0.05..0.99"),
                            opt("intervalMs","integer","Sampling interval 100..60000ms, default 500"),
                            opt("maxFrames","integer","Bounded frames 1..180, default 96"),
                            opt("maxGapMs","integer","Tracking association gap 100..60000ms"),
                            opt("verifyWithMarqo","boolean","Optional bounded Marqo review for ambiguous frames"),
                            opt("modelProfileId","string","Detector model profile"),
                            opt("workspaceId","string","Workspace for model profile"))));
            c.add(cap("vision.review-object-count", "vision", "review-object-count",
                    "Review a previously completed object count, preserving immutable numerical detector evidence. Propose re-sampling or verification only when uncertain; an LLM cannot invent a new number.",
                    Set.of(OBSERVATIONS,JSON,TEXT),Set.of(JSON,OBSERVATIONS,TEXT),Set.of(GENERAL_LLM_MODEL),
                    List.of(req("count","step:observations","Completed vision.count-objects-image/video step"),
                            opt("question","text","User question for the review"))));
            c.add(cap("vision.request-learning", "vision", "request-learning",
                    "Create an auditable learning/annotation request from a validated uncertain object count. Do not auto-train, sync unapproved examples or promote an ONNX model: requires separate human-approved Vision retention gates.",
                    Set.of(OBSERVATIONS,JSON),Set.of(JSON,OBSERVATIONS,TEXT),Set.of(),
                    List.of(req("count","step:observations","Completed count and detected uncertainty"),
                            opt("reason","text","Specific validation problem or missing class"))));

            // KAI owns Marqo capabilities. They are installed descriptors, NOT planner-visible
            // or executable until original-checkpoint CPU/GPU certification is completed.
            // No functional capability is published in Falcon CSF.
            c.add(new KAICapability("vision.product-embedding-marqo-b", "vision", "embed-product-image",
                    "Marqo Ecommerce B product image embeddings; awaiting official certification",
                    Set.of(IMAGE), Set.of(EMBEDDING), Set.of(),
                    List.of(req("image", "asset:image", "Validated server-side product image")), false));
            c.add(new KAICapability("vision.product-sku-retrieval-marqo-b", "vision", "retrieve-product-sku",
                    "Marqo B catalog SKU retrieval; awaiting model and end-to-end certification",
                    Set.of(EMBEDDING), Set.of(SEARCH_RESULTS), Set.of(),
                    List.of(req("embedding", "step:embedding", "Embedding generated by KAI"),
                            opt("topK", "integer", "Maximum candidate count")), false));
            c.add(new KAICapability("vision.product-sku-pipeline-marqo-b", "vision", "analyze-product-image",
                    "KAI-Vision YOLOX + Marqo + OCR server pipeline; not authorized for production",
                    Set.of(IMAGE), Set.of(DETECTIONS, OBSERVATIONS, SEARCH_RESULTS), Set.of(),
                    List.of(req("image", "asset:image", "Validated server-side product image")), false));

            // KAI server-owned scene coordinator. Installed for explicit agent/task
            // dispatch only; NEVER advertised to the general planner or CSF while
            // YOLOX/Marqo real-checkpoint certification is pending.
            c.add(new KAICapability("vision.scene-multiclass", "vision", "analyze-mixed-scene",
                    "KAI-owned multi-model scene analysis; explicitly installed agent required",
                    Set.of(IMAGE), Set.of(DETECTIONS, OBSERVATIONS, SEARCH_RESULTS), Set.of(),
                    List.of(req("image", "asset:image", "Image within the KAI task home")), false));

            Map<String, String> descriptions = Map.ofEntries(
                    Map.entry("llm", "General textual LLM execution"),
                    Map.entry("mmproj", "Multimodal image encoding/projector"),
                    Map.entry("multimodal", "Semantically grounded image and timestamped video analysis"),
                    Map.entry("safety", "Evidence-based safety assessment and risk classification"),
                    Map.entry("ocr", "Optical character recognition"),
                    Map.entry("face", "Face detection/embedding/search"),
                    Map.entry("vehicle", "Vehicle detection, Re-ID, search and ANPR"),
                    Map.entry("whisper", "Speech-to-text transcription"),
                    Map.entry("kokoro", "Text-to-speech synthesis"),
                    Map.entry("rag", "Lucene-backed retrieval augmented context"),
                    Map.entry("vision", "KAI-Vision product identification (Marqo not certified)"));
            return new KAICapabilityRegistry(c, descriptions);
        }
    }
}
