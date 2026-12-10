package cl.mc3d.kai.capability;

import java.util.*;

/** Contract tests for the planner-visible KAI capability catalog. */
public final class KAICapabilityRegistrySelfTest {
    private KAICapabilityRegistrySelfTest() { }

    public static void main(String[] args) {
        KAICapabilityRegistry r = KAICapabilityRegistry.standard();
        if (r.all().size() < 15) throw new AssertionError("unexpectedly small capability catalog: " + r.all().size());
        if (r.all().size() != r.plannerVisible().size() + 4)
            throw new AssertionError("unexpected hidden capabilities: " +
                    (r.all().size() - r.plannerVisible().size()));
        for (String id : List.of("vision.product-embedding-marqo-b",
                "vision.product-sku-retrieval-marqo-b",
                "vision.product-sku-pipeline-marqo-b",
                "vision.scene-multiclass")) {
            KAICapability c = r.require(id);
            if (c.plannerVisible() || !"vision".equals(c.component()))
                throw new AssertionError("Uncertified Marqo leaked or changed owner: " + id);
        }

        Set<String> ids = new HashSet<>();
        for (KAICapability c : r.all()) {
            if (!ids.add(c.id())) throw new AssertionError("duplicate id: " + c.id());
            if (c.outputs().isEmpty()) throw new AssertionError("missing outputs: " + c.id());
        }

        require(r, "llm.generate");
        require(r, "mmproj.encode-image");
        require(r, "multimodal.analyze");
        require(r, "multimodal.analyze-video");
        require(r, "vehicle.read-plates-image");
        require(r, "vehicle.read-plates-video");
        require(r, "vehicle.verify-plates-image");
        require(r, "vehicle.verify-plates-video");
        require(r, "vehicle.reconcile-plates");
        require(r, "safety.assess-evidence");
        for (String name : List.of("vision.count-objects-image","vision.count-objects-video",
                "vision.review-object-count","vision.request-learning")) {
            if (!r.require(name).plannerVisible()) throw new AssertionError("count capability hidden: "+name);
        }
        if (!r.require("vision.count-objects-video").requirements().contains(KAICapabilityRequirement.VIDEO_DECODER))
            throw new AssertionError("object count video must require FFmpeg");
        if (!r.require("multimodal.analyze-video").accepts(KAIDataKind.VIDEO))
            throw new AssertionError("multimodal video input contract");
        if (!r.require("vehicle.read-plates-video").requirements().contains(KAICapabilityRequirement.VIDEO_DECODER))
            throw new AssertionError("plate video requires decoder");
        require(r, "ocr.recognize-image");
        require(r, "face.search-video");
        require(r, "vehicle.search-video");
        require(r, "vehicle.read-plate");
        require(r, "whisper.transcribe-audio");
        require(r, "kokoro.synthesize-speech");
        require(r, "rag.search");

        if (!r.require("face.search-video").accepts(KAIDataKind.VIDEO)) throw new AssertionError("face video contract");
        if (!r.require("whisper.transcribe-audio").accepts(KAIDataKind.AUDIO)) throw new AssertionError("whisper audio contract");
        if (!r.require("mmproj.encode-image").produces(KAIDataKind.EMBEDDING)) throw new AssertionError("mmproj output contract");
        if (r.accepting(KAIDataKind.IMAGE).isEmpty()) throw new AssertionError("image capability lookup empty");
        if (r.require("kokoro.synthesize-speech").parameters().stream().noneMatch(p -> "language".equals(p.name())))
            throw new AssertionError("kokoro language parameter missing");

        String json1 = r.plannerCatalogJson();
        String json2 = r.plannerCatalogJson();
        if (!json1.equals(json2)) throw new AssertionError("planner catalog is not deterministic");
        if (!json1.contains("\"face.search-video\"")) throw new AssertionError("planner catalog missing face.search-video");
        if (!json1.contains("\"requirements\"")) throw new AssertionError("planner catalog missing requirements");
        if (json1.contains("vision.product-") || json1.contains("vision.scene-multiclass"))
            throw new AssertionError("Uncertified Marqo must not appear in planner prompt");
        if (json1.contains("LoRA") || json1.contains("multi-gpu")) throw new AssertionError("pending capabilities leaked into planner catalog");

        try {
            r.require("invented.super-detector");
            throw new AssertionError("unknown capability accepted");
        } catch (IllegalArgumentException expected) {
            // expected: KAIManager uses this same strict lookup contract.
        }

        System.out.println("[KAI-CAPABILITY-REGISTRY-SELFTEST] PASS capabilities=" + r.all().size()
                + " components=" + r.components().size());
    }

    private static void require(KAICapabilityRegistry r, String id) {
        if (!r.contains(id)) throw new AssertionError("missing capability: " + id);
    }
}
