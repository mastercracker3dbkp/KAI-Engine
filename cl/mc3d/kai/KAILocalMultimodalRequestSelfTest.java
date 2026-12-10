package cl.mc3d.kai;

import java.util.ArrayList;
import java.util.List;

/** Certifies the v6.53.0 source-compatible multimodal local inference request contract. */
public final class KAILocalMultimodalRequestSelfTest {
    private KAILocalMultimodalRequestSelfTest() { }

    public static void main(String[] args) {
        long deadline = System.currentTimeMillis() + 120_000L;
        KAILocalInferenceRequest text = KAILocalInferenceRequest.text("model", "hello", true, deadline);
        require(!text.multimodal(), "text request must remain text-only");
        require(text.imagePaths().isEmpty(), "text image list must be empty");
        require(text.mmprojPath().isEmpty(), "text mmproj path must be empty");
        require(text.deadlineEpochMillis() == deadline, "text deadline must be preserved");

        ArrayList<String> source = new ArrayList<>(List.of("/worker/a.png", "/worker/b.png"));
        KAILocalInferenceRequest mm = KAILocalInferenceRequest.multimodal(
                "model", "compare <image> and <image>", false, "/models/mmproj.gguf", source, deadline);
        source.clear();
        require(mm.multimodal(), "multimodal request flag");
        require(mm.imagePaths().size() == 2, "ordered image references must be defensively copied");
        require("/worker/a.png".equals(mm.imagePaths().get(0)), "image order 0");
        require("/worker/b.png".equals(mm.imagePaths().get(1)), "image order 1");
        require(mm.deadlineEpochMillis() == deadline, "multimodal deadline must be preserved");

        boolean rejected = false;
        try { new KAILocalInferenceRequest("r", "model", "x", false, "", List.of("/worker/a.png")); }
        catch (IllegalArgumentException expected) { rejected = true; }
        require(rejected, "images without MMProj must be rejected");

        System.out.println("[KAI-LOCAL-MULTIMODAL-REQUEST-SELFTEST] PASS " + KAIVersion.VERSION
                + " protocol=KAI_LOCAL_TCP_V4 images=" + mm.imagePaths().size());
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
