package cl.mc3d.kai.llama;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.Set;
import java.util.stream.Collectors;
import javax.imageio.ImageIO;

/**
 * Reads a real Qwen3.5 GGUF, matching mmproj and a real photograph.
 * Reports preprocessor input geometry and memory, NOT LLM inference.
 * Requires KAI's GGUF loader and Java 25 to run with actual GGUF files.
 */
public final class KAIQwen35ImagePatchProbe {
    public static void main(String[] args) {
        if (args.length != 3) {
            System.err.println("Usage: KAIQwen35ImagePatchProbe <qwen35.gguf> <mmproj.gguf> <photo.png|jpg>");
            System.exit(2);
        }
        try (KAIGGUFModelData text = new KAIBasicGGUFLoader().load(Path.of(args[0]));
                KAIGGUFModelData vision = new KAIBasicGGUFLoader().load(Path.of(args[1]))) {
            Set<String> tensors = vision.tensors().stream().map(KAIGGUFTensor::name)
                    .collect(Collectors.toSet());
            var geometry = KAIQwen35VisionPreflight.inspect(
                    text.metadata(), vision.metadata(), tensors);
            BufferedImage photo = ImageIO.read(Path.of(args[2]).toFile());
            if (photo == null)
                throw new IllegalArgumentException("QWEN35_IMAGE_UNREADABLE");
            var prep = KAIQwen35ImagePatchProcessor.prepare(photo, geometry,
                    KAIQwen35ImagePatchProcessor.Options.boundedDefault());
            int[] grid = prep.mropeGrid();
            System.out.println("QWEN35_IMAGE_PREPROCESS_OK "
                    + "source=" + photo.getWidth() + "x" + photo.getHeight()
                    + " resized=" + prep.resizedWidth() + "x" + prep.resizedHeight()
                    + " gridTHW=" + prep.gridT() + "," + prep.gridH() + "," + prep.gridW()
                    + " spatialMrope=" + grid[0] + "x" + grid[1]
                    + " rawPatches=" + prep.patchCount()
                    + " expectedVisualTokens=" + prep.mergedTokenCount()
                    + " elementsPerPatch=" + prep.patchValueCount()
                    + " INFERENCE_CERTIFIED=false");
            System.out.println("QWEN35_IMAGE_ENCODER_PENDING: patch inputs are ready,"
                    + " but no Qwen3.5 vision embeddings or LLM text were generated");
        } catch (Throwable error) {
            System.err.println("QWEN35_IMAGE_PREPROCESS_FAIL " + error);
            System.exit(2);
        }
    }
    private KAIQwen35ImagePatchProbe() { }
}
