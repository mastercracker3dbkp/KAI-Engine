package cl.mc3d.kai.llama;

import java.nio.file.Path;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * Inspect the actual GGUF metadata for a Qwen3.5 language model and mmproj.
 * No visual inference is attempted. Will reject mismatched model dimensions.
 *
 * Usage: java ... cl.mc3d.kai.llama.KAIQwen35VisionPreflightProbe
 *        Qwen3.5-9B-IQ4_XS.gguf Qwen3.5-9B-mmproj-F16.gguf
 */
public final class KAIQwen35VisionPreflightProbe {
    public static void main(String[] args) {
        if(args.length!=2) {
            System.err.println("Usage: KAIQwen35VisionPreflightProbe <model.gguf> <mmproj.gguf>");
            System.exit(2);
        }
        try(KAIGGUFModelData text=new KAIBasicGGUFLoader().load(Path.of(args[0]));
                KAIGGUFModelData mmproj=new KAIBasicGGUFLoader().load(Path.of(args[1]))) {
            Set<String> names=mmproj.tensors().stream().map(KAIGGUFTensor::name)
                    .collect(Collectors.toSet());
            var geometry=KAIQwen35VisionPreflight.inspect(text.metadata(),
                    mmproj.metadata(),names);
            System.out.println("QWEN35_MMPROJ_METADATA_MATCH="+geometry.metadataCompatible()
                    +" textEmbedding="+geometry.textEmbedding()
                    +" visionEmbedding="+geometry.visionEmbedding()
                    +" imageSize="+geometry.imageSize()
                    +" projection="+geometry.projection()
                    +" sampledPatchGrid="+geometry.visionTokensPerImage()
                    +" INFERENCE_CERTIFIED=false");
        } catch(Throwable ex) {
            System.err.println("QWEN35_MMPROJ_PREFLIGHT_FAIL " + ex);
            System.exit(2);
        }
    }
    private KAIQwen35VisionPreflightProbe() { }
}
