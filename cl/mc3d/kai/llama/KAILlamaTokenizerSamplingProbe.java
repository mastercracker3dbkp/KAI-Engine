package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** V6.32.0 - certificación tokenizer/detokenizer + sampling core. */
public final class KAILlamaTokenizerSamplingProbe {

    public record Result(
            boolean certified,
            boolean spmCertified,
            boolean bpeCertified,
            boolean specialParsingCertified,
            boolean greedyCertified,
            boolean temperatureCertified,
            boolean topKTopPDistCertified,
            boolean repeatPenaltyCertified,
            boolean resetDeterministic,
            int[] spmTokens,
            int[] bpeTokens,
            int greedyToken,
            int sampledToken,
            int repeatPenaltyToken,
            String spmRoundTrip,
            String bpeRoundTrip,
            String detail) { }

    public Result certify() {
        KAIBasicTokenizerEngine tokenizer = new KAIBasicTokenizerEngine();
        KAIBasicSamplingEngine sampling = new KAIBasicSamplingEngine();

        try (KAIGGUFModelData spmData = spmModel();
             KAIGGUFModelData bpeData = bpeModel()) {

            KAILlamaVocab spm = tokenizer.createVocab(spmData);
            int[] spmTokens = tokenizer.tokenize(spm, "Hello world!", true, false);
            int[] expectedSpm = {1, 4, 5, 6, 2};
            String spmText = tokenizer.detokenize(spm, spmTokens, true, false);
            boolean spmOk = Arrays.equals(spmTokens, expectedSpm) && "Hello world!".equals(spmText);

            int[] parsedSpecial = tokenizer.tokenize(spm, "<s>Hello", false, true);
            boolean specialOk = Arrays.equals(parsedSpecial, new int[] {1, 4});

            KAILlamaVocab bpe = tokenizer.createVocab(bpeData);
            int[] bpeTokens = tokenizer.tokenize(bpe, "Hello world!", false, false);
            int[] expectedBpe = {3, 4, 5};
            String bpeText = tokenizer.detokenize(bpe, bpeTokens, true, false);
            String bpeStreamingPiece = tokenizer.tokenToPiece(bpe, 4);
            boolean bpeOk = Arrays.equals(bpeTokens, expectedBpe)
                    && "Hello world!".equals(bpeText)
                    && " world".equals(bpeStreamingPiece);

            float[] logits = {0.1f, 1.2f, 0.4f, 3.5f, 2.9f, -0.7f};
            KAILlamaSampler greedy = sampler(1, KAILlamaSamplerType.GREEDY, "greedy", null);
            int greedyToken = sampling.sample(greedy, logits);
            boolean greedyOk = greedyToken == 3;

            KAILlamaSampler tempZero = sampler(2, KAILlamaSamplerType.TEMPERATURE, "temp0", new KAITemperatureSamplerState(0.0f));
            int tempToken = sampling.sample(tempZero, logits);
            boolean tempOk = tempToken == 3;

            KAILlamaSampler chain = sampler(10, KAILlamaSamplerType.CHAIN, "chain", null);
            chain.add(sampler(11, KAILlamaSamplerType.TOP_K, "top-k", new KAITopKSamplerState(4)));
            chain.add(sampler(12, KAILlamaSamplerType.TOP_P, "top-p", new KAITopPSamplerState(0.90f, 1)));
            chain.add(sampler(13, KAILlamaSamplerType.TEMPERATURE, "temperature", new KAITemperatureSamplerState(0.8f)));
            chain.add(sampler(14, KAILlamaSamplerType.DIST, "dist", new KAIDistSamplerState(12345)));
            int sampled = sampling.sample(chain, logits);
            chain.reset();
            int sampledAfterReset = sampling.sample(chain, logits);
            boolean distOk = sampled >= 0 && sampled < logits.length;
            boolean deterministicReset = sampled == sampledAfterReset;

            KAILlamaSampler penalties = sampler(20, KAILlamaSamplerType.PENALTIES, "repeat", new KAIPenaltiesSamplerState(16, 2.0f));
            penalties.accept(3);
            KAILlamaSampler penaltyChain = sampler(21, KAILlamaSamplerType.CHAIN, "penalty-chain", null);
            penaltyChain.add(penalties);
            penaltyChain.add(sampler(22, KAILlamaSamplerType.GREEDY, "greedy", null));
            int repeatToken = sampling.sample(penaltyChain, new float[] {0.0f, 0.2f, 0.3f, 5.0f, 4.8f});
            boolean repeatOk = repeatToken == 4;

            boolean certified = spmOk && bpeOk && specialOk && greedyOk && tempOk
                    && distOk && deterministicReset && repeatOk;

            return new Result(
                    certified, spmOk, bpeOk, specialOk, greedyOk, tempOk,
                    distOk, repeatOk, deterministicReset,
                    spmTokens, bpeTokens, greedyToken, sampled, repeatToken,
                    spmText, bpeText,
                    certified ? "SPM+BPE tokenizer/detokenizer and llama-style sampling core certified"
                              : "Tokenizer/sampling certification mismatch");
        }
    }

    private static KAILlamaSampler sampler(long id, KAILlamaSamplerType type, String name, Object state) {
        return new KAILlamaSampler(id, type, name, state);
    }

    private static KAIGGUFModelData spmModel() {
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("tokenizer.ggml.model", "llama");
        meta.put("tokenizer.ggml.tokens", new Object[] {"<unk>", "<s>", "</s>", "<pad>", "▁Hello", "▁world", "!"});
        meta.put("tokenizer.ggml.scores", new Object[] {0f, 0f, 0f, 0f, 10f, 10f, 5f});
        meta.put("tokenizer.ggml.token_type", new Object[] {2, 3, 3, 3, 1, 1, 1});
        meta.put("tokenizer.ggml.bos_token_id", 1);
        meta.put("tokenizer.ggml.eos_token_id", 2);
        meta.put("tokenizer.ggml.unknown_token_id", 0);
        meta.put("tokenizer.ggml.padding_token_id", 3);
        meta.put("tokenizer.ggml.add_bos_token", true);
        meta.put("tokenizer.ggml.add_eos_token", true);
        return model(meta, "spm-probe");
    }

    private static KAIGGUFModelData bpeModel() {
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("tokenizer.ggml.model", "gpt2");
        meta.put("tokenizer.ggml.tokens", new Object[] {"<unk>", "<s>", "</s>", "Hello", "Ġworld", "!"});
        meta.put("tokenizer.ggml.scores", new Object[] {0f, 0f, 0f, 0f, 0f, 0f});
        meta.put("tokenizer.ggml.token_type", new Object[] {2, 3, 3, 1, 1, 1});
        meta.put("tokenizer.ggml.merges", new Object[] {
                "H e", "He l", "Hel l", "Hell o",
                "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"
        });
        meta.put("tokenizer.ggml.bos_token_id", 1);
        meta.put("tokenizer.ggml.eos_token_id", 2);
        meta.put("tokenizer.ggml.unknown_token_id", 0);
        meta.put("tokenizer.ggml.add_bos_token", false);
        meta.put("tokenizer.ggml.add_eos_token", false);
        return model(meta, "bpe-probe");
    }

    private static KAIGGUFModelData model(Map<String, Object> metadata, String name) {
        return new KAIGGUFModelData(
                Path.of(name + ".gguf"),
                KAILlamaLoadMode.RAM,
                3,
                0,
                32,
                "llama",
                name,
                0,
                0,
                0,
                1,
                metadata,
                List.of(),
                ByteBuffer.allocate(1));
    }
}
