package cl.mc3d.kai.llama;

import cl.mc3d.kai.llama.runtime.KAITextGenerationRuntime;
import java.util.Objects;

/**
 * Reuses the actual GGUF vocabulary and tokenizer of KAI's legacy inference
 * runtime. No Qwen-specific tokenizer is duplicated in the new graph path.
 * ModelOutput must still be bound to the SAME loaded GGUF and output head.
 */
public final class KAILlamaGraphTextCodec {
    private final KAILlamaVocab vocab;
    private final KAITokenizerEngine tokenizer;
    public KAILlamaGraphTextCodec(KAILlamaVocab vocab, KAITokenizerEngine tokenizer) {
        this.vocab = Objects.requireNonNull(vocab, "vocab");
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        if (!tokenizer.supports(vocab.type()))
            throw new UnsupportedOperationException("GRAPH_TOKENIZER_UNSUPPORTED " + vocab.type());
    }
    public int[] tokenize(String text, boolean addSpecial, boolean parseSpecial) {
        return tokenizer.tokenize(vocab, Objects.requireNonNull(text, "text"),
                addSpecial, parseSpecial);
    }
    public String detokenize(int[] ids, boolean removeSpecial, boolean unparseSpecial) {
        return tokenizer.detokenize(vocab, Objects.requireNonNull(ids, "ids").clone(),
                removeSpecial, unparseSpecial);
    }
    public KAITextGenerationRuntime.StopPolicy stopPolicy() {
        return vocab::isEog;
    }
    public int vocabularySize() { return vocab.size(); }
}
