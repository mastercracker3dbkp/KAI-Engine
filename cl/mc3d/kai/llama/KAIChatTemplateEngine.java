package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.Objects;

/**
 * V6.32.0 - Aplicacion minima y determinista del chat template GGUF.
 *
 * No intenta implementar Jinja de forma general. Lee tokenizer.chat_template
 * del GGUF y reconoce las familias necesarias para la demo real. Para el
 * modelo objetivo DeepSeek-R1-Distill-Qwen-7B reproduce el turno user y el
 * generation prompt definidos por el template oficial guardado en GGUF.
 *
 * El BOS no se inserta en formattedPrompt porque KAITokenizerEngine lo agrega
 * mediante addSpecial=true. Esto evita duplicar <｜begin▁of▁sentence｜>.
 */
public final class KAIChatTemplateEngine {

    public record AppliedPrompt(
            String rawPrompt,
            String formattedPrompt,
            boolean templatePresent,
            boolean templateApplied,
            boolean addGenerationPrompt,
            String templateKind,
            String templatePreview) {
    }

    private KAIChatTemplateEngine() {
    }

    public static AppliedPrompt formatUserPrompt(
            KAILlamaModel model,
            String userPrompt,
            boolean addGenerationPrompt) {

        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(userPrompt, "userPrompt");

        String template = model.metadataString("tokenizer.chat_template");
        String tokenizerPre = model.metadataString("tokenizer.ggml.pre");
        return formatUserPrompt(template, tokenizerPre, userPrompt, addGenerationPrompt);
    }

    /** Public deterministic formatter used by the certification probe. */
    public static AppliedPrompt formatUserPrompt(
            String template,
            String tokenizerPre,
            String userPrompt,
            boolean addGenerationPrompt) {

        Objects.requireNonNull(userPrompt, "userPrompt");
        boolean present = template != null && !template.isBlank();

        if (!present) {
            if (tokenizerPre != null
                    && "deepseek-r1-qwen".equalsIgnoreCase(tokenizerPre.trim())) {
                String formatted = "<｜User｜>" + userPrompt
                        + (addGenerationPrompt ? "<｜Assistant｜><think>\n" : "");
                return new AppliedPrompt(
                        userPrompt, formatted, false, true, addGenerationPrompt,
                        "DEEPSEEK_R1_QWEN_FALLBACK", "");
            }
            return new AppliedPrompt(
                    userPrompt,
                    userPrompt,
                    false,
                    false,
                    addGenerationPrompt,
                    "NONE",
                    "");
        }

        // DeepSeek-R1 distilled Qwen template:
        // bos + <｜User｜>{content} + <｜Assistant｜><think>\n
        // (older revisions may omit <think>; we infer from the GGUF template).
        if (template.contains("<｜User｜>")
                && template.contains("<｜Assistant｜>")) {

            StringBuilder formatted = new StringBuilder();
            formatted.append("<｜User｜>").append(userPrompt);

            if (addGenerationPrompt) {
                formatted.append("<｜Assistant｜>");
                if (template.contains("<｜Assistant｜><think>\\n")
                        || template.contains("<｜Assistant｜><think>\n")
                        || template.contains("'<｜Assistant｜><think>")) {
                    formatted.append("<think>\n");
                }
            }

            return new AppliedPrompt(
                    userPrompt,
                    formatted.toString(),
                    true,
                    true,
                    addGenerationPrompt,
                    "DEEPSEEK_R1_QWEN",
                    preview(template));
        }

        // Qwen/ChatML fallback, still driven by literals actually present
        // in tokenizer.chat_template.
        if (template.contains("<|im_start|>")
                && template.contains("<|im_end|>")) {
            String formatted = "<|im_start|>user\n"
                    + userPrompt
                    + "<|im_end|>\n"
                    + (addGenerationPrompt
                    ? "<|im_start|>assistant\n"
                    : "");
            return new AppliedPrompt(
                    userPrompt,
                    formatted,
                    true,
                    true,
                    addGenerationPrompt,
                    "QWEN_CHATML",
                    preview(template));
        }

        // Unknown Jinja family: preserve correctness by not inventing a
        // template. The console will report PRESENT_UNSUPPORTED.
        return new AppliedPrompt(
                userPrompt,
                userPrompt,
                true,
                false,
                addGenerationPrompt,
                "PRESENT_UNSUPPORTED",
                preview(template));
    }

    private static String preview(String template) {
        String oneLine = template
                .replace('\r', ' ')
                .replace('\n', ' ')
                .replaceAll("\\s+", " ")
                .trim();
        return oneLine.length() <= 180
                ? oneLine
                : oneLine.substring(0, 180) + "...";
    }
}
