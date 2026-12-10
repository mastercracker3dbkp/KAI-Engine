package cl.mc3d.kai.llama;

/** V6.54.15. Reusable MoE decode scratch, owned by the decoder workspace. */
final class KAIMoEWorkspace {
    private float[] logits = new float[0];
    private float[] gate = new float[0];
    private float[] up = new float[0];
    private float[] activation = new float[0];
    private float[] contribution = new float[0];
    void ensure(int experts, int ffn, int hidden) {
        if (experts <= 0 || ffn <= 0 || hidden <= 0)
            throw new IllegalArgumentException("Invalid MoE scratch dimensions");
        if (logits.length != experts) logits = new float[experts];
        if (gate.length != ffn) gate = new float[ffn];
        if (up.length != ffn) up = new float[ffn];
        if (activation.length != ffn) activation = new float[ffn];
        if (contribution.length != hidden) contribution = new float[hidden];
    }
    float[] logits() { return logits; }
    float[] gate() { return gate; }
    float[] up() { return up; }
    float[] activation() { return activation; }
    float[] contribution() { return contribution; }
}
