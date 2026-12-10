package cl.mc3d.kai.llama;

import java.util.ArrayDeque;
import java.util.Deque;

/** V6.32.0 - historial para repeat penalty estilo llama.cpp. */
final class KAIPenaltiesSamplerState implements KAILlamaSamplerState {
    private final int lastN;
    private final float repeatPenalty;
    private final Deque<Integer> history = new ArrayDeque<>();

    KAIPenaltiesSamplerState(int lastN, float repeatPenalty) {
        if (lastN < 0) throw new IllegalArgumentException("lastN must be >= 0");
        if (!Float.isFinite(repeatPenalty) || repeatPenalty <= 0.0f) {
            throw new IllegalArgumentException("repeatPenalty must be finite and > 0");
        }
        this.lastN = lastN;
        this.repeatPenalty = repeatPenalty;
    }

    int lastN() { return lastN; }
    float repeatPenalty() { return repeatPenalty; }
    Deque<Integer> history() { return history; }

    @Override
    public void accept(int token) {
        if (lastN == 0 || token == KAILlama.TOKEN_NULL) return;
        history.addLast(token);
        while (history.size() > lastN) history.removeFirst();
    }

    @Override public void reset() { history.clear(); }
}
