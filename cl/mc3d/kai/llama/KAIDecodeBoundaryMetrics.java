package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 caller-boundary diagnostics for the interactive CUDA decode path.
 *
 * These counters measure Java wall time around the major GPU-backed stages.
 * They intentionally overlap the lower-level CUDA runtime counters.  The
 * difference (caller wall - runtime internal wall) exposes orchestration,
 * context/monitor, packing and Java boundary cost that was previously folded
 * into cpu.other.unattributed.ms.
 *
 * Diagnostics only: no authority decision is made here and CPU failover
 * behavior is unchanged.
 */
public final class KAIDecodeBoundaryMetrics {
    public enum Phase {
        QKV("qkv"),
        ATTENTION("attention"),
        ATTN_OUTPUT("attnOutput"),
        FFN("ffn"),
        OUTPUT("output");

        final String metric;
        Phase(String metric) { this.metric = metric; }
    }

    private static final AtomicLong[] NANOS = array(Phase.values().length);
    private static final AtomicLong[] CALLS = array(Phase.values().length);

    private KAIDecodeBoundaryMetrics() { }

    public static void reset() {
        for (AtomicLong n : NANOS) n.set(0L);
        for (AtomicLong c : CALLS) c.set(0L);
    }

    public static long start() { return System.nanoTime(); }

    public static void record(Phase phase, long startedNanos) {
        if (phase == null) return;
        long elapsed = System.nanoTime() - startedNanos;
        if (elapsed < 0L) return;
        NANOS[phase.ordinal()].addAndGet(elapsed);
        CALLS[phase.ordinal()].incrementAndGet();
    }

    public static long calls(Phase phase) { return CALLS[phase.ordinal()].get(); }
    public static double millis(Phase phase) { return NANOS[phase.ordinal()].get() / 1_000_000.0; }

    public record Mark(long[] nanos, long[] calls) { }

    public static Mark mark() {
        long[] nanos = new long[Phase.values().length];
        long[] calls = new long[Phase.values().length];
        for (Phase phase : Phase.values()) {
            nanos[phase.ordinal()] = NANOS[phase.ordinal()].get();
            calls[phase.ordinal()] = CALLS[phase.ordinal()].get();
        }
        return new Mark(nanos, calls);
    }

    public static void logTokenDelta(int tokenIndex, Mark before) {
        if (before == null) return;
        Mark after = mark();
        StringBuilder line = new StringBuilder(256);
        line.append("[KAI-DECODE-BOUNDARY-TOKEN] token=").append(tokenIndex);
        for (Phase phase : Phase.values()) {
            long dn = after.nanos()[phase.ordinal()] - before.nanos()[phase.ordinal()];
            long dc = after.calls()[phase.ordinal()] - before.calls()[phase.ordinal()];
            if (dn == 0L && dc == 0L) continue;
            line.append(' ').append(phase.metric).append(".calls=").append(dc);
            line.append(' ').append(phase.metric).append(".wall.ms=")
                    .append(String.format(Locale.ROOT, "%.3f", dn / 1_000_000.0));
        }
        System.out.println(line);
    }

    private static AtomicLong[] array(int n) {
        AtomicLong[] out = new AtomicLong[n];
        for (int i = 0; i < n; i++) out[i] = new AtomicLong();
        return out;
    }
}
