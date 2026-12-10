package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 decode-only timing for work that remains outside CUDA K-quant MATVEC.
 * Counters are reset immediately before interactive decode and therefore exclude
 * CPU prefill and CUDA pre-decode warmup.
 */
public final class KAIDecodeCpuOtherMetrics {
    public enum Op {
        EMBEDDING("embedding"), RMSNORM("rmsnorm"), BIAS("bias"), ROPE("rope"),
        KV_WRITE("kv.write"), ATTN_QK("attention.qk"), SOFTMAX("softmax"),
        ATTN_V("attention.v"), RESIDUAL("residual"), SILU_MUL("siluMul"),
        OUTPUT_NORM("outputNorm"), OTHER("other");
        final String metric;
        Op(String metric) { this.metric = metric; }
    }

    private static final AtomicLong[] NANOS = array(Op.values().length);
    private static final AtomicLong[] CALLS = array(Op.values().length);

    private KAIDecodeCpuOtherMetrics() { }

    public static void reset() {
        for (AtomicLong n : NANOS) n.set(0L);
        for (AtomicLong c : CALLS) c.set(0L);
    }

    public static long start() { return System.nanoTime(); }

    public static void record(Op op, long startedNanos) {
        if (op == null) return;
        NANOS[op.ordinal()].addAndGet(System.nanoTime() - startedNanos);
        CALLS[op.ordinal()].incrementAndGet();
    }

    public static void recordNanos(Op op, long elapsedNanos) {
        if (op == null || elapsedNanos < 0L) return;
        NANOS[op.ordinal()].addAndGet(elapsedNanos);
        CALLS[op.ordinal()].incrementAndGet();
    }

    public static long calls(Op op) { return CALLS[op.ordinal()].get(); }
    public static double millis(Op op) { return NANOS[op.ordinal()].get() / 1_000_000.0; }
    public static double totalMillis() {
        long total = 0L;
        for (AtomicLong n : NANOS) total += n.get();
        return total / 1_000_000.0;
    }

    public record Mark(long[] nanos, long[] calls) { }

    public static Mark mark() {
        long[] nanos = new long[Op.values().length];
        long[] calls = new long[Op.values().length];
        for (Op op : Op.values()) {
            nanos[op.ordinal()] = NANOS[op.ordinal()].get();
            calls[op.ordinal()] = CALLS[op.ordinal()].get();
        }
        return new Mark(nanos, calls);
    }

    public static void logTokenDelta(int tokenIndex, Mark before) {
        if (before == null) return;
        Mark after = mark();
        StringBuilder line = new StringBuilder(256);
        line.append("[KAI-CPU-OTHER-TOKEN] token=").append(tokenIndex);
        double total = 0.0;
        for (Op op : Op.values()) {
            long dn = after.nanos()[op.ordinal()] - before.nanos()[op.ordinal()];
            if (dn == 0L) continue;
            double ms = dn / 1_000_000.0;
            total += ms;
            line.append(' ').append(op.metric).append(".ms=")
                    .append(String.format(Locale.ROOT, "%.3f", ms));
        }
        line.append(" measured.ms=").append(String.format(Locale.ROOT, "%.3f", total));
        System.out.println(line);
    }

    public static String[] metricNames() {
        Op[] values = Op.values();
        String[] out = new String[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i].metric;
        return out;
    }

    public static Op byMetricName(String name) {
        for (Op op : Op.values()) if (op.metric.equals(name)) return op;
        throw new IllegalArgumentException("Unknown CPU_OTHER metric: " + name);
    }

    private static AtomicLong[] array(int n) {
        AtomicLong[] out = new AtomicLong[n];
        for (int i = 0; i < n; i++) out[i] = new AtomicLong();
        return out;
    }
}
