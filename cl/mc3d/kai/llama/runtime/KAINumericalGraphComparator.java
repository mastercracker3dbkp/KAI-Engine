package cl.mc3d.kai.llama.runtime;

import java.util.Objects;

/**
 * Compares independently initialized kernel/state implementations over the
 * same graph and input stream. A numerical comparison is NOT CUDA certification
 * and is NOT proof of a real GGUF model; providers must supply those guarantees.
 */
public final class KAINumericalGraphComparator {
    private KAINumericalGraphComparator() { }
    public record Running(KAIExecutionSession session,
                          KAIExecutionGraphExecutor.KernelBinding kernels) { }
    public interface Factory { Running fresh(KAIExecutionGraph graph); }
    public record Report(int tokens, int comparedValues, double maximumAbsolute,
                         double maximumRelative, boolean withinTolerance) { }

    public static Report compare(KAIExecutionGraph graph, float[][] tokens,
            Factory reference, Factory candidate, double absTolerance, double relTolerance) {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(tokens, "tokens");
        Objects.requireNonNull(reference, "reference");
        Objects.requireNonNull(candidate, "candidate");
        if (tokens.length == 0 || !Double.isFinite(absTolerance) || !Double.isFinite(relTolerance)
                || absTolerance < 0 || relTolerance < 0)
            throw new IllegalArgumentException("GRAPH_NUMERICAL_TEST_INVALID");
        Running left = Objects.requireNonNull(reference.fresh(graph));
        Running right = Objects.requireNonNull(candidate.fresh(graph));
        if (left.session() == right.session() || left.kernels() == right.kernels())
            throw new IllegalArgumentException("GRAPH_NUMERICAL_INDEPENDENT_CONTEXTS_REQUIRED");
        double maxAbs = 0, maxRel = 0;
        boolean passed = true;
        int values = 0;
        for (int position = 0; position < tokens.length; position++) {
            float[] x = Objects.requireNonNull(tokens[position], "token").clone();
            if (x.length != graph.embeddingSize())
                throw new IllegalArgumentException("GRAPH_NUMERICAL_TOKEN_WIDTH_MISMATCH");
            float[] a = KAIExecutionGraphExecutor.execute(graph, x, position,
                    left.kernels(), left.session());
            float[] b = KAIExecutionGraphExecutor.execute(graph, x, position,
                    right.kernels(), right.session());
            for (int k = 0; k < a.length; k++) {
                double diff = Math.abs((double)a[k] - b[k]);
                double scale = Math.max(Math.abs((double)a[k]), Math.abs((double)b[k]));
                double rel = diff / Math.max(scale, 1e-12);
                maxAbs = Math.max(maxAbs, diff);
                maxRel = Math.max(maxRel, rel);
                if (diff > absTolerance + relTolerance * scale) passed = false;
                values++;
            }
        }
        if (left.session().position() != tokens.length
                || right.session().position() != tokens.length)
            throw new IllegalStateException("GRAPH_NUMERICAL_SESSION_NOT_COMPLETE");
        return new Report(tokens.length, values, maxAbs, maxRel, passed);
    }
}
