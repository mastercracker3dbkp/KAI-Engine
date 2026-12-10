package cl.mc3d.kai.llama;

import java.util.Arrays;

/**
 * Qwen3.5 Gated DeltaNet per-token reference core (CPU, float32).
 *
 * This is the recurrent rule ONLY, not a decoder: Q/K/V projections, depthwise
 * causal convolution, beta/sigmoid and log-decay preparation, gated RMS norm,
 * residuals and MLP must be supplied by an independently verified layer.
 * Neither this class nor the accompanying self-test enables qwen35 inference.
 *
 * Reference: huggingface/transformers modeling_qwen3_5.py,
 * torch_recurrent_gated_delta_rule (Q/K L2 normalization enabled).
 * State S: [valueHeads][keyDim][valueDim]; all positions have a persistent
 * state. Q/K heads repeat onto the corresponding value head when necessary.
 */
public final class KAIQwen35GatedDeltaCore {
    /**
     * Grouped: HF repeat_interleave key heads onto consecutive V heads.
     * Tiled: llama.cpp GGUF converter has permuted V heads/controls/SSM
     * weights and ggml_repeat uses repeated [K0,K1,...] head order.
     * This is a decoder-layout parameter; it must not be guessed from the
     * arithmetic kernel or changed for non-GGUF callers.
     */
    public enum HeadLayout { GROUPED_HF, TILED_GGUF }
    private final int keyHeads;
    private final int valueHeads;
    private final int keyDim;
    private final int valueDim;
    private final int groupRatio;
    private final HeadLayout headLayout;
    private final float[] state;
    private long tokens;

    public KAIQwen35GatedDeltaCore(int keyHeads, int valueHeads, int keyDim, int valueDim) {
        this(keyHeads, valueHeads, keyDim, valueDim, HeadLayout.GROUPED_HF);
    }

    public KAIQwen35GatedDeltaCore(int keyHeads, int valueHeads, int keyDim, int valueDim,
            HeadLayout layout) {
        if (layout == null) throw new IllegalArgumentException("QWEN35_DELTA_HEAD_LAYOUT_REQUIRED");
        if (keyHeads <= 0 || valueHeads <= 0 || keyDim <= 0 || valueDim <= 0
                || valueHeads % keyHeads != 0)
            throw new IllegalArgumentException("Invalid Qwen3.5 DeltaNet head geometry");
        this.keyHeads = keyHeads;
        this.valueHeads = valueHeads;
        this.keyDim = keyDim;
        this.valueDim = valueDim;
        this.groupRatio = valueHeads / keyHeads;
        this.headLayout = layout;
        this.state = new float[Math.multiplyExact(valueHeads, Math.multiplyExact(keyDim, valueDim))];
    }

    /**
     * Consumes one token. q/k are packed keyHeads * keyDim, v is packed
     * valueHeads * valueDim, and logDecay and beta have valueHeads entries.
     * beta must already be sigmoid-transformed; logDecay is log-domain <= 0.
     * Returns packed [valueHeads][valueDim] output.
     */
    public float[] step(float[] q, float[] k, float[] v, float[] logDecay, float[] beta) {
        if (q == null || q.length != keyHeads * keyDim || k == null || k.length != keyHeads * keyDim
                || v == null || v.length != valueHeads * valueDim
                || logDecay == null || logDecay.length != valueHeads
                || beta == null || beta.length != valueHeads)
            throw new IllegalArgumentException("DeltaNet input dimensions differ from configured geometry");
        float[] result = new float[valueHeads * valueDim];
        for (int h = 0; h < valueHeads; h++) {
            float b = beta[h];
            float g = logDecay[h];
            if (!Float.isFinite(b) || b < 0f || b > 1f || !Float.isFinite(g) || g > 0f)
                throw new IllegalArgumentException("Invalid DeltaNet beta/logDecay at head " + h);
            int kh = keyHeadForValueHead(h);
            int qbase = kh * keyDim;
            int vbase = h * valueDim;
            int sbase = h * keyDim * valueDim;
            double qnorm2 = 1e-6;
            double knorm2 = 1e-6;
            for (int j = 0; j < keyDim; j++) {
                float qj = q[qbase+j], kj = k[qbase+j];
                if (!Float.isFinite(qj) || !Float.isFinite(kj))
                    throw new IllegalArgumentException("Nonfinite query/key");
                qnorm2 += (double) qj*qj;
                knorm2 += (double) kj*kj;
            }
            float qscale = (float) (1.0 / Math.sqrt(qnorm2 * keyDim));
            float kscale = (float) (1.0 / Math.sqrt(knorm2));
            float decay = (float) Math.exp(g);
            float[] delta = new float[valueDim];
            for (int d = 0; d < valueDim; d++) {
                float vd = v[vbase + d];
                if (!Float.isFinite(vd)) throw new IllegalArgumentException("Nonfinite value");
                double prediction = 0;
                for (int j = 0; j < keyDim; j++) {
                    int idx = sbase + j * valueDim + d;
                    state[idx] *= decay;
                    prediction += (double) state[idx] * (k[qbase+j] * kscale);
                }
                delta[d] = (float) ((vd - prediction)*b);
            }
            for (int d = 0; d < valueDim; d++) {
                double out = 0;
                for (int j = 0; j < keyDim; j++) {
                    int idx = sbase + j * valueDim + d;
                    state[idx] += (k[qbase+j] * kscale) * delta[d];
                    out += (double) state[idx] * (q[qbase+j] * qscale);
                }
                result[vbase + d] = (float) out;
            }
        }
        tokens++;
        return result;
    }

    public HeadLayout headLayout() { return headLayout; }

    /** Association of a GGUF/HF V head with its corresponding Q/K head. */
    public int keyHeadForValueHead(int valueHead) {
        if (valueHead < 0 || valueHead >= valueHeads)
            throw new IllegalArgumentException("QWEN35_DELTA_VALUE_HEAD_OUT_OF_RANGE");
        return headLayout == HeadLayout.TILED_GGUF
                ? valueHead % keyHeads : valueHead / groupRatio;
    }

    /** Immutable boundary between a completed prefill and subsequent decoding. */
    public static final class Snapshot {
        private final int keyHeads, valueHeads, keyDim, valueDim;
        private final HeadLayout layout;
        private final float[] state;
        private final long tokens;
        private Snapshot(int kh, int vh, int kd, int vd, HeadLayout layout, float[] values, long count) {
            keyHeads=kh; valueHeads=vh; keyDim=kd; valueDim=vd; this.layout=layout;
            state=values.clone(); tokens=count;
        }
        public long tokensProcessed() { return tokens; }
        public float[] copyState() { return state.clone(); }
    }

    public Snapshot snapshot() {
        return new Snapshot(keyHeads, valueHeads, keyDim, valueDim, headLayout, state, tokens);
    }

    public boolean accepts(Snapshot snapshot) {
        return snapshot != null && snapshot.keyHeads == keyHeads && snapshot.valueHeads == valueHeads
                && snapshot.keyDim == keyDim && snapshot.valueDim == valueDim
                && snapshot.layout == headLayout
                && snapshot.tokens >= 0 && snapshot.state.length == state.length;
    }

    /** Restore only an identically shaped state; never merge between sequences. */
    public void restore(Snapshot snapshot) {
        if (!accepts(snapshot))
            throw new IllegalArgumentException("QWEN35_RECURRENT_STATE_GEOMETRY_MISMATCH");
        for (float v : snapshot.state)
            if (!Float.isFinite(v)) throw new IllegalArgumentException("Nonfinite recurrent state");
        System.arraycopy(snapshot.state, 0, state, 0, state.length);
        tokens=snapshot.tokens;
    }

    public long tokensProcessed() { return tokens; }
    public float[] copyState() { return state.clone(); }
    public void reset() { Arrays.fill(state, 0f); tokens = 0; }

    /**
     * Depthwise causal conv1d on token streams. Pre-activation: weights are
     * [channels][kernelSize], oldest to newest tap; bias is optional.
     * Caller handles the activation (SiLU for Qwen3.5) after convolution.
     */
    public static final class CausalConvolution {
        private final int channels, kernel;
        private final float[] weights, bias, history;
        private int writeIndex;
        private long tokens;

        public CausalConvolution(int channels, int kernelSize, float[] weights, float[] bias) {
            if (channels <= 0 || kernelSize <= 0 || weights == null
                    || weights.length != Math.multiplyExact(channels, kernelSize)
                    || (bias != null && bias.length != channels))
                throw new IllegalArgumentException("Invalid causal conv geometry");
            this.channels = channels;
            this.kernel = kernelSize;
            this.weights = weights.clone();
            this.bias = bias == null ? new float[channels] : bias.clone();
            this.history = new float[channels * kernelSize];
        }
        public float[] step(float[] input) {
            if (input == null || input.length != channels)
                throw new IllegalArgumentException("Invalid convolution input length");
            float[] output = new float[channels];
            for (int c=0; c<channels; c++) {
                history[c*kernel+writeIndex] = input[c];
                double sum = bias[c];
                for (int tap=0; tap<kernel; tap++) {
                    int position = (writeIndex + 1 + tap) % kernel;
                    sum += (double) history[c*kernel + position] * weights[c*kernel + tap];
                }
                output[c] = (float) sum;
            }
            writeIndex = (writeIndex+1)%kernel;
            tokens++;
            return output;
        }
        /** Stores complete ring history and cursor for exact autoregressive continuation. */
        public static final class Snapshot {
            private final int channels, kernel, writeIndex;
            private final float[] history;
            private final long tokens;
            private Snapshot(int channels, int kernel, int writeIndex, float[] history, long tokens) {
                this.channels=channels; this.kernel=kernel; this.writeIndex=writeIndex;
                this.history=history.clone(); this.tokens=tokens;
            }
            public long tokensProcessed() { return tokens; }
        }
        public Snapshot snapshot() {
            return new Snapshot(channels, kernel, writeIndex, history, tokens);
        }
        public boolean accepts(Snapshot snapshot) {
            return snapshot != null && snapshot.channels==channels && snapshot.kernel==kernel
                    && snapshot.history.length==history.length && snapshot.writeIndex>=0
                    && snapshot.writeIndex<kernel && snapshot.tokens>=0;
        }
        public void restore(Snapshot snapshot) {
            if (!accepts(snapshot))
                throw new IllegalArgumentException("QWEN35_CONV_STATE_GEOMETRY_MISMATCH");
            for (float v : snapshot.history)
                if (!Float.isFinite(v)) throw new IllegalArgumentException("Nonfinite convolution state");
            System.arraycopy(snapshot.history, 0, history, 0, history.length);
            writeIndex=snapshot.writeIndex;
            tokens=snapshot.tokens;
        }
        public long tokensProcessed() { return tokens; }
        public void reset() { Arrays.fill(history, 0f); writeIndex=0; tokens=0; }
    }
}
