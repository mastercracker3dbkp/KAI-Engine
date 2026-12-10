package cl.mc3d.kai.llama;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Opt-in Qwen3.5 linear-attention GGUF weight binding. The standard Llama
 * decoder never calls this class. No global CPU/CUDA certification changes.
 *
 * Tensor mapping follows the qwen35 GGUF layout in llama.cpp qwen35.cpp.
 * Both separated and fused QKV/Z and beta/alpha layouts are supported by
 * slicing the projection output, with shape verification before execution.
 */
public final class KAIQwen35DeltaGGUFWeights {
    private static final ValueLayout.OfFloat F32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfShort F16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private KAIQwen35DeltaGGUFWeights() {}

    public static KAIQwen35DeltaLayer.Weights load(KAILlamaModel model,
            KAITensorExecutionRouter router, KAIQwen35HybridProfile profile, int layer) {
        return load(model, router, profile, layer,
                (layer + 1) % profile.fullAttentionInterval() != 0);
    }

    /** Explicit recurrent-layer selection from the registered GGUF graph. */
    public static KAIQwen35DeltaLayer.Weights load(KAILlamaModel model,
            KAITensorExecutionRouter router, KAIQwen35HybridProfile profile,
            int layer, boolean recurrentLayer) {
        Objects.requireNonNull(model,"model"); Objects.requireNonNull(router,"router");
        Objects.requireNonNull(profile,"profile");
        if(!KAIQwen35HybridProfile.matches(model.architecture()) || layer<0 || layer>=profile.layers())
            throw new IllegalArgumentException("QWEN35_LINEAR_LAYER_WRONG_MODEL_OR_INDEX");
        if (!recurrentLayer)
            throw new IllegalArgumentException("QWEN35_FULL_ATTENTION_LAYER_NOT_DELTANET");
        int kh=profile.groups(), vh=profile.timeStepRank(), kd=profile.stateSize();
        if(vh%kh!=0 || profile.innerSize()%vh!=0)
            throw new IllegalArgumentException("QWEN35_HEAD_OR_INNER_RATIO_INVALID");
        // GGUF distinguishes key/state width from value width: ssm.inner_size
        // is the total recurrent-value projection, NOT necessarily heads *
        // ssm.state_size. Using state_size for both silently corrupts models
        // whose per-head key and value dimensions differ.
        int vd=profile.innerSize()/vh;
        // The llama.cpp gated-delta kernel requires matching Q/K and V
        // head widths. Do not silently run a different state topology.
        if (vd != kd)
            throw new UnsupportedOperationException("QWEN35_GGUF_GDN_UNEQUAL_KEY_VALUE_DIMENSIONS");
        int embedding=profile.embedding();
        int convDim=Math.addExact(Math.multiplyExact(2,Math.multiplyExact(kh,kd)),Math.multiplyExact(vh,vd));
        String prefix="blk."+layer+".";
        // llama.cpp accepts either output-concatenated QKV/Z and beta/alpha,
        // or the unfused GGUF tensors. Resolve the choice independently for
        // each pair, using exact projected shape checks before state creation.
        KAIQwen35DeltaLayer.Projection qkv, z, beta, alpha;
        int valueSize = Math.multiplyExact(vh, vd);
        if (model.tensorStore().contains(prefix + "attn_qkv_gate.weight")) {
            var fused = matrix(model, router, prefix + "attn_qkv_gate.weight");
            if (fused.input() != embedding || fused.output() != Math.addExact(convDim, valueSize))
                throw new IllegalArgumentException("QWEN35_FUSED_QKV_GATE_SHAPE " + prefix);
            qkv = KAIQwen35FusedProjections.slice(fused, 0, convDim);
            z = KAIQwen35FusedProjections.slice(fused, convDim, valueSize);
        } else {
            qkv = matrix(model, router, prefix + "attn_qkv.weight");
            z = matrix(model, router, prefix + "attn_gate.weight");
        }
        if (model.tensorStore().contains(prefix + "ssm_beta_alpha_cat.weight")) {
            var fused = matrix(model, router, prefix + "ssm_beta_alpha_cat.weight");
            if (fused.input() != embedding || fused.output() != Math.multiplyExact(vh, 2))
                throw new IllegalArgumentException("QWEN35_FUSED_BETA_ALPHA_SHAPE " + prefix);
            beta = KAIQwen35FusedProjections.slice(fused, 0, vh);
            alpha = KAIQwen35FusedProjections.slice(fused, vh, vh);
        } else {
            beta = matrix(model, router, prefix + "ssm_beta.weight");
            alpha = matrix(model, router, prefix + "ssm_alpha.weight");
        }
        int kernel=profile.convolutionKernel();
        KAITensor convTensor=model.tensorStore().tensor(prefix+"ssm_conv1d.weight");
        if(convTensor.dimensions()!=2 || convTensor.dimension(0)!=kernel || convTensor.dimension(1)!=convDim)
            throw new IllegalArgumentException("QWEN35_CONV_WEIGHT_DIMENSIONS " +prefix);
        float[] conv=readVector(model,convTensor,Math.multiplyExact(kernel,convDim));
        float[] a=readVector(model,find(model,prefix+"ssm_a",prefix+"ssm_a.weight"),vh);
        // GGUF ssm_a stores the negative continuous-time coefficient
        // (-exp(A_log)), whereas DeltaLayer.Weights currently accepts A_log.
        // Convert at the adapter boundary; do not reinterpret synthetic tests
        // or change the model-independent recurrence kernel.
        for (int i = 0; i < a.length; i++) {
            if (!(a[i] < 0f)) throw new IllegalArgumentException("QWEN35_SSM_A_NOT_NEGATIVE " + prefix);
            a[i] = (float) Math.log(-a[i]);
        }
        float[] dt=readVector(model,find(model,prefix+"ssm_dt.bias"),vh);
        float[] norm=readVector(model,find(model,prefix+"ssm_norm.weight"),vd);
        double epsilon = numeric(model.metadata().get("qwen35.attention.layer_norm_rms_epsilon"),1e-6);
        return new KAIQwen35DeltaLayer.Weights(embedding,kh,vh,kd,vd,kernel,(float)epsilon,
                qkv, z, beta, alpha,
                matrix(model,router,prefix+"ssm_out.weight"), conv,a,dt,norm);
    }
    private static double numeric(Object v,double fallback) {
        if(v == null)return fallback;
        if(!(v instanceof Number n)|| !Double.isFinite(n.doubleValue())||n.doubleValue()<=0)
            throw new IllegalArgumentException("QWEN35_INVALID_NORM_EPSILON");
        return n.doubleValue();
    }
    private static KAITensor find(KAILlamaModel m,String...names) {
        for(String name:names)if(m.tensorStore().contains(name))return m.tensorStore().tensor(name);
        throw new IllegalArgumentException("QWEN35_REQUIRED_TENSOR_MISSING " + String.join(" or ",names));
    }
    private static KAIQwen35DeltaLayer.Projection matrix(KAILlamaModel model,
            KAITensorExecutionRouter router,String name) {
        KAILlamaWeightMatrix weight=KAILlamaWeightMatrix.fromModel(model,name);
        // All matrix types, including IQ4_XS, travel through the existing
        // tensor execution router; no forced CUDA admission or fake fallback.
        return new KAIQwen35DeltaLayer.Projection(weight.cols(),weight.rows(),
                new KAIQwen35DeltaLayer.BatchOperator() {
                    @Override public float[] apply(float[] input) { return weight.matVec(router,input); }
                    @Override public float[][] applyBatch(float[][] input) {
                        try (var result=weight.matBatchMeasured(router,input)) {
                            return result.output(); // no pooled workspace; caller owns rows
                        }
                    }
                });
    }
    private static float[] readVector(KAILlamaModel model,KAITensor tensor,int n) {
        if(tensor.dimensions()!=1 || tensor.elementCount()!=n)
            throw new IllegalArgumentException("QWEN35_VECTOR_LENGTH " +tensor.name());
        MemorySegment seg=model.tensorSegment(tensor);
        float[] values=new float[n];
        switch(tensor.type()) {
            case F32 -> { for(int i=0;i<n;i++) values[i]=seg.get(F32,(long)i*4); }
            case F16 -> { for(int i=0;i<n;i++) values[i]=Float.float16ToFloat(seg.get(F16,(long)i*2)); }
            case BF16 -> { for(int i=0;i<n;i++) values[i]=Float.intBitsToFloat((seg.get(F16,(long)i*2)&0xffff)<<16); }
            default -> throw new UnsupportedOperationException("QWEN35_EXPECTED_FLOAT_VECTOR " +tensor.name()+" type="+tensor.type());
        }
        for(float x:values)if(!Float.isFinite(x))throw new IllegalArgumentException("QWEN35_NONFINITE_WEIGHT "+tensor.name());
        return values;
    }
}
