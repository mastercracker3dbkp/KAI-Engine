package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 parallel prefill scheduler characterization.
 *
 * Measures a real GGUF Q4_K projection and a real Q6_K projection over the
 * same nine activation vectors in two modes: one synchronization per vector
 * (control) and one synchronization for the complete vector batch.  This is
 * shadow-only and covers representative projections, not the full 196-projection
 * prefill path yet.
 */
public final class KAICudaPrefillBatchShadowProbe {
    private KAICudaPrefillBatchShadowProbe() { }

    public static boolean run(KAILlamaModel model) {
        clear();
        if (model == null
                || !Boolean.getBoolean("kai.cuda.matvec.q4k.fullTensor.certified")
                || !Boolean.getBoolean("kai.cuda.matvec.q6k.fullTensor.certified")) {
            System.out.println("[KAI-CUDA-PREFILL-BATCH] RESULT=SKIP reason=full-kquant-certification-not-ready");
            return false;
        }
        KAILlamaWeightMatrix q4 = find(model, KAITensorType.Q4_K, ".attn_q.weight");
        if (q4 == null) q4 = find(model, KAITensorType.Q4_K, ".attn_output.weight");
        KAILlamaWeightMatrix q6 = find(model, KAITensorType.Q6_K, ".ffn_down.weight");
        if (q4 == null || q6 == null) {
            System.out.println("[KAI-CUDA-PREFILL-BATCH] RESULT=SKIP reason=representative-tensors-not-found");
            return false;
        }
        int vectors = Math.max(2, Integer.getInteger("kai.cuda.prefill.shadow.vectors", 9));
        boolean q4Pass = probe(model, q4, vectors, true);
        boolean q6Pass = probe(model, q6, vectors, false);
        int[] sweep = {1, 9, 16, 32};
        StringBuilder q4Sweep = new StringBuilder();
        StringBuilder q6Sweep = new StringBuilder();
        for (int n : sweep) {
            double q4Speed = characterize(q4, n, true);
            double q6Speed = characterize(q6, n, false);
            if (q4Sweep.length() > 0) { q4Sweep.append(','); q6Sweep.append(','); }
            q4Sweep.append(n).append(':').append(fmt(q4Speed));
            q6Sweep.append(n).append(':').append(fmt(q6Speed));
        }
        System.setProperty("kai.cuda.prefill.batchN.shadow.q4", q4Sweep.toString());
        System.setProperty("kai.cuda.prefill.batchN.shadow.q6", q6Sweep.toString());
        boolean pass = q4Pass && q6Pass;
        System.setProperty("kai.cuda.prefill.batch.shadow.certified", Boolean.toString(pass));
        System.setProperty("kai.cuda.prefill.batch.shadow.coverageProjections", "2");
        System.setProperty("kai.cuda.prefill.batch.shadow.fullPrefillProjections",
                Integer.toString(Math.multiplyExact(model.layerCount(), 7)));
        System.setProperty("kai.cuda.prefill.batch.shadow.vectors", Integer.toString(vectors));
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PREFILL-BATCH] RESULT=%s q4=%s q6=%s vectors=%d coverage=2/%d authority=SHADOW_ONLY policy=MULTI_VECTOR_ONE_SYNC batchN.q4=%s batchN.q6=%s%n",
                pass ? "READY" : "PARTIAL", q4Pass, q6Pass, vectors, model.layerCount() * 7,
                q4Sweep, q6Sweep);
        return pass;
    }

    private static boolean probe(KAILlamaModel model, KAILlamaWeightMatrix m, int vectors, boolean q4) {
        float[][] x = new float[vectors][m.cols()];
        Random random = new Random(q4 ? 0x622578L : 0x622579L);
        for (int b=0;b<vectors;b++) for (int i=0;i<m.cols();i++) x[b][i]=(random.nextFloat()-0.5f)*2f;
        PhoenixCudaF32MatVec.BatchKernel mode;
        if (q4) {
            boolean warp = Boolean.getBoolean(KAICudaQ4KWarpGeometryProbe.geometryProperty(m.rows(),m.cols()));
            mode = warp ? PhoenixCudaF32MatVec.BatchKernel.WARP : PhoenixCudaF32MatVec.BatchKernel.SERIAL;
        } else {
            mode = PhoenixCudaF32MatVec.BatchKernel.WARP;
        }
        try (PhoenixCudaF32MatVec cuda = PhoenixCudaF32MatVec.open();
             PhoenixCudaBuffer weights = cuda.upload(m.packedSegmentForCuda())) {
            // warm both scheduling forms once
            if (q4) {
                cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,true);
                cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,false);
            } else {
                cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,true);
                cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,false);
            }
            PhoenixCudaF32MatVec.BatchProjectionResult sequential = q4
                    ? cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,true)
                    : cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,true);
            PhoenixCudaF32MatVec.BatchProjectionResult batched = q4
                    ? cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,false)
                    : cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,false);
            Error error = compare(sequential.outputs(), batched.outputs());
            boolean numerical = error.maxAbs <= 1e-6 || error.maxRel <= 1e-6;
            double speedup = batched.kernelMs() > 0 ? sequential.kernelMs()/batched.kernelMs() : 0.0;
            String prefix = "kai.cuda.prefill.batch.shadow." + (q4 ? "q4" : "q6");
            System.setProperty(prefix+".certified",Boolean.toString(numerical));
            System.setProperty(prefix+".sequentialKernelMs",fmt(sequential.kernelMs()));
            System.setProperty(prefix+".batchKernelMs",fmt(batched.kernelMs()));
            System.setProperty(prefix+".speedup",fmt(speedup));
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-BATCH] quant=%s tensor=%s geometry=%dx%d vectors=%d kernel=%s sequentialSyncMs=%.6f oneSyncMs=%.6f speedup=%.3fx maxAbs=%.9g maxRel=%.9g RESULT=%s%n",
                    q4?"Q4_K":"Q6_K",m.name(),m.rows(),m.cols(),vectors,mode,
                    sequential.kernelMs(),batched.kernelMs(),speedup,error.maxAbs,error.maxRel,
                    numerical?"PASS":"REJECT");
            return numerical;
        } catch (Throwable failure) {
            System.out.printf("[KAI-CUDA-PREFILL-BATCH] quant=%s RESULT=UNAVAILABLE reason=%s%n",
                    q4?"Q4_K":"Q6_K",rootMessage(failure));
            return false;
        }
    }

    private static double characterize(KAILlamaWeightMatrix m, int vectors, boolean q4) {
        float[][] x = new float[vectors][m.cols()];
        Random random = new Random((q4 ? 0x62260B40L : 0x62260B60L) + vectors);
        for (int b=0;b<vectors;b++) for (int i=0;i<m.cols();i++) x[b][i]=(random.nextFloat()-0.5f)*2f;
        PhoenixCudaF32MatVec.BatchKernel mode;
        if (q4) {
            boolean warp=Boolean.getBoolean(KAICudaQ4KWarpGeometryProbe.geometryProperty(m.rows(),m.cols()));
            mode=warp?PhoenixCudaF32MatVec.BatchKernel.WARP:PhoenixCudaF32MatVec.BatchKernel.SERIAL;
        } else mode=PhoenixCudaF32MatVec.BatchKernel.WARP;
        try(PhoenixCudaF32MatVec cuda=PhoenixCudaF32MatVec.open();
            PhoenixCudaBuffer weights=cuda.upload(m.packedSegmentForCuda())) {
            PhoenixCudaF32MatVec.BatchProjectionResult seq=q4
                    ?cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,true)
                    :cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,true);
            PhoenixCudaF32MatVec.BatchProjectionResult bat=q4
                    ?cuda.matvecQ4KBatch(weights,m.rows(),m.cols(),x,mode,false)
                    :cuda.matvecQ6KBatch(weights,m.rows(),m.cols(),x,mode,false);
            Error error=compare(seq.outputs(),bat.outputs());
            boolean numerical=error.maxAbs<=1e-6 || error.maxRel<=1e-6;
            double speed=bat.kernelMs()>0?seq.kernelMs()/bat.kernelMs():0.0;
            System.out.printf(Locale.ROOT,
                    "[KAI-CUDA-PREFILL-BATCHN] quant=%s tensor=%s N=%d sequentialMs=%.6f oneSyncMs=%.6f speedup=%.3fx numerical=%s authority=SHADOW_ONLY%n",
                    q4?"Q4_K":"Q6_K",m.name(),vectors,seq.kernelMs(),bat.kernelMs(),speed,numerical);
            return numerical?speed:0.0;
        }catch(Throwable failure){
            System.out.printf("[KAI-CUDA-PREFILL-BATCHN] quant=%s N=%d RESULT=UNAVAILABLE reason=%s%n",
                    q4?"Q4_K":"Q6_K",vectors,rootMessage(failure));
            return 0.0;
        }
    }

    private static KAILlamaWeightMatrix find(KAILlamaModel model, KAITensorType type, String suffix) {
        for (int layer=0;layer<model.layerCount();layer++) {
            String name="blk."+layer+suffix;
            if (!model.tensorStore().contains(name)) continue;
            KAILlamaWeightMatrix m=KAILlamaWeightMatrix.fromModel(model,name);
            if (m.type()==type && (m.cols()&255)==0) return m;
        }
        return null;
    }

    private static Error compare(float[][] a,float[][] b){double ma=0,mr=0;for(int r=0;r<Math.min(a.length,b.length);r++)for(int i=0;i<Math.min(a[r].length,b[r].length);i++){double d=Math.abs(a[r][i]-b[r][i]);ma=Math.max(ma,d);mr=Math.max(mr,d/Math.max(1e-6,Math.abs(a[r][i])));}return new Error(ma,mr);}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.6f",v);}
    private static void clear(){String[] keys={"kai.cuda.prefill.batch.shadow.certified","kai.cuda.prefill.batch.shadow.q4.certified","kai.cuda.prefill.batch.shadow.q6.certified"};for(String k:keys)System.setProperty(k,"false");}
    private static String rootMessage(Throwable failure){Throwable r=failure;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Error(double maxAbs,double maxRel){}
}
