package cl.mc3d.kai.llama;

import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * V6.32.0 immutable per-model mixed-quant production plan.
 *
 * The production runtime is no longer classified as a "Q4 model" or a
 * "Q2 model". Every decoder projection is described by its real GGUF tensor
 * type and role. This plan is the single bootstrap input for certification,
 * residency, telemetry and future per-model fence profiles.
 */
final class KAICudaQuantizationPlan {
    enum Role { ATTN_Q, ATTN_K, ATTN_V, ATTN_O, FFN_GATE, FFN_UP, FFN_DOWN, OUTPUT }

    record Entry(int layer, Role role, KAILlamaWeightMatrix matrix) {
        Entry {
            if (matrix == null || role == null) throw new NullPointerException();
        }
    }

    private final List<Entry> entries;
    private final EnumMap<KAITensorType,Integer> counts;
    private final EnumSet<KAITensorType> decoderTypes;
    private final boolean decoderSupported;
    private final String fingerprint;

    private KAICudaQuantizationPlan(List<Entry> entries,
            EnumMap<KAITensorType,Integer> counts,
            EnumSet<KAITensorType> decoderTypes,
            boolean decoderSupported,
            String fingerprint) {
        this.entries=List.copyOf(entries);
        this.counts=counts;
        this.decoderTypes=decoderTypes;
        this.decoderSupported=decoderSupported;
        this.fingerprint=fingerprint;
    }

    static KAICudaQuantizationPlan from(KAILlamaForwardWeights w) {
        if (w == null) throw new NullPointerException("weights");
        if (w.config().hasMoE())
            throw new UnsupportedOperationException("MoE decoder cannot use dense CUDA quantization plan");
        ArrayList<Entry> entries=new ArrayList<>();
        EnumMap<KAITensorType,Integer> counts=new EnumMap<>(KAITensorType.class);
        EnumSet<KAITensorType> decoderTypes=EnumSet.noneOf(KAITensorType.class);
        boolean supported=true;
        for (KAILlamaTransformerBlockWeights l:w.decoder().layers()) {
            KAILlamaWeightMatrix[] m={l.query(),l.key(),l.value(),l.attentionOutput(),l.ffnGate(),l.ffnUp(),l.ffnDown()};
            Role[] r={Role.ATTN_Q,Role.ATTN_K,Role.ATTN_V,Role.ATTN_O,Role.FFN_GATE,Role.FFN_UP,Role.FFN_DOWN};
            for(int i=0;i<m.length;i++) {
                entries.add(new Entry(l.layer(),r[i],m[i]));
                counts.merge(m[i].type(),1,Integer::sum);
                decoderTypes.add(m[i].type());
                if(!supported(m[i].type())) supported=false;
            }
        }
        KAILlamaWeightMatrix out=w.output();
        entries.add(new Entry(-1,Role.OUTPUT,out));
        counts.merge(out.type(),1,Integer::sum);
        String fp=fingerprint(w,counts,decoderTypes);
        KAICudaQuantizationPlan p=new KAICudaQuantizationPlan(entries,counts,decoderTypes,supported,fp);
        p.publish();
        return p;
    }

    static boolean supported(KAITensorType t) {
        return t==KAITensorType.Q4_K || t==KAITensorType.Q6_K || KAICudaAllQResidentBridge.supports(t);
    }

    List<Entry> entries(){return entries;}
    Set<KAITensorType> decoderTypes(){return Collections.unmodifiableSet(decoderTypes);}
    int count(KAITensorType t){return counts.getOrDefault(t,0);}
    boolean decoderSupported(){return decoderSupported;}
    String fingerprint(){return fingerprint;}

    KAILlamaWeightMatrix output(){ for(Entry e:entries) if(e.role()==Role.OUTPUT) return e.matrix(); throw new IllegalStateException("missing output"); }

    KAILlamaWeightMatrix representative(KAITensorType type) {
        for(Entry e:entries) if(e.matrix().type()==type && e.role()!=Role.OUTPUT) return e.matrix();
        for(Entry e:entries) if(e.matrix().type()==type) return e.matrix();
        return null;
    }

    boolean hasAllQ(){for(KAITensorType t:decoderTypes) if(KAICudaAllQResidentBridge.supports(t)) return true; return false;}

    /** V6.32.0 fast-path class: decoder uses only the already-specialized K-quants. */
    boolean specializedQ4Q6Only(){
        return !decoderTypes.isEmpty() && decoderTypes.stream().allMatch(t->t==KAITensorType.Q4_K||t==KAITensorType.Q6_K);
    }

    /** First same-layer Q2_K Gate/Up candidate for the specialized pair gate. */
    KAILlamaWeightMatrix[] q2GateUpCandidate(){
        KAILlamaWeightMatrix gate=null; int layer=Integer.MIN_VALUE;
        for(Entry e:entries){
            if(e.role()==Role.FFN_GATE && e.matrix().type()==KAITensorType.Q2_K){gate=e.matrix();layer=e.layer();break;}
        }
        if(gate==null)return null;
        for(Entry e:entries){
            if(e.layer()==layer&&e.role()==Role.FFN_UP&&e.matrix().type()==KAITensorType.Q2_K
                    &&e.matrix().rows()==gate.rows()&&e.matrix().cols()==gate.cols())return new KAILlamaWeightMatrix[]{gate,e.matrix()};
        }
        return null;
    }

    KAILlamaWeightMatrix q2FfnGateCandidate(){for(Entry e:entries)if(e.role()==Role.FFN_GATE&&e.matrix().type()==KAITensorType.Q2_K)return e.matrix();return null;}
    KAILlamaWeightMatrix q2FfnUpCandidate(){for(Entry e:entries)if(e.role()==Role.FFN_UP&&e.matrix().type()==KAITensorType.Q2_K)return e.matrix();return null;}
    KAILlamaWeightMatrix q3AttnOCandidate(){for(Entry e:entries)if(e.role()==Role.ATTN_O&&e.matrix().type()==KAITensorType.Q3_K)return e.matrix();return null;}
    KAILlamaWeightMatrix[] q2QKCandidate(){
        KAILlamaWeightMatrix q=null;int layer=Integer.MIN_VALUE;
        for(Entry e:entries)if(e.role()==Role.ATTN_Q&&e.matrix().type()==KAITensorType.Q2_K){q=e.matrix();layer=e.layer();break;}
        if(q==null)return null;for(Entry e:entries)if(e.layer()==layer&&e.role()==Role.ATTN_K&&e.matrix().type()==KAITensorType.Q2_K&&e.matrix().cols()==q.cols())return new KAILlamaWeightMatrix[]{q,e.matrix()};return null;
    }

    /** First real Q3_K FFN-down matrix used by the V6.32.0 shared-activation specialization gate. */
    KAILlamaWeightMatrix q3DownCandidate(){
        for(Entry e:entries) if(e.role()==Role.FFN_DOWN && e.matrix().type()==KAITensorType.Q3_K) return e.matrix();
        return null;
    }

    private void publish(){
        System.setProperty("kai.cuda.quantPlan.ready","true");
        System.setProperty("kai.cuda.quantPlan.fingerprint",fingerprint);
        System.setProperty("kai.cuda.quantPlan.decoderSupported",Boolean.toString(decoderSupported));
        System.setProperty("kai.cuda.quantPlan.decoderTypes",decoderTypes.toString());
        System.setProperty("kai.cuda.quantPlan.planClass",specializedQ4Q6Only()?"SPECIALIZED_Q4Q6_FAST_PATH":"MIXED_ALLQ");
        System.setProperty("kai.cuda.quantPlan.specializedQ4Q6Only",Boolean.toString(specializedQ4Q6Only()));
        System.setProperty("kai.cuda.quantPlan.projections",Integer.toString(entries.size()));
        for(KAITensorType t:KAITensorType.values()) {
            int c=count(t); if(c>0) System.setProperty("kai.cuda.quantPlan."+t.name().toLowerCase(Locale.ROOT)+".tensors",Integer.toString(c));
        }
        EnumMap<Role,Integer> roles=new EnumMap<>(Role.class);
        for(Entry e:entries) roles.merge(e.role(),1,Integer::sum);
        for(var e:roles.entrySet()) System.setProperty("kai.cuda.quantPlan.role."+e.getKey().name().toLowerCase(Locale.ROOT)+".tensors",Integer.toString(e.getValue()));
        System.setProperty("kai.cuda.fence.profile.key",fingerprint);
    }

    private static String fingerprint(KAILlamaForwardWeights w, EnumMap<KAITensorType,Integer> counts,
            EnumSet<KAITensorType> decoderTypes) {
        StringBuilder s=new StringBuilder(96);
        s.append("L").append(w.decoder().layerCount()).append("-E").append(w.config().embeddingSize()).append('-');
        boolean first=true;
        for(KAITensorType t:KAITensorType.values()) {
            int c=counts.getOrDefault(t,0); if(c==0) continue;
            if(!first)s.append('_'); first=false;
            s.append(t.name()).append('x').append(c);
        }
        s.append("-D").append(decoderTypes.size());
        return s.toString();
    }
}
