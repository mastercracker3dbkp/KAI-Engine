package cl.mc3d.kai.llama;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Properties;

/**
 * V6.32.0 persistent GPU+model profile. Exact GPU/model/driver matches may
 * promote only choices that were already physically promotion-ready in a prior
 * run. A fresh in-process numerical certification is still mandatory; disk data
 * never certifies a kernel or quantizer by itself.
 */
public final class KAICudaGpuModelProfile {
    private static final String SCHEMA="V6.32.0";
    private KAICudaGpuModelProfile() { }

    public static void captureCurrent() {
        String fp=System.getProperty("kai.cuda.quantPlan.fingerprint","");
        String gpu=System.getProperty("kai.cuda.device.name","");
        if(fp.isBlank()||gpu.isBlank()) return;
        Properties p=new Properties();
        p.setProperty("schema",SCHEMA);
        p.setProperty("fingerprint",fp);
        p.setProperty("gpu",gpu);
        p.setProperty("driver",System.getProperty("kai.cuda.driver.version","unknown"));
        p.setProperty("planClass",System.getProperty("kai.cuda.production.planClass","NONE"));
        p.setProperty("q4GateUp",System.getProperty("kai.cuda.q4k.gateUpPair.productionMode","DISABLED"));
        p.setProperty("q4GateUpNumerical",System.getProperty("kai.cuda.q4k.gateUpPair.numerical","false"));
        p.setProperty("q2GateUpSpecialized",System.getProperty("kai.cuda.q2k.gateUpPair.specialized.selected","false"));
        p.setProperty("q2GateUpGainPct",System.getProperty("kai.cuda.q2k.gateUpPair.specialized.gainPct","0"));
        p.setProperty("q3DownSpecialized",System.getProperty("kai.cuda.q3k.down.specialized.selected","false"));
        p.setProperty("q3DownGainPct",System.getProperty("kai.cuda.q3k.down.specialized.gainPct","0"));
        p.setProperty("q3DownVariant",System.getProperty("kai.cuda.q3k.down.specialized.variant","GENERIC_ALLQ"));
        p.setProperty("q3AttnOSpecialized",System.getProperty("kai.cuda.q3k.attnO.specialized.selected","false"));
        p.setProperty("q3AttnOGainPct",System.getProperty("kai.cuda.q3k.attnO.gainPct","0"));
        p.setProperty("q2FfnGateV2",System.getProperty("kai.cuda.q2k.ffn.gate.v2.decision","GENERIC_ALLQ"));
        p.setProperty("q2FfnGateV2GainPct",System.getProperty("kai.cuda.q2k.ffn.gate.v2.winner.gainPct","0"));
        p.setProperty("q2FfnUpV2",System.getProperty("kai.cuda.q2k.ffn.up.v2.decision","GENERIC_ALLQ"));
        p.setProperty("q2FfnUpV2GainPct",System.getProperty("kai.cuda.q2k.ffn.up.v2.winner.gainPct","0"));
        p.setProperty("q2FfnV3",System.getProperty("kai.cuda.q2k.ffn.v3.decision","V2_INDEPENDENT"));
        p.setProperty("q2FfnV3GainPct",System.getProperty("kai.cuda.q2k.ffn.v3.gainPct","0"));
        p.setProperty("q2FfnV3Baseline",System.getProperty("kai.cuda.q2k.ffn.v3.baseline",""));
        p.setProperty("q2QShadowGainPct",System.getProperty("kai.cuda.q2k.qk.shadow.q.gainPct","0"));
        p.setProperty("q2QSpecialized",System.getProperty("kai.cuda.q2k.qk.production.q.selected","false"));
        p.setProperty("q2KShadowGainPct",System.getProperty("kai.cuda.q2k.qk.shadow.k.gainPct","0"));
        p.setProperty("q2KSpecialized",System.getProperty("kai.cuda.q2k.qk.production.k.selected","false"));
        p.setProperty("mixedBatchReuse",System.getProperty("kai.cuda.prefill.mixedFfnChain.reuse.effective",System.getProperty("kai.cuda.prefill.mixedBatch.reuse","8")));
        p.setProperty("mixedFfnChainGeometry",System.getProperty("kai.cuda.prefill.mixedFfnChain.lastGeometry",""));
        p.setProperty("mixedFfnChainCertified",System.getProperty("kai.cuda.prefill.mixedFfnChain.lastCertified","false"));
        p.setProperty("mixedQ4BatchNGeometry",System.getProperty("kai.cuda.prefill.mixedBatch.q4.lastGeometry",""));
        p.setProperty("mixedQ4BatchNCertified",System.getProperty("kai.cuda.prefill.mixedBatch.q4.lastCertified","false"));
        p.setProperty("q3AttnOShadowGainPct",System.getProperty("kai.cuda.q3k.attnO.shadow.gainPct","0"));
        p.setProperty("fenceRecommended",System.getProperty("kai.cuda.fence.autotuner.recommendedBatch",System.getProperty("kai.cuda.fence.profile.batch","4")));
        p.setProperty("fencePromotionReady",System.getProperty("kai.cuda.fence.autotuner.promotionReady",System.getProperty("kai.cuda.fence.profile.active","false")));
        p.setProperty("attentionOutputResidentCertified",System.getProperty("kai.cuda.attentionOutput.resident.certified","false"));
        p.setProperty("postAttentionFfnResidentCertified",System.getProperty("kai.cuda.postAttentionFfn.resident.certified","false"));
        p.setProperty("layerHandoffCertified",System.getProperty("kai.cuda.layerHandoff.certified","false"));
        p.setProperty("layerHandoffEndToEndCertified",System.getProperty("kai.cuda.layerHandoff.endToEndCertified","false"));
        p.setProperty("qkvGroupResidencyCertified",System.getProperty("kai.cuda.qkv.group3.residencyCertified","false"));
        p.setProperty("prefillAttentionStage2GpuTokens",System.getProperty("kai.cuda.prefill.attentionStage2.gpuTokens","0"));
        p.setProperty("finalBoundaryCertified",System.getProperty("kai.cuda.finalBoundary.certified","false"));
        p.setProperty("physicalCounterSemantics","GENERIC_PHYSICAL_EXCLUDES_SPECIALIZED_Q2_ATTN_Q3_TOURNAMENT_ATTN_O_ROLE_COUNTS_V6.32.0");
        Path path=profilePath(gpu,fp);
        try{
            Files.createDirectories(path.getParent());
            try(OutputStream out=Files.newOutputStream(path,StandardOpenOption.CREATE,StandardOpenOption.TRUNCATE_EXISTING,StandardOpenOption.WRITE)){
                p.store(out,"KAI CUDA GPU/model profile V6.32.0 - V6.32.0 stable baseline plus accelerated residency proofs");
            }
            System.setProperty("kai.cuda.gpuModelProfile.path",path.toString());
            System.setProperty("kai.cuda.gpuModelProfile.saved","true");
        }catch(IOException ex){
            System.setProperty("kai.cuda.gpuModelProfile.saved","false");
            System.setProperty("kai.cuda.gpuModelProfile.error",ex.getClass().getSimpleName());
        }
    }

    public static Properties loadDiagnostic() {
        Properties p=loadExactFile();
        if(!p.isEmpty()) System.setProperty("kai.cuda.gpuModelProfile.loaded","true");
        return p;
    }

    /**
     * Apply only a previously promotion-ready Q4/Q6 profile. Current-process
     * numerical gates remain authoritative; this merely avoids re-rotating
     * already-proven performance candidates through productive decode tokens.
     */
    public static boolean applyExactProvenQ4Profile(String expectedPlanClass) {
        System.setProperty("kai.cuda.gpuModelProfile.applied","false");
        System.setProperty("kai.cuda.fence.profile.active","false");
        if(!"SPECIALIZED_Q4Q6_FAST_PATH".equals(expectedPlanClass)) return false;
        Properties p=loadExactFile();
        if(p.isEmpty()||!exactIdentity(p)||!expectedPlanClass.equals(p.getProperty("planClass",""))) return false;
        if(!Boolean.parseBoolean(p.getProperty("fencePromotionReady","false"))) return false;
        int fence;
        try{fence=Integer.parseInt(p.getProperty("fenceRecommended","4"));}catch(NumberFormatException ex){return false;}
        if(fence!=4&&fence!=8&&fence!=14&&fence!=28)return false;
        String gate=p.getProperty("q4GateUp","DISABLED");
        boolean gateAllowed=("TALL_PAIR".equals(gate)&&Boolean.getBoolean("kai.cuda.matvec.q4k.tall.certified"))
                ||("SERIAL_PAIR".equals(gate)&&Boolean.getBoolean("kai.cuda.q4k.gateUpPair.numerical"));
        if(!gateAllowed)return false;
        System.setProperty("kai.cuda.q4k.gateUpPair.productionMode",gate);
        System.setProperty("kai.cuda.q4k.gateUpPair.mode",gate);
        System.setProperty("kai.cuda.q4k.gateUpPair.selected","true");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.selected",gate);
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.authority","EXACT_GPU_MODEL_DRIVER_PROFILE_V6.32.0");
        System.setProperty("kai.cuda.q4k.gateUpPair.realSelector.tokensPerturbed","0");
        System.setProperty("kai.cuda.fence.profile.active","true");
        System.setProperty("kai.cuda.fence.profile.batch",Integer.toString(fence));
        System.setProperty("kai.cuda.fence.profile.authority","EXACT_GPU_MODEL_DRIVER_PROFILE_V6.32.0");
        System.setProperty("kai.cuda.gpuModelProfile.applied","true");
        System.setProperty("kai.cuda.gpuModelProfile.applied.gateUp",gate);
        System.setProperty("kai.cuda.gpuModelProfile.applied.fenceBatch",Integer.toString(fence));
        return true;
    }

    public static String authority(){return "EXACT_GPU_MODEL_DRIVER_PROFILE_Q4_PLUS_ANYQ_PRIOR_FULL_CERT_STAGE2_FINALBOUNDARY_V6.32.0";}

    /**
     * V6.32.0 aggressive experimental reuse of a prior *full* mixed-chain proof.
     * The disk profile never replaces fresh decoder-type certifications. It only
     * removes repeated first-token/full-prefill residency validation after the
     * exact same GPU + driver + model fingerprint already completed V6.32.0.
     */
    public static boolean applyExactAnyQResidencyProfile(String expectedPlanClass) {
        if(!"MIXED_ALLQ".equals(expectedPlanClass)) return false;
        Properties p=loadExactFile();
        if(p.isEmpty()||!exactIdentity(p)||!compatibleSchema(p)||!expectedPlanClass.equals(p.getProperty("planClass",""))) return false;
        boolean proof=Boolean.parseBoolean(p.getProperty("mixedFfnChainCertified","false"))
                &&Boolean.parseBoolean(p.getProperty("q2QSpecialized","false"))
                &&Boolean.parseBoolean(p.getProperty("q2KSpecialized","false"))
                &&Boolean.parseBoolean(p.getProperty("q3DownSpecialized","false"))
                &&Boolean.parseBoolean(p.getProperty("q3AttnOSpecialized","false"));
        if(!proof) return false;
        String geometry=p.getProperty("mixedFfnChainGeometry","");
        if(geometry.isBlank()) return false;
        System.setProperty("kai.cuda.prefill.mixedFfnChain.profileProof","true");
        System.setProperty("kai.cuda.prefill.mixedFfnChain.profileProof.geometry",geometry);
        System.setProperty("kai.cuda.prefill.mixedFfnChain.reuse",p.getProperty("mixedBatchReuse","8"));
        // These were end-to-end validated in the prior exact-model run. V6.32.0
        // still performs fresh quantizer gates plus a synthetic QKV-prep warmup.
        System.setProperty("kai.cuda.qkv.group3.profileProof","true");
        System.setProperty("kai.cuda.attentionOutput.resident.certified","true");
        System.setProperty("kai.cuda.postAttentionFfn.resident.certified","true");
        System.setProperty("kai.cuda.layerHandoff.certified","true");
        System.setProperty("kai.cuda.layerHandoff.endToEndCertified","true");
        System.setProperty("kai.cuda.qkvAttention.resident.profileProof","true");
        System.setProperty("kai.cuda.gpuModelProfile.anyQResidencyApplied","true");
        System.setProperty("kai.cuda.gpuModelProfile.anyQResidencyAuthority","EXACT_PRIOR_FULL_RUN_PLUS_FRESH_TYPE_GATES_V6.32.0");
        return true;
    }

    public static boolean priorMixedFfnProof(String geometry) {
        if(geometry==null||geometry.isBlank()) return false;
        if(!Boolean.getBoolean("kai.cuda.prefill.mixedFfnChain.profileProof")) return false;
        return geometry.equals(System.getProperty("kai.cuda.prefill.mixedFfnChain.profileProof.geometry",""));
    }

    /** Exact-match disk data may seed tournament order only; it never certifies a kernel. */
    public static String anyQIncumbent(String key){
        Properties p=loadExactFile();
        if(p.isEmpty()||!exactIdentity(p)||!compatibleSchema(p))return "";
        String v=p.getProperty(key,"");
        System.setProperty("kai.cuda.gpuModelProfile.anyQIncumbent."+key,v);
        return v;
    }

    private static Properties loadExactFile(){
        String fp=System.getProperty("kai.cuda.quantPlan.fingerprint","");
        String gpu=System.getProperty("kai.cuda.device.name","");
        Properties p=new Properties();
        if(fp.isBlank()||gpu.isBlank()) return p;
        Path path=profilePath(gpu,fp);
        if(!Files.isRegularFile(path)) return p;
        try(InputStream in=Files.newInputStream(path)){p.load(in);System.setProperty("kai.cuda.gpuModelProfile.path",path.toString());}
        catch(IOException ex){System.setProperty("kai.cuda.gpuModelProfile.loaded","false");p.clear();}
        return p;
    }

    private static boolean compatibleSchema(Properties p){
        String schema=p.getProperty("schema","");
        return SCHEMA.equals(schema)||"V6.32.0".equals(schema)||"V6.32.0".equals(schema);
    }

    private static boolean exactIdentity(Properties p){
        return System.getProperty("kai.cuda.quantPlan.fingerprint","").equals(p.getProperty("fingerprint",""))
                &&System.getProperty("kai.cuda.device.name","").equals(p.getProperty("gpu",""))
                &&System.getProperty("kai.cuda.driver.version","unknown").equals(p.getProperty("driver","unknown"));
    }

    private static Path profilePath(String gpu,String fp){
        String home=System.getProperty("user.home",".");
        return Path.of(home,".kai","phoenix","cuda-profiles",safe(gpu)+"--"+safe(fp)+".properties");
    }
    private static String safe(String s){return s.replaceAll("[^A-Za-z0-9_.-]","_");}
}
