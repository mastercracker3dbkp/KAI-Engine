package cl.mc3d.kai.llama;

import java.util.Locale;
import java.util.concurrent.ConcurrentHashMap;

/**
 * V6.32.0 geometry/role profile registry. It is deliberately diagnostic in
 * this version: candidate measurements may be recorded without changing
 * production authority. Persisted GPU+model selection is handled separately.
 */
public final class KAICudaQuantKernelProfile {
    private static final ConcurrentHashMap<String,String> WINNERS = new ConcurrentHashMap<>();
    private KAICudaQuantKernelProfile() { }

    public static String key(KAITensorType type, int rows, int cols, String role) {
        return type.name()+":"+rows+"x"+cols+":"+(role==null?"unknown":role.toLowerCase(Locale.ROOT));
    }
    public static void observe(String key, String candidate, double millis, boolean numerical) {
        if (key==null||candidate==null) return;
        System.setProperty("kai.cuda.kernelProfile."+safe(key)+"."+safe(candidate)+".ms", String.format(Locale.ROOT,"%.6f",millis));
        System.setProperty("kai.cuda.kernelProfile."+safe(key)+"."+safe(candidate)+".numerical", Boolean.toString(numerical));
    }
    public static void recommend(String key,String candidate){if(key!=null&&candidate!=null)WINNERS.put(key,candidate);}
    public static String recommended(String key){return WINNERS.getOrDefault(key,"NONE");}
    public static String authority(){return "ROLE_GEOMETRY_AB_PROFILE_RUNTIME_PROMOTION_ONLY_AFTER_FRESH_GATE_FAIR_FENCES_V6.32.0";}
    private static String safe(String s){return s.replaceAll("[^A-Za-z0-9_.-]","_");}
}
