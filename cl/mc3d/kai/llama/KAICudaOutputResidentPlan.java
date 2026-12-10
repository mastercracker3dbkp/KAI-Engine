package cl.mc3d.kai.llama;

/**
 * V6.32.0 output-resident contract.  The certified Q6_K model output may now
 * consume the final RMSNorm result directly in CUDA and return only GPU argmax.
 * Other certified Q* output formats remain API-ready but are not activated by
 * this iteration.
 */
public final class KAICudaOutputResidentPlan {
    private KAICudaOutputResidentPlan() { }
    public static boolean ready(){return KAICudaExecutionPolicy.outputResidentPlanEnabled();}
    public static String chain(){return "FINAL_RMSNORM->OUTPUT_QSTAR->GPU_ARGMAX";}
    public static String authority(){return "Q6_K_ACTIVE_GATED_V6.32.0_OTHER_QSTAR_API_READY_STABLE_BASELINE_V6.32.0";}
    public static String barrier(){return "GPU_ARGMAX_TOKEN_ID_D2H";}
    public static String backendPolicy(){return "Q6_K_FINAL_BOUNDARY_ACTIVE;Q4_K_Q6_K_SPECIALIZED;OTHER_CERTIFIED_QSTAR_SHARED_ALLQ_FUTURE";}
}
