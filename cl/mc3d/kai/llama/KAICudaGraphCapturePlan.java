package cl.mc3d.kai.llama;

/**
 * V6.32.0 CUDA-Graph readiness model only. No graph API is invoked in
 * production. It records which parameters must become stable before capture.
 */
public final class KAICudaGraphCapturePlan {
    private KAICudaGraphCapturePlan() { }
    public static boolean ready(){return true;}
    public static boolean active(){return false;}
    public static String staticResources(){return "WEIGHTS,ACTIVATION_PING_PONG,FFN_WORKSPACE,KV_STAGING";}
    public static String dynamicParameters(){return "TOKEN_POSITION,ROPE_VALUES,KV_OFFSETS,OUTPUT_TOKEN";}
    public static String authority(){return "ELIGIBILITY_PLAN_ONLY_NO_CUDA_GRAPH_CALLS_V6.32.0";}
}
